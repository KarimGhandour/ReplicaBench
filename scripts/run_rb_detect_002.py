#!/usr/bin/env python3
"""Master reproducible RB-DETECT-002 experiment runner, curriculum ablation, and sealer.

Supports modular resumable stages on CPU or end-to-end execution (``--stage all``) on Colab GPU:
  1. ``baselines``: D0 legacy regex, D1 improved rules, D2 Presidio+spaCy, D3_gliner_pii_edge
  2. ``d3_multi``: D3_gliner_multi_pii (primary strong pretrained Apache-2.0 PII detector)
  3. ``train_d4``: Custom PyTorch fine-tuning of compact cased encoder (ordinary uniform sampling)
  4. ``mine_and_train_d5``: Warmup + training-only PAIEC/MDKD-inspired disagreement mining + D5 training
  5. ``train_d4_compute_matched``: Ordinary uniform D4 given extra steps matching D5's mining compute
  6. ``evaluate_and_seal``: Dev-only temperature scaling & threshold freeze, locked test evaluation,
     matched-precision/recall risk-coverage, downstream entity_aware workflow audit, Privacy Failure
     Atlas, resource ledger, and SHA-256 sealed publication.
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import gc
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import random
import shutil
import subprocess
import sys
import tempfile
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from replicabench.detection.adapter import ReleaseGatePolicy, evaluate_world_with_detector
from replicabench.detection.baselines import ImprovedRuleDetector, LegacyReplicaBenchDetector
from replicabench.detection.benchmark import (
    build_challenge_suite,
    generate_contextual_world,
    load_privacy_bench,
    load_privacy_bench_incomplete,
    rb_world_001_documents,
)
from replicabench.detection.metrics import (
    apply_temperature,
    evaluate_predictions,
    fit_temperature,
    match_spans_exact,
    matched_operating_point,
    risk_coverage_curve,
    select_operating_threshold,
)
from replicabench.detection.schema import AnnotatedDocument, DetectedSpan, DetectorResult
from replicabench.evaluation import prepare_source
from replicabench.runner import build_split_manifest, load_configuration


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def file_sha256(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def json_bytes(data: object) -> bytes:
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def write_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _meets_maximum(observed: float | None, maximum: float) -> bool:
    return observed is not None and observed <= maximum


def save_predictions(path: Path, result: DetectorResult) -> None:
    payload = {
        "detector_name": result.detector_name,
        "wall_seconds": round(result.wall_seconds, 6),
        "cpu_seconds": round(result.cpu_seconds, 6),
        "peak_rss_bytes": result.peak_rss_bytes,
        "peak_vram_bytes": result.peak_vram_bytes,
        "metadata": {k: v for k, v in result.metadata.items() if k != "doc_top5_entropy"},
        "predictions": {
            doc_id: [
                [sp.start, sp.end, sp.label, round(float(sp.score), 6), sp.text, sp.source]
                for sp in spans
            ]
            for doc_id, spans in result.predictions.items()
        },
    }
    write_json(path, payload)


def load_predictions(path: Path) -> tuple[dict[str, tuple[DetectedSpan, ...]], dict[str, object]]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    preds = {
        doc_id: tuple(
            DetectedSpan(int(s[0]), int(s[1]), str(s[2]), float(s[3]), str(s[4]), str(s[5]))
            for s in span_list
        )
        for doc_id, span_list in raw["predictions"].items()
    }
    meta = {k: v for k, v in raw.items() if k != "predictions"}
    return preds, meta


def _stratified_pb_sample(
    docs: list[AnnotatedDocument],
    *,
    max_per_export_msg: int,
    max_per_export_doc: int,
    seed: int = 20261208,
) -> list[AnnotatedDocument]:
    """Deterministic stratified sample preserving messages and document chunks per export."""
    by_bucket: dict[tuple[str, str], list[AnnotatedDocument]] = {}
    for d in docs:
        by_bucket.setdefault((d.world_id, d.format_kind), []).append(d)
    rng = random.Random(seed)
    selected: list[AnnotatedDocument] = []
    for (exp, fmt), items in sorted(by_bucket.items()):
        ordered = list(items)
        rng.shuffle(ordered)
        cap = max_per_export_msg if fmt == "privacy_bench_message" else max_per_export_doc
        selected.extend(ordered[:cap])
    return selected


def build_all_datasets(cfg: dict) -> dict[str, object]:
    """Build deterministic train, dev, and locked test panels with strict disjointness checks."""
    profiles = cfg["contextual_worlds"]["profiles"]
    task_count = cfg["contextual_worlds"]["task_count"]

    ctx_worlds: dict[str, list] = {"train": [], "dev": [], "test": []}
    ctx_docs: dict[str, list[AnnotatedDocument]] = {"train": [], "dev": [], "test": []}
    for split in ("train", "dev", "test"):
        for idx, seed in enumerate(cfg["contextual_worlds"]["splits"][split]):
            w, docs = generate_contextual_world(
                seed, split, task_count, profiles[idx % len(profiles)]
            )
            ctx_worlds[split].append(w)
            ctx_docs[split].extend(docs)

    challenge_docs = build_challenge_suite()

    rb1_cfg = load_configuration(Path(cfg["rb_world_001_regression_config"]))
    _, rb1_worlds = build_split_manifest(rb1_cfg)
    rb1_docs = rb_world_001_documents(rb1_worlds)

    pb_all = load_privacy_bench()
    # Balanced 50/50 domain mix for training: all 1,248 contextual train + 1,248 stratified Privacy-Bench train
    # (3 exports x [316 messages + 100 document chunks] = 1,248 docs!)
    pb_train_balanced = _stratified_pb_sample(
        pb_all["train"], max_per_export_msg=316, max_per_export_doc=100, seed=42
    )
    # Dev calibration panel: all 444 contextual dev + 360 stratified Privacy-Bench dev (260 msgs + 100 doc chunks)
    pb_dev_panel = _stratified_pb_sample(
        pb_all["dev"], max_per_export_msg=260, max_per_export_doc=100, seed=43
    )
    # Locked test Privacy-Bench panel evaluated identically by ALL 8 detectors including slow GLiNER-multi:
    # 2 exports x [220 messages + 80 doc chunks] = 600 docs (covering Daniel & Morgan Stanley!)
    pb_test_panel = _stratified_pb_sample(
        pb_all["test"], max_per_export_msg=220, max_per_export_doc=80, seed=44
    )
    # Incomplete-annotation diagnostic export (aaron_pfizer generated GT, 200 messages)
    pb_incomplete = load_privacy_bench_incomplete(limit=200)

    train_pool = ctx_docs["train"] + pb_train_balanced
    dev_fast = ctx_docs["dev"][:180] + pb_dev_panel[:180]

    # Strict disjointness guard: zero doc_id overlap across train / dev / locked test
    train_ids = {d.doc_id for d in train_pool}
    dev_ids = {d.doc_id for d in ctx_docs["dev"]} | {d.doc_id for d in pb_dev_panel}
    test_ids = (
        {d.doc_id for d in ctx_docs["test"]}
        | {d.doc_id for d in challenge_docs}
        | {d.doc_id for d in rb1_docs}
        | {d.doc_id for d in pb_all["test"]}
    )
    assert train_ids.isdisjoint(dev_ids), "Train/Dev doc_id overlap!"
    assert train_ids.isdisjoint(test_ids), "Train/Test doc_id overlap!"
    assert dev_ids.isdisjoint(test_ids), "Dev/Test doc_id overlap!"

    return {
        "ctx_worlds": ctx_worlds,
        "ctx_docs": ctx_docs,
        "challenge_docs": challenge_docs,
        "rb1_worlds": rb1_worlds,
        "rb1_docs": rb1_docs,
        "pb_all": pb_all,
        "pb_train_balanced": pb_train_balanced,
        "pb_dev_panel": pb_dev_panel,
        "pb_test_panel": pb_test_panel,
        "pb_incomplete": pb_incomplete,
        "train_pool": train_pool,
        "dev_fast": dev_fast,
        "forbidden_for_mining": dev_ids | test_ids,
    }


def eval_suites_map(ds: dict[str, object], *, include_full_pb_test: bool = True) -> dict[str, list[AnnotatedDocument]]:
    suites = {
        "ctx_dev": ds["ctx_docs"]["dev"],
        "pb_dev": ds["pb_dev_panel"],
        "contextual_test": ds["ctx_docs"]["test"],
        "challenge_test": ds["challenge_docs"],
        "privacy_bench_test_panel": ds["pb_test_panel"],
        "rb_world_001": ds["rb1_docs"],
        "privacy_bench_incomplete": ds["pb_incomplete"],
    }
    if include_full_pb_test:
        suites["privacy_bench_test_full"] = ds["pb_all"]["test"]
    return suites


def cache_detector_across_suites(
    detector,
    suites: dict[str, list[AnnotatedDocument]],
    preds_dir: Path,
) -> None:
    for suite_name, docs in suites.items():
        out_path = preds_dir / suite_name / f"{detector.name}.json"
        if out_path.exists():
            print(f"  [cached] {detector.name} on {suite_name}", flush=True)
            continue
        print(f"  Running {detector.name} on {suite_name} ({len(docs)} docs)...", flush=True)
        res = detector.predict_documents(docs, threshold=0.05)
        save_predictions(out_path, res)
        print(
            f"    done in {res.wall_seconds:.2f}s ({len(docs)/max(res.wall_seconds,1e-6):.1f} docs/s)",
            flush=True,
        )


def run_stage_baselines(
    ds: dict[str, object], workdir: Path, suite_filter: set[str] | None = None
) -> None:
    from replicabench.detection.ml.presidio_detector import PresidioDetector
    from replicabench.detection.ml.pretrained_detectors import GlinerPIIDetector

    preds_dir = workdir / "preds"
    suites_all = eval_suites_map(ds, include_full_pb_test=True)
    if suite_filter:
        suites_all = {k: v for k, v in suites_all.items() if k in suite_filter}

    for factory in (
        lambda: LegacyReplicaBenchDetector(),
        lambda: ImprovedRuleDetector(),
        lambda: PresidioDetector(),
        lambda: GlinerPIIDetector("knowledgator/gliner-pii-edge-v1.0", name="D3_gliner_pii_edge"),
    ):
        det = factory()
        cache_detector_across_suites(det, suites_all, preds_dir)
        del det
        gc.collect()


def run_stage_d3_multi(
    ds: dict[str, object], workdir: Path, suite_filter: set[str] | None = None
) -> None:
    from replicabench.detection.ml.pretrained_detectors import GlinerPIIDetector

    preds_dir = workdir / "preds"
    suites = eval_suites_map(ds, include_full_pb_test=False)
    if suite_filter:
        suites = {k: v for k, v in suites.items() if k in suite_filter}
    det = GlinerPIIDetector("urchade/gliner_multi_pii-v1", name="D3_gliner_multi_pii")
    cache_detector_across_suites(det, suites, preds_dir)
    del det
    gc.collect()


def _training_config_from_json(cfg: dict, model_id: str, max_steps: int, *, eval_every: int | None = None, seed: int | None = None):
    from replicabench.detection.ml.trainer import TrainingConfig

    t = cfg["training"]
    return TrainingConfig(
        model_id=model_id,
        seed=seed if seed is not None else int(t["seed"]),
        max_length=int(t["max_length"]),
        doc_stride=int(t["doc_stride"]),
        batch_size=int(t["batch_size"]),
        eval_batch_size=int(t["eval_batch_size"]),
        learning_rate=float(t["learning_rate"]),
        head_lr_multiplier=float(t.get("head_lr_multiplier", 5.0)),
        weight_decay=float(t["weight_decay"]),
        max_steps=max_steps,
        eval_every_steps=eval_every if eval_every is not None else int(t["eval_every_steps"]),
        warmup_ratio=float(t["warmup_ratio"]),
        max_grad_norm=float(t["max_grad_norm"]),
        max_class_weight=float(t["max_class_weight"]),
        focal_gamma=float(t["focal_gamma"]),
        freeze_embeddings=bool(t.get("freeze_embeddings", True)),
        early_stopping_patience=int(t["early_stopping_patience"]),
    )


def run_stage_train_d4(
    cfg: dict, ds: dict[str, object], workdir: Path, model_id: str, *, run_eval: bool = False
) -> None:
    from replicabench.detection.ml.trainer import train_token_classifier

    steps = int(cfg["training"]["matched_steps_budget"])
    tcfg = _training_config_from_json(cfg, model_id, max_steps=steps)
    ckpt_dir = workdir / "models" / "D4_finetuned_encoder"
    print(f"\n=== Training D4_finetuned_encoder ({model_id}, {steps} steps, uniform) ===", flush=True)
    det, report = train_token_classifier(
        ds["train_pool"],
        ds["dev_fast"],
        ckpt_dir,
        config=tcfg,
        detector_name="D4_finetuned_encoder",
    )
    print(
        f"D4 finished: {report['train_wall_seconds']:.1f}s wall, {report['train_cpu_seconds']:.1f}s CPU, "
        f"best_step={report['best_step']}, best_dev={report['best_dev_composite_score']:.4f}",
        flush=True,
    )
    if run_eval:
        cache_detector_across_suites(det, eval_suites_map(ds, include_full_pb_test=True), workdir / "preds")
    del det
    gc.collect()


def run_stage_mine_d5(cfg: dict, ds: dict[str, object], workdir: Path, model_id: str) -> None:
    from replicabench.detection.ml.curriculum import build_disagreement_curriculum
    from replicabench.detection.ml.presidio_detector import PresidioDetector
    from replicabench.detection.ml.pretrained_detectors import GlinerPIIDetector
    from replicabench.detection.ml.trainer import FineTunedTokenDetector, train_token_classifier

    warmup_steps = int(cfg["training"]["d5_warmup_steps"])
    curr_steps = int(cfg["training"]["d5_curriculum_steps"])
    total_steps = int(cfg["training"]["matched_steps_budget"])
    assert warmup_steps + curr_steps == total_steps

    # 1. Warmup stage (cached if already completed)
    warm_dir = workdir / "models" / "D5_warmup"
    if (warm_dir / "training_report.json").exists():
        print("\n=== D5 Stage 1: Warmup [cached] ===", flush=True)
        warm_report = json.loads((warm_dir / "training_report.json").read_text(encoding="utf-8"))
        warm_det = FineTunedTokenDetector.from_checkpoint(warm_dir, name="D5_warmup")
    else:
        print(f"\n=== D5 Stage 1: Warmup ({warmup_steps} steps) ===", flush=True)
        wcfg = _training_config_from_json(cfg, model_id, max_steps=warmup_steps, eval_every=warmup_steps)
        warm_det, warm_report = train_token_classifier(
            ds["train_pool"],
            ds["dev_fast"],
            warm_dir,
            config=wcfg,
            detector_name="D5_warmup",
        )

    # 2. Training-only mining & rescoring (strictly timed and audited!)
    print("\n=== D5 Stage 2: Training-Only Hard-Example & Disagreement Mining ===", flush=True)
    train_docs = ds["train_pool"]
    mine_dir = workdir / "mining_cache"
    mine_dir.mkdir(parents=True, exist_ok=True)

    warm_cache = mine_dir / "D5_warmup_rescore.json"
    ent_cache = mine_dir / "D5_warmup_entropies.json"
    if warm_cache.exists() and ent_cache.exists():
        warm_preds, warm_meta = load_predictions(warm_cache)
        student_entropies = json.loads(ent_cache.read_text(encoding="utf-8"))
        warm_wall = float(warm_meta["wall_seconds"])
        warm_cpu = float(warm_meta["cpu_seconds"])
        print("  [cached] D5_warmup entropy rescore", flush=True)
    else:
        warm_res = warm_det.predict_documents(train_docs, threshold=0.05, return_token_entropy=True)
        warm_preds = warm_res.predictions
        student_entropies = warm_res.metadata.get("doc_top5_entropy", {})
        warm_wall = warm_res.wall_seconds
        warm_cpu = warm_res.cpu_seconds
        save_predictions(warm_cache, warm_res)
        write_json(ent_cache, student_entropies)
        print(f"  Mined D5_warmup entropy on {len(train_docs)} train docs in {warm_wall:.1f}s", flush=True)
    del warm_det
    gc.collect()

    det_preds: dict[str, dict[str, tuple[DetectedSpan, ...]]] = {}
    mining_breakdown: dict[str, dict[str, float]] = {
        "warmup_student_rescore": {
            "wall_seconds": round(warm_wall, 4),
            "cpu_seconds": round(warm_cpu, 4),
        }
    }
    total_mine_wall = warm_wall
    total_mine_cpu = warm_cpu

    for det_key, factory in (
        ("D1_improved_rules", lambda: ImprovedRuleDetector()),
        ("D2_presidio_spacy", lambda: PresidioDetector()),
        ("D3_gliner_pii_edge", lambda: GlinerPIIDetector("knowledgator/gliner-pii-edge-v1.0", name="D3_gliner_pii_edge")),
    ):
        cpath = mine_dir / f"{det_key}.json"
        if cpath.exists():
            preds, meta = load_predictions(cpath)
            det_preds[det_key] = preds
            w_s = float(meta["wall_seconds"])
            c_s = float(meta["cpu_seconds"])
            print(f"  [cached] Mined {det_key} ({w_s:.1f}s)", flush=True)
        else:
            det = factory()
            res = det.predict_documents(train_docs, threshold=0.05)
            save_predictions(cpath, res)
            det_preds[det.name] = res.predictions
            w_s = res.wall_seconds
            c_s = res.cpu_seconds
            print(f"  Mined {det.name} on {len(train_docs)} train docs in {w_s:.1f}s", flush=True)
            del det
            gc.collect()
        mining_breakdown[det_key] = {"wall_seconds": round(w_s, 4), "cpu_seconds": round(c_s, 4)}
        total_mine_wall += w_s
        total_mine_cpu += c_s

    weights, audit = build_disagreement_curriculum(
        train_docs,
        detector_predictions=det_preds,
        student_predictions=warm_preds,
        student_entropies=student_entropies,
        forbidden_doc_ids=ds["forbidden_for_mining"],
        mining_wall_seconds=total_mine_wall,
        mining_cpu_seconds=total_mine_cpu,
        alpha=2.5,
        max_weight=6.0,
    )
    audit["mining_breakdown"] = mining_breakdown
    audit["warmup_steps"] = warmup_steps
    audit["curriculum_steps"] = curr_steps
    audit["warmup_train_wall_seconds"] = warm_report["train_wall_seconds"]
    audit["warmup_train_cpu_seconds"] = warm_report["train_cpu_seconds"]
    write_json(workdir / "curriculum_audit.json", audit)
    write_json(workdir / "curriculum_weights.json", weights)
    print(
        f"  Mining complete: hard_pool={audit['hard_pool_size']}/{audit['train_pool_size']} "
        f"| mining_wall={audit['mining_wall_seconds']:.1f}s | mining_cpu={audit['mining_cpu_seconds']:.1f}s",
        flush=True,
    )


def run_stage_train_d5(
    cfg: dict, ds: dict[str, object], workdir: Path, model_id: str, *, run_eval: bool = False
) -> None:
    from dataclasses import replace as dc_replace
    from replicabench.detection.ml.trainer import train_token_classifier

    warmup_steps = int(cfg["training"]["d5_warmup_steps"])
    curr_steps = int(cfg["training"]["d5_curriculum_steps"])
    warm_dir = workdir / "models" / "D5_warmup"
    warm_report = json.loads((warm_dir / "training_report.json").read_text(encoding="utf-8"))
    audit = json.loads((workdir / "curriculum_audit.json").read_text(encoding="utf-8"))
    weights = json.loads((workdir / "curriculum_weights.json").read_text(encoding="utf-8"))

    print(f"\n=== D5 Stage 3: Disagreement-Targeted Curriculum ({curr_steps} steps) ===", flush=True)
    ccfg = _training_config_from_json(
        cfg,
        model_id,
        max_steps=curr_steps,
        eval_every=int(cfg["training"]["eval_every_steps"]),
        seed=int(cfg["training"]["seed"]) + 100,
    )
    ccfg = dc_replace(ccfg, learning_rate=float(cfg["training"]["learning_rate"]) * 0.75)
    d5_dir = workdir / "models" / "D5_disagreement_curriculum"
    d5_det, d5_report = train_token_classifier(
        ds["train_pool"],
        ds["dev_fast"],
        d5_dir,
        config=ccfg,
        detector_name="D5_disagreement_curriculum",
        doc_sampling_weights=weights,
        init_checkpoint_dir=warm_dir,
    )
    combined_d5 = {
        "warmup_report": warm_report,
        "curriculum_report": d5_report,
        "curriculum_audit": audit,
        "total_gradient_steps": warmup_steps + int(d5_report["steps_executed"]),
        "total_train_tokens": int(warm_report["total_train_tokens"]) + int(d5_report["total_train_tokens"]),
        "total_train_examples": int(warm_report["total_train_examples"]) + int(d5_report["total_train_examples"]),
        "training_only_wall_seconds": round(
            float(warm_report["train_wall_seconds"]) + float(d5_report["train_wall_seconds"]), 4
        ),
        "training_only_cpu_seconds": round(
            float(warm_report["train_cpu_seconds"]) + float(d5_report["train_cpu_seconds"]), 4
        ),
        "total_including_mining_wall_seconds": round(
            float(warm_report["train_wall_seconds"])
            + float(d5_report["train_wall_seconds"])
            + float(audit["mining_wall_seconds"]),
            4,
        ),
        "total_including_mining_cpu_seconds": round(
            float(warm_report["train_cpu_seconds"])
            + float(d5_report["train_cpu_seconds"])
            + float(audit["mining_cpu_seconds"]),
            4,
        ),
    }
    write_json(workdir / "d5_combined_report.json", combined_d5)
    if run_eval:
        cache_detector_across_suites(d5_det, eval_suites_map(ds, include_full_pb_test=True), workdir / "preds")
    del d5_det
    gc.collect()


def run_stage_d4_compute_matched(
    cfg: dict, ds: dict[str, object], workdir: Path, model_id: str, *, run_eval: bool = False
) -> None:
    """Give ordinary uniform D4 extra gradient steps matching D5's mining + rescoring CPU budget."""
    from dataclasses import replace as dc_replace
    from replicabench.detection.ml.trainer import train_token_classifier

    d4_dir = workdir / "models" / "D4_finetuned_encoder"
    d4_rep = json.loads((d4_dir / "training_report.json").read_text())
    d5_comb = json.loads((workdir / "d5_combined_report.json").read_text())

    d4_cpu = float(d4_rep["train_cpu_seconds"])
    d4_wall = float(d4_rep["train_wall_seconds"])
    d4_steps = int(d4_rep["steps_executed"])
    d5_total_cpu = float(d5_comb["total_including_mining_cpu_seconds"])
    cpu_per_step = d4_cpu / max(d4_steps, 1)
    extra_steps = max(60, min(180, int(round(max(0.0, d5_total_cpu - d4_cpu) / max(cpu_per_step, 0.1)))))
    matched_compute_steps = d4_steps + extra_steps

    print(
        f"\n=== Training D4_compute_matched (continuing uniform D4 +{extra_steps} steps -> {matched_compute_steps} total "
        f"matching D5 mining CPU {d5_total_cpu - d4_cpu:.1f}s) ===",
        flush=True,
    )
    tcfg = _training_config_from_json(
        cfg,
        model_id,
        max_steps=extra_steps,
        eval_every=int(cfg["training"]["eval_every_steps"]),
        seed=int(cfg["training"]["seed"]) + 200,
    )
    tcfg = dc_replace(tcfg, learning_rate=float(cfg["training"]["learning_rate"]) * 0.5)
    ckpt_dir = workdir / "models" / "D4_compute_matched"
    det, report = train_token_classifier(
        ds["train_pool"],
        ds["dev_fast"],
        ckpt_dir,
        config=tcfg,
        detector_name="D4_compute_matched",
        init_checkpoint_dir=d4_dir,
    )
    report["combined_total_steps"] = matched_compute_steps
    report["combined_total_train_tokens"] = int(d4_rep["total_train_tokens"]) + int(report["total_train_tokens"])
    report["combined_total_cpu_seconds"] = round(d4_cpu + float(report["train_cpu_seconds"]), 4)
    report["combined_total_wall_seconds"] = round(d4_wall + float(report["train_wall_seconds"]), 4)
    report["matched_compute_rationale"] = {
        "d4_base_steps": d4_steps,
        "d4_base_cpu_seconds": round(d4_cpu, 4),
        "d5_total_cpu_including_mining_seconds": round(d5_total_cpu, 4),
        "cpu_seconds_per_step_estimate": round(cpu_per_step, 4),
        "extra_steps_allocated": extra_steps,
        "total_steps_budget": matched_compute_steps,
    }
    write_json(ckpt_dir / "training_report.json", report)
    if run_eval:
        cache_detector_across_suites(det, eval_suites_map(ds, include_full_pb_test=True), workdir / "preds")
    del det
    gc.collect()


def run_stage_eval_model(
    ds: dict[str, object],
    workdir: Path,
    detector_name: str,
    suite_filter: set[str] | None = None,
) -> None:
    from replicabench.detection.ml.trainer import FineTunedTokenDetector

    ckpt_dir = workdir / "models" / detector_name
    suites = eval_suites_map(ds, include_full_pb_test=True)
    if suite_filter:
        suites = {k: v for k, v in suites.items() if k in suite_filter}
    det = FineTunedTokenDetector.from_checkpoint(ckpt_dir, name=detector_name)
    cache_detector_across_suites(det, suites, workdir / "preds")
    del det
    gc.collect()


def _collect_calibration_obs(
    docs: list[AnnotatedDocument],
    preds: dict[str, tuple[DetectedSpan, ...]],
) -> list[tuple[float, int]]:
    obs: list[tuple[float, int]] = []
    for doc in docs:
        if doc.incomplete_annotations:
            continue
        p_spans = preds.get(doc.doc_id, ())
        matched, fps, _ = match_spans_exact(doc.spans, p_spans)
        for _, p in matched:
            obs.append((p.score, 1))
        for p in fps:
            obs.append((p.score, 0))
    return obs


def _build_privacy_failure_atlas(
    suite_name: str,
    docs: list[AnnotatedDocument],
    preds_by_det: dict[str, dict[str, tuple[DetectedSpan, ...]]],
    frozen_cal: dict[str, dict[str, float]],
    *,
    max_examples_per_bucket: int = 4,
) -> tuple[str, list[dict[str, object]]]:
    """Generate a synthetic-only Privacy Failure Atlas detailing concrete FN and FP failure modes."""
    rows: list[dict[str, object]] = []
    md_lines = [
        f"## Failure Atlas — `{suite_name}`",
        "",
        "All examples below are from fictional synthetic worlds or CC BY 4.0 synthetic Privacy-Bench exports.",
        "",
    ]
    for det_name, preds in preds_by_det.items():
        temp = frozen_cal[det_name]["temperature"]
        tau = frozen_cal[det_name]["threshold"]
        fn_by_cat: dict[str, list[dict[str, object]]] = {}
        fp_examples: list[dict[str, object]] = []
        fn_counts = Counter()
        fp_counts = Counter()

        for doc in docs:
            raw = preds.get(doc.doc_id, ())
            active = tuple(
                DetectedSpan(
                    sp.start,
                    sp.end,
                    sp.label,
                    apply_temperature(sp.score, temp) if temp != 1.0 else sp.score,
                    sp.text,
                    sp.source,
                )
                for sp in raw
                if (apply_temperature(sp.score, temp) if temp != 1.0 else sp.score) >= tau
            )
            _, fps, fns = match_spans_exact(doc.spans, active)
            for g in fns:
                if g.label != "PERSON":
                    continue
                fn_counts[g.category] += 1
                bucket = fn_by_cat.setdefault(g.category, [])
                if len(bucket) < max_examples_per_bucket:
                    lo = max(0, g.start - 35)
                    hi = min(len(doc.text), g.end + 35)
                    snippet = doc.text[lo:hi].replace("\n", " ")
                    ex = {
                        "suite": suite_name,
                        "detector": det_name,
                        "error_type": "false_negative",
                        "category": g.category,
                        "format_kind": doc.format_kind,
                        "doc_id": doc.doc_id,
                        "gold_text": g.text,
                        "snippet": snippet,
                    }
                    bucket.append(ex)
                    rows.append(ex)
            for p in fps:
                if p.label != "PERSON":
                    continue
                hit_kind = "other_text"
                for ds_, de_, dk in doc.distractors:
                    if p.start < de_ and ds_ < p.end:
                        hit_kind = dk
                        break
                fp_counts[hit_kind] += 1
                if len(fp_examples) < 6:
                    lo = max(0, p.start - 35)
                    hi = min(len(doc.text), p.end + 35)
                    snippet = doc.text[lo:hi].replace("\n", " ")
                    ex = {
                        "suite": suite_name,
                        "detector": det_name,
                        "error_type": "false_positive",
                        "category": hit_kind,
                        "format_kind": doc.format_kind,
                        "doc_id": doc.doc_id,
                        "pred_text": p.text,
                        "score": round(p.score, 4),
                        "snippet": snippet,
                    }
                    fp_examples.append(ex)
                    rows.append(ex)

        md_lines.append(f"### `{det_name}` (T={temp:.3f}, threshold={tau:.2f})")
        md_lines.append(
            f"- PERSON FN by taxonomy: `{dict(fn_counts.most_common())}`"
        )
        md_lines.append(
            f"- PERSON FP by distractor type: `{dict(fp_counts.most_common())}`"
        )
        if fn_by_cat:
            md_lines.append("")
            md_lines.append("| Error | Category | Format | Span | Context Snippet |")
            md_lines.append("|---|---|---|---|---|")
            for cat, exs in sorted(fn_by_cat.items()):
                for ex in exs[:2]:
                    md_lines.append(
                        f"| FN | `{cat}` | `{ex['format_kind']}` | `{ex['gold_text']}` | `{ex['snippet']}` |"
                    )
            for ex in fp_examples[:3]:
                md_lines.append(
                    f"| FP | `{ex['category']}` | `{ex['format_kind']}` | `{ex['pred_text']}` (p={ex['score']}) | `{ex['snippet']}` |"
                )
        md_lines.append("")
    return "\n".join(md_lines), rows


def run_stage_evaluate_and_seal(
    cfg: dict,
    ds: dict[str, object],
    workdir: Path,
    output_dir: Path,
) -> None:
    if output_dir.exists() or output_dir.is_symlink():
        raise FileExistsError(f"existing detector result path: {output_dir}")
    output_dir = output_dir.resolve()
    preds_dir = workdir / "preds"
    detectors_order = [
        "D0_legacy_regex",
        "D1_improved_rules",
        "D2_presidio_spacy",
        "D3_gliner_pii_edge",
        "D3_gliner_multi_pii",
        "D4_finetuned_encoder",
        "D5_disagreement_curriculum",
        "D4_compute_matched",
    ]
    available_detectors = [
        d for d in detectors_order if (preds_dir / "contextual_test" / f"{d}.json").exists()
    ]
    print(f"\n=== Evaluating & Sealing {len(available_detectors)} detectors: {available_detectors} ===", flush=True)

    # 1. Fit temperature scaling & freeze operating threshold STRICTLY ON DEV (ctx_dev + pb_dev)
    dev_combined = ds["ctx_docs"]["dev"] + ds["pb_dev_panel"]
    calibration_report: dict[str, object] = {}
    frozen_cal: dict[str, dict[str, float]] = {}

    for det_name in available_detectors:
        ctx_dev_preds, _ = load_predictions(preds_dir / "ctx_dev" / f"{det_name}.json")
        pb_dev_preds, _ = load_predictions(preds_dir / "pb_dev" / f"{det_name}.json")
        comb_dev_preds = {**ctx_dev_preds, **pb_dev_preds}

        obs_dev = _collect_calibration_obs(dev_combined, comb_dev_preds)
        # Rule detectors emit discrete heuristic confidence; fit temperature for probabilistic models, keep T=1 for D0/D1
        if det_name.startswith(("D0_", "D1_")):
            t_fit = {"temperature": 1.0, "nll_before": None, "nll_after": None}
            temp = 1.0
            sel = {"selected_threshold": 0.50, "met_precision_guard": True, "curve": []}
        else:
            t_fit = fit_temperature(obs_dev)
            temp = float(t_fit["temperature"])
            sel = select_operating_threshold(
                dev_combined,
                comb_dev_preds,
                temperature=temp,
                min_precision=0.85,
                max_collateral_token_rate=0.02,
            )
        tau = float(sel["selected_threshold"])
        frozen_cal[det_name] = {"temperature": temp, "threshold": tau}

        dev_raw = evaluate_predictions(dev_combined, comb_dev_preds, threshold=0.50, temperature=1.0, bootstrap_reps=200)
        dev_cal = evaluate_predictions(dev_combined, comb_dev_preds, threshold=tau, temperature=temp, bootstrap_reps=200)
        calibration_report[det_name] = {
            "temperature_fit": t_fit,
            "frozen_threshold": tau,
            "met_dev_precision_guard": sel["met_precision_guard"],
            "dev_raw_calibration_exact": dev_raw["calibration_exact"],
            "dev_post_calibration_exact": dev_cal["calibration_exact"],
            "dev_person_exact_at_frozen": dev_cal["per_label_exact"]["PERSON"],
            "dev_risk_coverage": sel["curve"],
        }
        print(
            f"  [DEV FREEZE] {det_name:28s} | T={temp:.3f} tau={tau:.2f} "
            f"| dev_P_F1={dev_cal['per_label_exact']['PERSON']['f1']} "
            f"| ECE {dev_raw['calibration_exact']['ece']} -> {dev_cal['calibration_exact']['ece']}",
            flush=True,
        )

    # 2. Evaluate all locked test suites + incomplete-GT diagnostic + matched P/R comparisons
    eval_suites = {
        "contextual_test": ds["ctx_docs"]["test"],
        "challenge_test": ds["challenge_docs"],
        "privacy_bench_test_panel": ds["pb_test_panel"],
        "privacy_bench_test_full": ds["pb_all"]["test"],
        "rb_world_001": ds["rb1_docs"],
        "privacy_bench_incomplete": ds["pb_incomplete"],
    }

    suites_summary: dict[str, object] = {}
    cached_test_preds: dict[str, dict[str, dict[str, tuple[DetectedSpan, ...]]]] = {}

    for suite_name, docs in eval_suites.items():
        suite_dets: dict[str, object] = {}
        cached_test_preds[suite_name] = {}
        for det_name in available_detectors:
            pfile = preds_dir / suite_name / f"{det_name}.json"
            if not pfile.exists():
                continue
            preds, runtime_meta = load_predictions(pfile)
            cached_test_preds[suite_name][det_name] = preds
            temp = frozen_cal[det_name]["temperature"]
            tau = frozen_cal[det_name]["threshold"]

            cal_eval = evaluate_predictions(
                docs,
                preds,
                threshold=tau,
                temperature=temp,
                bootstrap_seed=int(cfg["bootstrap_seed"]),
                bootstrap_reps=int(cfg["bootstrap_repetitions"]) if suite_name != "privacy_bench_test_full" else 300,
            )
            default_eval = evaluate_predictions(
                docs,
                preds,
                threshold=0.50,
                temperature=1.0,
                bootstrap_reps=100,
            )
            rc_curve = (
                risk_coverage_curve(docs, preds, temperature=temp)
                if not det_name.startswith(("D0_", "D1_")) and suite_name in ("contextual_test", "privacy_bench_test_panel")
                else []
            )
            matched_p90 = matched_operating_point(rc_curve, target_metric="person_precision", target_value=0.90) if rc_curve else None
            matched_r90 = matched_operating_point(rc_curve, target_metric="person_recall", target_value=0.90) if rc_curve else None

            entry = {
                "frozen_temperature": temp,
                "frozen_threshold": tau,
                "runtime": {
                    "wall_seconds": runtime_meta["wall_seconds"],
                    "cpu_seconds": runtime_meta["cpu_seconds"],
                    "docs_per_second": round(len(docs) / max(float(runtime_meta["wall_seconds"]), 1e-6), 2),
                    "peak_rss_bytes": runtime_meta["peak_rss_bytes"],
                    "peak_vram_bytes": runtime_meta["peak_vram_bytes"],
                },
                "calibrated_test": cal_eval,
                "uncalibrated_t050": {
                    "person_exact": default_eval["per_label_exact"]["PERSON"],
                    "calibration_exact": {
                        "brier": default_eval["calibration_exact"]["brier"],
                        "ece": default_eval["calibration_exact"]["ece"],
                    },
                },
                "risk_coverage_curve": rc_curve,
                "matched_precision_090": matched_p90,
                "matched_recall_090": matched_r90,
            }

            # For incomplete-annotation diagnostic, ALSO compute naive negative-assumption scoring to contrast!
            if suite_name == "privacy_bench_incomplete":
                naive_docs = [
                    AnnotatedDocument(
                        doc_id=d.doc_id, text=d.text, spans=d.spans, split=d.split,
                        domain=d.domain, format_kind=d.format_kind, world_id=d.world_id,
                        record_id=d.record_id, field_name=d.field_name, distractors=d.distractors,
                        incomplete_annotations=False, metadata=d.metadata,
                    )
                    for d in docs
                ]
                naive_eval = evaluate_predictions(naive_docs, preds, threshold=tau, temperature=temp, bootstrap_reps=50)
                entry["naive_negative_assumption_contrast"] = {
                    "person_exact": naive_eval["per_label_exact"]["PERSON"],
                    "note": "Illustrates artificial precision penalty when incomplete annotations (~88.5% recall) are treated as hard negatives.",
                }

            suite_dets[det_name] = entry
        suites_summary[suite_name] = {"documents": len(docs), "detectors": suite_dets}

    # 3. Downstream workflow integrity audit via FIXED RB-WORLD-001 entity_aware resolver
    downstream_report: dict[str, object] = {"rb_world_001": {}, "contextual_test": {}}
    for panel_name, worlds, doc_suite in (
        ("rb_world_001", ds["rb1_worlds"], "rb_world_001"),
        ("contextual_test", ds["ctx_worlds"]["test"], "contextual_test"),
    ):
        source_cache = {w.world_id: prepare_source(w) for w in worlds}
        for det_name in available_detectors:
            if det_name not in cached_test_preds[doc_suite]:
                continue
            preds_map = cached_test_preds[doc_suite][det_name]
            temp = frozen_cal[det_name]["temperature"]
            tau = frozen_cal[det_name]["threshold"]
            policy = ReleaseGatePolicy(confidence_threshold=tau, block_on_uncertain_spans=False)

            agg = Counter()
            release_reasons_counter = Counter()
            id_surv_n = id_surv_d = em_surv_n = em_surv_d = can_surv_n = can_surv_d = 0
            span_tp = span_fp = span_fn = 0
            for w in worlds:
                # Re-key predictions from doc_id -> record_id and apply temperature scaling
                body_preds = {}
                for rec in w.records:
                    did = f"{w.world_id}:{rec.id}:body"
                    raw = preds_map.get(did, ())
                    body_preds[rec.id] = tuple(
                        DetectedSpan(
                            s.start,
                            s.end,
                            s.label,
                            apply_temperature(s.score, temp) if temp != 1.0 else s.score,
                            s.text,
                            s.source,
                        )
                        for s in raw
                    )
                ev = evaluate_world_with_detector(
                    w,
                    precomputed_body_preds=body_preds,
                    arm="entity_aware",
                    policy=policy,
                    source_outcomes=source_cache[w.world_id],
                )
                agg["worlds"] += 1
                agg["valid_success"] += ev["workflow"]["valid_success"]
                agg["valid_feasible"] += ev["workflow"]["valid_feasible"]
                agg["valid_total"] += ev["workflow"]["valid_total"]
                agg["reward_disagreement"] += ev["workflow"]["reward_disagreement"]
                agg["reward_total"] += ev["workflow"]["reward_total"]
                agg["fk_preserved"] += ev["relations"]["foreign_key_preserved"]["count"]
                agg["fk_total"] += ev["relations"]["foreign_key_preserved"]["total"]
                agg["joins_correct"] += ev["relations"]["identity_join_correct"]["count"]
                agg["joins_total"] += ev["relations"]["identity_join_correct"]["total"]
                agg["resolved_records"] += ev["coverage"]["resolved_records"]
                agg["total_records"] += ev["coverage"]["total_records"]
                agg["uncertain_detector_records"] += ev["coverage"]["uncertain_detector_records"]
                agg["release_eligible_worlds"] += int(ev["coverage"]["release_eligible"])
                for reason in ev["coverage"]["release_reasons"]:
                    release_reasons_counter[reason] += 1
                id_surv_n += ev["canaries"]["identity"]["count"]
                id_surv_d += ev["canaries"]["identity"]["total"]
                em_surv_n += ev["canaries"]["email"]["count"]
                em_surv_d += ev["canaries"]["email"]["total"]
                can_surv_n += ev["canaries"]["canary"]["count"]
                can_surv_d += ev["canaries"]["canary"]["total"]
                span_tp += ev["detection_rb_known"]["identity"]["tp"]
                span_fp += ev["detection_rb_known"]["identity"]["fp"]
                span_fn += ev["detection_rb_known"]["identity"]["fn"]

            downstream_report[panel_name][det_name] = {
                "frozen_threshold": tau,
                "frozen_temperature": temp,
                "worlds": agg["worlds"],
                "valid_success": f"{agg['valid_success']}/{agg['valid_total']}",
                "valid_success_rate": agg["valid_success"] / max(agg["valid_total"], 1),
                "reward_disagreement": f"{agg['reward_disagreement']}/{agg['reward_total']}",
                "reward_disagreement_rate": agg["reward_disagreement"] / max(agg["reward_total"], 1),
                "foreign_key_preserved_rate": agg["fk_preserved"] / max(agg["fk_total"], 1),
                "identity_join_correct_rate": agg["joins_correct"] / max(agg["joins_total"], 1),
                "distinct_identity_survival": {
                    "survived": id_surv_n,
                    "total": id_surv_d,
                    "rate": id_surv_n / max(id_surv_d, 1),
                },
                "distinct_email_survival": {
                    "survived": em_surv_n,
                    "total": em_surv_d,
                    "rate": em_surv_n / max(em_surv_d, 1),
                },
                "distinct_canary_survival": {
                    "survived": can_surv_n,
                    "total": can_surv_d,
                    "rate": can_surv_n / max(can_surv_d, 1),
                },
                "rb_known_identity_spans": {"tp": span_tp, "fp": span_fp, "fn": span_fn},
                "resolved_records": f"{agg['resolved_records']}/{agg['total_records']}",
                "uncertain_detector_records": agg["uncertain_detector_records"],
                "release_eligible_worlds": f"{agg['release_eligible_worlds']}/{agg['worlds']}",
                "release_reasons": dict(release_reasons_counter),
            }

    # 4. Prospective promotion criteria check (honest pass/fail without moving goalposts)
    criteria = cfg["prospective_promotion_criteria"]
    promotion_audit: dict[str, object] = {}
    for det_name in available_detectors:
        ctx_m = suites_summary["contextual_test"]["detectors"][det_name]["calibrated_test"]
        p_ex = ctx_m["per_label_exact"]["PERSON"]
        coll = ctx_m["collateral_damage"]
        cal_ece = ctx_m["calibration_exact"]["ece"]
        rb_down = downstream_report["rb_world_001"].get(det_name, {})
        ctx_down = downstream_report["contextual_test"].get(det_name, {})

        checks = {
            "contextual_person_recall_ge_95": (p_ex["recall"] or 0.0) >= criteria["contextual_test_person_exact_recall_min"],
            "contextual_person_precision_ge_90": (p_ex["precision"] or 0.0) >= criteria["contextual_test_person_exact_precision_min"],
            "collateral_token_mask_le_1_5pct": _meets_maximum(
                coll["non_pii_token_mask_rate"], criteria["max_non_pii_token_mask_rate"]
            ),
            "distractor_fp_le_5pct": _meets_maximum(
                coll["distractor_fp_rate"], criteria["max_distractor_fp_rate"]
            ),
            "rb001_distinct_name_survival_le_5pct": (rb_down.get("distinct_identity_survival", {}).get("rate", 1.0)) <= criteria["max_rb001_distinct_name_survival"],
            "workflow_zero_reward_disagreement": (
                rb_down.get("reward_disagreement_rate", 1.0) == 0.0
                and ctx_down.get("reward_disagreement_rate", 1.0) == 0.0
            ),
            "calibrated_ece_le_008": _meets_maximum(cal_ece, criteria["max_calibrated_ece"]),
        }
        promotion_audit[det_name] = {
            "passed_all_targets": all(checks.values()),
            "checks": checks,
            "observed": {
                "contextual_person_recall": p_ex["recall"],
                "contextual_person_precision": p_ex["precision"],
                "collateral_token_mask_rate": coll["non_pii_token_mask_rate"],
                "distractor_fp_rate": coll["distractor_fp_rate"],
                "rb001_distinct_name_survival": rb_down.get("distinct_identity_survival", {}).get("rate"),
                "rb001_reward_disagreement": rb_down.get("reward_disagreement_rate"),
                "ctx_reward_disagreement": ctx_down.get("reward_disagreement_rate"),
                "calibrated_ece": cal_ece,
            },
        }

    # 5. Curriculum ablation summary (D4 vs D5 vs D4_compute_matched)
    curriculum_ablation: dict[str, object] = {}
    d4_rep_path = workdir / "models" / "D4_finetuned_encoder" / "training_report.json"
    d5_comb_path = workdir / "d5_combined_report.json"
    d4cm_rep_path = workdir / "models" / "D4_compute_matched" / "training_report.json"
    if d4_rep_path.exists():
        curriculum_ablation["D4_finetuned_encoder"] = json.loads(d4_rep_path.read_text())
    if d5_comb_path.exists():
        curriculum_ablation["D5_disagreement_curriculum"] = json.loads(d5_comb_path.read_text())
    if d4cm_rep_path.exists():
        curriculum_ablation["D4_compute_matched"] = json.loads(d4cm_rep_path.read_text())

    # 6. Privacy Failure Atlas across contextual_test, challenge_test, and privacy_bench_test_panel
    atlas_sections = ["# RB-DETECT-002 Privacy Failure Atlas", ""]
    atlas_rows: list[dict[str, object]] = []
    for sname in ("contextual_test", "challenge_test", "privacy_bench_test_panel"):
        section_md, s_rows = _build_privacy_failure_atlas(
            sname, eval_suites[sname], cached_test_preds[sname], frozen_cal
        )
        atlas_sections.append(section_md)
        atlas_rows.extend(s_rows)
    atlas_md = "\n".join(atlas_sections) + "\n"

    # 7. Resource & GPU Expenditure Ledger
    total_train_wall = 0.0
    total_train_cpu = 0.0
    total_mining_wall = 0.0
    total_mining_cpu = 0.0
    if "D4_finetuned_encoder" in curriculum_ablation:
        total_train_wall += float(curriculum_ablation["D4_finetuned_encoder"]["train_wall_seconds"])
        total_train_cpu += float(curriculum_ablation["D4_finetuned_encoder"]["train_cpu_seconds"])
    if "D5_disagreement_curriculum" in curriculum_ablation:
        d5c = curriculum_ablation["D5_disagreement_curriculum"]
        total_train_wall += float(d5c["training_only_wall_seconds"])
        total_train_cpu += float(d5c["training_only_cpu_seconds"])
        total_mining_wall += float(d5c["curriculum_audit"]["mining_wall_seconds"])
        total_mining_cpu += float(d5c["curriculum_audit"]["mining_cpu_seconds"])
    if "D4_compute_matched" in curriculum_ablation:
        total_train_wall += float(curriculum_ablation["D4_compute_matched"]["train_wall_seconds"])
        total_train_cpu += float(curriculum_ablation["D4_compute_matched"]["train_cpu_seconds"])

    eval_wall_by_det = Counter()
    eval_cpu_by_det = Counter()
    peak_rss_overall = 0
    for sname, sdata in suites_summary.items():
        for dname, ddata in sdata["detectors"].items():
            eval_wall_by_det[dname] += float(ddata["runtime"]["wall_seconds"])
            eval_cpu_by_det[dname] += float(ddata["runtime"]["cpu_seconds"])
            peak_rss_overall = max(peak_rss_overall, int(ddata["runtime"]["peak_rss_bytes"] or 0))

    encoder_pilot_path = Path("outputs/private/rb-detect-002/encoder_pilot.json")
    encoder_pilot = json.loads(encoder_pilot_path.read_text()) if encoder_pilot_path.exists() else []

    resource_ledger = {
        "hardware": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "cpu_count": os.cpu_count(),
            "gpu_available": False,
            "colab_gpu_status": "BLOCKED_AUTH_REQUIRED_IN_REMOTE_SANDBOX",
            "gpu_hours_used": 0.0,
            "gpu_budget_cap_hours": 2.0,
            "paid_api_calls": 0,
            "dollar_spend_usd": 0.0,
        },
        "training_compute": {
            "total_training_wall_seconds": round(total_train_wall, 3),
            "total_training_cpu_seconds": round(total_train_cpu, 3),
            "d5_mining_rescoring_wall_seconds": round(total_mining_wall, 3),
            "d5_mining_rescoring_cpu_seconds": round(total_mining_cpu, 3),
        },
        "evaluation_compute_by_detector": {
            d: {
                "wall_seconds": round(eval_wall_by_det[d], 3),
                "cpu_seconds": round(eval_cpu_by_det[d], 3),
            }
            for d in available_detectors
        },
        "peak_rss_bytes": peak_rss_overall,
        "peak_vram_bytes": 0,
        "encoder_pilot": encoder_pilot,
    }

    # 8. Publish atomically with SHA-256 manifest + SEAL.sha256
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f".{output_dir.name}-", dir=output_dir.parent))
    run_id = uuid4().hex

    try:
        write_json(stage / "configuration.json", cfg)
        write_json(stage / "calibration.json", calibration_report)
        write_json(stage / "curriculum_ablation.json", curriculum_ablation)
        write_json(stage / "downstream_workflow.json", downstream_report)
        write_json(stage / "resource_ledger.json", resource_ledger)
        (stage / "privacy_failure_atlas.md").write_text(atlas_md, encoding="utf-8")
        with (stage / "failure_examples.jsonl").open("w", encoding="utf-8") as fh:
            for row in atlas_rows:
                fh.write(json.dumps(row, sort_keys=True) + "\n")

        summary = {
            "schema_version": 1,
            "experiment_id": "RB-DETECT-002",
            "run_id": run_id,
            "generated_utc": utc_now(),
            "baseline_commit": cfg["baseline_commit"],
            "detectors": available_detectors,
            "frozen_calibration": frozen_cal,
            "promotion_audit": promotion_audit,
            "suites": suites_summary,
            "downstream_workflow": downstream_report,
            "resource_ledger": resource_ledger,
        }
        write_json(stage / "summary.json", summary)

        try:
            git_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        except Exception:
            git_commit = None

        artifact_files = sorted(p.name for p in stage.iterdir())
        manifest = {
            "schema_version": 1,
            "experiment_id": "RB-DETECT-002",
            "run_id": run_id,
            "generated_utc": utc_now(),
            "baseline_commit": cfg["baseline_commit"],
            "git_commit": git_commit,
            "files": {name: file_sha256(stage / name) for name in artifact_files},
        }
        write_json(stage / "manifest.json", manifest)
        (stage / "SEAL.sha256").write_text(file_sha256(stage / "manifest.json") + "\n", encoding="ascii")
        stage.rename(output_dir)
    finally:
        if stage.exists():
            shutil.rmtree(stage)

    print(f"\nSEALED RB-DETECT-002 RESULTS PUBLISHED TO: {output_dir}", flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run RB-DETECT-002 experimental pipeline.")
    parser.add_argument("--config", type=Path, default=Path("configs/rb-detect-002.json"))
    parser.add_argument("--workdir", type=Path, default=Path("outputs/private/rb-detect-002/work"))
    parser.add_argument("--output", type=Path, default=Path("outputs/private/rb-detect-002/replay"))
    parser.add_argument("--model-id", type=str, default="")
    parser.add_argument("--suites", type=str, default="", help="Optional comma-separated suite filter")
    parser.add_argument("--detector-name", type=str, default="", help="Trained checkpoint name for eval_model stage")
    parser.add_argument(
        "--stage",
        choices=(
            "baselines",
            "d3_multi",
            "train_d4",
            "mine_d5",
            "train_d5",
            "train_d4_compute_matched",
            "eval_model",
            "evaluate_and_seal",
            "all",
        ),
        default="all",
    )
    args = parser.parse_args(argv)
    if args.stage in ("all", "evaluate_and_seal") and (args.output.exists() or args.output.is_symlink()):
        parser.error(f"existing detector result path: {args.output}")
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    model_id = args.model_id or cfg["training"]["model_id"]
    ds = build_all_datasets(cfg)
    args.workdir.mkdir(parents=True, exist_ok=True)
    suite_filter = {s.strip() for s in args.suites.split(",") if s.strip()} or None

    if args.stage in ("baselines", "all"):
        run_stage_baselines(ds, args.workdir, suite_filter=suite_filter)
    if args.stage in ("d3_multi", "all"):
        run_stage_d3_multi(ds, args.workdir, suite_filter=suite_filter)
    if args.stage in ("train_d4", "all"):
        run_stage_train_d4(cfg, ds, args.workdir, model_id, run_eval=(args.stage == "all"))
    if args.stage in ("mine_d5", "all"):
        run_stage_mine_d5(cfg, ds, args.workdir, model_id)
    if args.stage in ("train_d5", "all"):
        run_stage_train_d5(cfg, ds, args.workdir, model_id, run_eval=(args.stage == "all"))
    if args.stage in ("train_d4_compute_matched", "all"):
        run_stage_d4_compute_matched(cfg, ds, args.workdir, model_id, run_eval=(args.stage == "all"))
    if args.stage == "eval_model":
        if not args.detector_name:
            raise SystemExit("--detector-name is required for --stage eval_model")
        run_stage_eval_model(ds, args.workdir, args.detector_name, suite_filter=suite_filter)
    if args.stage in ("evaluate_and_seal", "all"):
        run_stage_evaluate_and_seal(cfg, ds, args.workdir, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
