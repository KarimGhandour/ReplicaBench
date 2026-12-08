"""End-to-end sealed CPU experiment runner for RB-WORLD-002.

Enforces strict scientific split hygiene:
- `train`: model parameter fitting, scaler fitting, Splink EM, and training-only hard-negative mining.
- `dev`: early checkpoint selection and empirical L5-vs-L4 justification gate.
- `calibration`: untouched by training/dev; 1-parameter temperature calibration and threshold freezing.
- `test`: locked holdout evaluated strictly with frozen models, calibrators, and thresholds.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import shutil
import sqlite3
import subprocess
import sys
import tempfile
from time import perf_counter, process_time
from typing import Any
from uuid import uuid4

import numpy as np

from .calibration import (
    AbstentionThreshold,
    TemperatureCalibrator,
    calibration_metrics,
    compute_risk_coverage_curve,
    fit_temperature_scaling,
    select_thresholds_on_calibration,
    sigmoid,
)
from .evaluation import (
    PRIMARY_PAIRED_CONTRASTS,
    evaluate_world_v2,
    iter_errors_v2,
    paired_contrast,
    prepare_source_v2,
    summarize_arm_events,
)
from .features import ALL_FEATURE_NAMES, BASE_FEATURE_NAMES, build_candidate_pool
from .leakage import audit_partition_disjointness, audit_world_observable_isolation
from .models import HeuristicScorerV2, LinearPairScorer, NeuralPairScorer, SplinkPairScorer
from .train import build_pair_dataset, train_neural_pair_scorer
from .world import FAMILIES_V2, PROFILES_V2, WorldV2, generate_world_v2, project_observable


SEALED_FILES_V2 = {
    "configuration.json",
    "split_manifest.json",
    "leakage_audit.json",
    "training_report.json",
    "calibration_report.json",
    "dev_gate_report.json",
    "world_events.jsonl",
    "paiec_ledger.jsonl",
    "errors.jsonl",
    "summary.json",
    "ledger.jsonl",
}


def json_bytes(data: Any) -> bytes:
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def write_json(path: Path, data: Any) -> None:
    path.write_bytes(json_bytes(data) + b"\n")


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("wb") as fh:
        for row in rows:
            fh.write(json_bytes(row) + b"\n")


def file_hash(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def timestamp_utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def peak_rss_bytes() -> int | None:
    try:
        import resource
    except ImportError:
        return None
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == "darwin" else peak * 1024


def source_provenance_v2() -> tuple[str, str | None, bool | None]:
    v2_dir = Path(__file__).parent
    files = sorted(v2_dir.glob("*.py"))
    digest = sha256(json_bytes({f.name: file_hash(f) for f in files})).hexdigest()
    repo_root = Path(__file__).resolve().parents[3]
    try:
        git_commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=repo_root, text=True, stderr=subprocess.DEVNULL
        ).strip()
        dirty = subprocess.check_output(
            ["git", "status", "--porcelain", "--", "src", "configs"], cwd=repo_root, text=True
        )
    except (FileNotFoundError, subprocess.CalledProcessError):
        return digest, None, None
    return digest, git_commit, bool(dirty)


def load_configuration_v2(path: Path | str) -> dict[str, Any]:
    config = read_json(Path(path))
    if not isinstance(config, dict) or config.get("schema_version") != 2:
        raise ValueError("expected schema_version == 2 configuration")
    expected_splits = set(FAMILIES_V2)
    if set(config.get("splits", {})) != expected_splits:
        raise ValueError(f"splits must match {sorted(expected_splits)}")
    all_seeds: list[int] = []
    for sp in FAMILIES_V2:
        seeds = config["splits"][sp]
        if not isinstance(seeds, list) or not seeds or any(type(s) is not int or s < 0 for s in seeds):
            raise ValueError(f"split {sp} must contain nonempty non-negative integer seeds")
        all_seeds.extend(seeds)
    if len(all_seeds) != len(set(all_seeds)):
        raise ValueError("world seeds must be unique across all splits")
    if any(p not in PROFILES_V2 for p in config.get("profiles", [])):
        raise ValueError("unknown profile in config")
    tseeds = config.get("training_seeds", [])
    if not isinstance(tseeds, list) or len(tseeds) < 3 or len(set(tseeds)) != len(tseeds):
        raise ValueError("at least 3 distinct explicit training_seeds are required")
    return config


def build_split_manifest_v2(
    config: dict[str, Any],
    *,
    include_splits: tuple[str, ...] = ("train", "calibration", "dev", "test"),
) -> tuple[dict[str, Any], dict[str, list[WorldV2]], dict[str, Any]]:
    """Generate worlds across requested splits and audit disjointness + observable isolation."""
    worlds_by_split: dict[str, list[WorldV2]] = {}
    partitions: dict[str, Any] = {}
    isolation_audits: list[dict[str, Any]] = []

    for split in include_splits:
        entries = []
        split_worlds = []
        for idx, seed in enumerate(config["splits"][split]):
            profile = config["profiles"][idx % len(config["profiles"])]
            world = generate_world_v2(seed, split, task_count=config["task_count"], profile=profile)
            iso = audit_world_observable_isolation(world)
            isolation_audits.append(iso)
            world_payload = {
                "seed": world.seed,
                "world_id": world.world_id,
                "split": world.split,
                "profile": world.profile,
                "records": [asdict(r) for r in world.records],
                "tasks": [asdict(t) for t in world.tasks],
                "truth": world.truth,
                "source_routing": world.source_routing,
            }
            entries.append({
                "seed": seed,
                "world_id": world.world_id,
                "profile": profile,
                "tenants": sorted({r.tenant for r in world.records}),
                "records": len(world.records),
                "entities": len(set(world.truth.values())),
                "tasks": len(world.tasks),
                "resolvable_tasks": sum(t.resolvable for t in world.tasks),
                "unresolvable_tasks": sum(not t.resolvable for t in world.tasks),
                "world_sha256": sha256(json_bytes(world_payload)).hexdigest(),
            })
            split_worlds.append(world)
        worlds_by_split[split] = split_worlds
        partitions[split] = {"families": list(FAMILIES_V2[split]), "worlds": entries}

    disjoint_report = audit_partition_disjointness(worlds_by_split)
    leakage_audit = {
        "schema_version": 2,
        "partition_disjointness": disjoint_report,
        "worlds_audited": len(isolation_audits),
        "total_gold_ids_leaked": sum(a["gold_ids_leaked"] for a in isolation_audits),
        "total_task_ids_leaked": sum(a["task_ids_leaked"] for a in isolation_audits),
        "total_canaries_leaked": sum(a["canaries_leaked"] for a in isolation_audits),
        "all_worlds_shuffled": all(a["order_shuffled"] for a in isolation_audits),
        "avg_task_entries_with_direct_crm_email": (
            sum(a["task_entries_with_direct_crm_email"] for a in isolation_audits)
            / max(sum(a["total_tasks"] for a in isolation_audits), 1)
        ),
    }
    return {"schema_version": 2, "partitions": partitions}, worlds_by_split, leakage_audit


def _calibrate_and_freeze_thresholds(
    scorer_name: str,
    scorer: Any,
    cal_worlds: list[WorldV2],
    *,
    target_risk: float,
    matched_coverages: list[float],
    bins: int,
) -> tuple[TemperatureCalibrator, dict[str, AbstentionThreshold], dict[str, Any]]:
    """Fit 1-parameter temperature scaling and freeze operating thresholds STRICTLY on calibration."""
    cal_logits: list[float] = []
    cal_labels: list[int] = []
    cal_sparse_flags: list[int] = []
    per_world_pairs: list[tuple[WorldV2, list[tuple[str, str]], list[float]]] = []

    for world in cal_worlds:
        if world.split != "calibration":
            raise ValueError("calibration must run strictly on calibration split")
        obs = project_observable(world.records)
        pool = build_candidate_pool(obs)
        logits = scorer.score_pool_logits(obs, pool)
        per_world_pairs.append((world, list(pool.pairs), logits))
        for (rid, cid), z in zip(pool.pairs, logits):
            cal_logits.append(z)
            cal_labels.append(int(world.truth[rid] == world.truth[cid]))
            cal_sparse_flags.append(int(world.record_metadata[rid]["sparse_evidence"]))

    calibrator = fit_temperature_scaling(cal_logits, cal_labels, bin_count=bins)

    # Record-level calibrated (top_prob, margin, is_correct_anchor) across calibration worlds.
    cal_rec_preds: list[tuple[float, float, bool]] = []
    for world, pairs, logits in per_world_pairs:
        crm_by_gold = {world.truth[r.id]: r.id for r in world.records if r.kind == "crm"}
        by_rec: dict[str, list[tuple[float, str]]] = defaultdict(list)
        for (rid, cid), z in zip(pairs, logits):
            by_rec[rid].append((calibrator.calibrate_logit(z), cid))
        for r in world.records:
            if r.kind == "crm":
                continue
            true_crm = crm_by_gold.get(world.truth[r.id])
            cands = sorted(by_rec.get(r.id, []), key=lambda item: (-item[0], item[1]))
            if not cands:
                cal_rec_preds.append((0.0, 0.0, False))
            else:
                tp, top_c = cands[0]
                sp = cands[1][0] if len(cands) >= 2 else 0.0
                cal_rec_preds.append((tp, round(tp - sp, 6), top_c == true_crm))

    thresholds = select_thresholds_on_calibration(
        cal_rec_preds,
        target_risk=target_risk,
        matched_coverages=matched_coverages,
    )
    sparse_raw_p = [sigmoid(z) for z, sp in zip(cal_logits, cal_sparse_flags) if sp]
    sparse_post_p = [calibrator.calibrate_logit(z) for z, sp in zip(cal_logits, cal_sparse_flags) if sp]
    sparse_y = [y for y, sp in zip(cal_labels, cal_sparse_flags) if sp]
    sparse_pre = calibration_metrics(sparse_raw_p, sparse_y, bin_count=bins)
    sparse_post = calibration_metrics(sparse_post_p, sparse_y, bin_count=bins)

    report = {
        "scorer": scorer_name,
        "calibrator": asdict(calibrator),
        "sparse_stratum_calibration": {
            "count": sparse_pre["count"],
            "pre_brier": sparse_pre["brier"],
            "post_brier": sparse_post["brier"],
            "pre_ece": sparse_pre["ece"],
            "post_ece": sparse_post["ece"],
        },
        "calibration_risk_coverage": compute_risk_coverage_curve(cal_rec_preds),
        "frozen_thresholds": {k: asdict(v) for k, v in thresholds.items()},
    }
    return calibrator, thresholds, report


def _train_and_calibrate_all(
    config: dict[str, Any],
    worlds_by_split: dict[str, list[WorldV2]],
) -> dict[str, Any]:
    """Train all tournament contenders on `train`, gate L5 on `dev`, calibrate strictly on `calibration`."""
    train_worlds = worlds_by_split["train"]
    dev_worlds = worlds_by_split["dev"]
    cal_worlds = worlds_by_split["calibration"]
    train_ds = build_pair_dataset(train_worlds, "train")
    dev_ds = build_pair_dataset(dev_worlds, "dev")

    training_cfg = config["training"]
    cal_cfg = config["calibration"]
    seeds: list[int] = list(config["training_seeds"])
    primary_seed = seeds[0]

    trained_models: dict[str, Any] = {}
    neural_by_seed: dict[str, dict[int, NeuralPairScorer]] = {
        "L4_mlp_lexical": {},
        "L5_relational_neural": {},
    }
    training_records: list[dict[str, Any]] = []
    checkpoint_blobs: dict[str, dict[str, Any]] = {}

    # 1. L1 Heuristic (zero trained parameters)
    trained_models["L1_heuristic"] = HeuristicScorerV2()

    # 2. L2 Logistic Regression (base 22 lexical features) & L2_logreg_rel (32 features ablation)
    for use_rel in (False, True):
        t0, c0 = perf_counter(), process_time()
        lin = LinearPairScorer.fit(train_ds.X, train_ds.y, use_relational=use_rel, seed=primary_seed)
        wall_s, cpu_s = perf_counter() - t0, process_time() - c0
        trained_models[lin.name] = lin
        checkpoint_blobs[f"{lin.name}.weights.json"] = lin.to_dict()
        training_records.append({
            "model": lin.name,
            "architecture": "LogisticRegression",
            "use_relational": use_rel,
            "feature_count": len(lin.feature_names),
            "train_seed": primary_seed,
            "checkpoint_sha256": lin.checkpoint_sha256,
            "wall_seconds": round(wall_s, 4),
            "cpu_seconds": round(cpu_s, 4),
        })

    # 3. L3 Splink 4 (DuckDB Fellegi-Sunter probabilistic record linkage)
    t0, c0 = perf_counter(), process_time()
    train_obs = [project_observable(w.records) for w in train_worlds]
    splink_model = SplinkPairScorer.fit(train_obs, seed=primary_seed)
    wall_s, cpu_s = perf_counter() - t0, process_time() - c0
    trained_models["L3_splink"] = splink_model
    checkpoint_blobs["L3_splink.weights.json"] = splink_model.to_dict()
    training_records.append({
        "model": "L3_splink",
        "architecture": "Splink4_FellegiSunter_DuckDB",
        "use_relational": False,
        "train_seed": primary_seed,
        "checkpoint_sha256": splink_model.checkpoint_sha256,
        "wall_seconds": round(wall_s, 4),
        "cpu_seconds": round(cpu_s, 4),
    })

    # 4. L4 (LexicalPairMLP) & L5 (RelationalContextNet) across all 3 explicit seeds!
    for arm_name, use_rel in (("L4_mlp_lexical", False), ("L5_relational_neural", True)):
        for seed in seeds:
            scorer = train_neural_pair_scorer(
                train_ds,
                dev_ds,
                use_relational=use_rel,
                seed=seed,
                config=training_cfg,
            )
            neural_by_seed[arm_name][seed] = scorer
            checkpoint_blobs[f"{arm_name}_seed{seed}.weights.json"] = scorer.export_weights_dict()
            training_records.append({
                "model": arm_name,
                "seed": seed,
                "checkpoint_sha256": scorer.checkpoint_sha256,
                **scorer.training_summary,
            })
        trained_models[arm_name] = neural_by_seed[arm_name][primary_seed]

    # 5. Calibrate & freeze thresholds STRICTLY on `calibration` split for EVERY scorer (and every neural seed)!
    calibrators: dict[str, TemperatureCalibrator] = {}
    thresholds_by_key: dict[str, dict[str, AbstentionThreshold]] = {}
    calibration_reports: dict[str, Any] = {}

    for name in ("L1_heuristic", "L2_logreg", "L2_logreg_rel", "L3_splink"):
        cal, thr, rep = _calibrate_and_freeze_thresholds(
            name,
            trained_models[name],
            cal_worlds,
            target_risk=float(cal_cfg["target_false_merge_risk"]),
            matched_coverages=list(cal_cfg["matched_coverage_targets"]),
            bins=int(cal_cfg["bins"]),
        )
        calibrators[name] = cal
        thresholds_by_key[name] = thr
        calibration_reports[name] = rep

    for arm_name in ("L4_mlp_lexical", "L5_relational_neural"):
        for seed in seeds:
            key = f"{arm_name}__seed{seed}"
            cal, thr, rep = _calibrate_and_freeze_thresholds(
                key,
                neural_by_seed[arm_name][seed],
                cal_worlds,
                target_risk=float(cal_cfg["target_false_merge_risk"]),
                matched_coverages=list(cal_cfg["matched_coverage_targets"]),
                bins=int(cal_cfg["bins"]),
            )
            calibrators[key] = cal
            thresholds_by_key[key] = thr
            calibration_reports[key] = rep
            if seed == primary_seed:
                calibrators[arm_name] = cal
                thresholds_by_key[arm_name] = thr

    # 6. Empirical Development Decision Gate: evaluate all contenders on `dev` to verify whether
    #    relational context (L5) justifies inclusion over lexical alone (L4)!
    dev_sources = {w.world_id: prepare_source_v2(w) for w in dev_worlds}
    dev_summaries: dict[str, Any] = {}
    for arm_name in (
        "L0_exact",
        "L1_heuristic",
        "L2_logreg",
        "L2_logreg_rel",
        "L3_splink",
        "L4_mlp_lexical",
        "L5_relational_neural",
        "Oracle",
    ):
        ev_list = []
        for w in dev_worlds:
            sc = trained_models.get(arm_name)
            cal = calibrators.get(arm_name)
            thr = thresholds_by_key.get(arm_name, {}).get("risk_guarded")
            ev, _ = evaluate_world_v2(
                w,
                arm_name,
                scorer=sc,
                calibrator=cal,
                threshold=thr,
                operating_regime="risk_guarded",
                abstain=True,
                train_seed=primary_seed if arm_name in ("L4_mlp_lexical", "L5_relational_neural") else None,
                source=dev_sources[w.world_id],
            )
            ev_list.append(ev)
        s = summarize_arm_events(ev_list, seed=config["bootstrap_seed"], repetitions=200)
        dev_summaries[arm_name] = {
            "valid_success_rate": s["metrics"]["valid_success"]["rate"],
            "valid_resolvable_success_rate": s["metrics"]["valid_resolvable_success"]["rate"],
            "valid_wrong_entity_rate": s["metrics"]["valid_wrong_entity_action"]["rate"],
            "reward_disagreement_rate": s["metrics"]["reward_disagreement"]["rate"],
            "pair_f1": s["linkage"]["f1"],
            "b_cubed_f1": s["linkage"]["b_cubed_f1"],
            "cal_post_brier": s["calibration_post"]["brier"],
            "cal_post_ece": s["calibration_post"]["ece"],
            "aurc": (s["record_decisions"]["risk_coverage_curve"] or {}).get("aurc"),
            "non_crm_coverage": s["record_decisions"]["coverage"],
        }

    l4_dev = dev_summaries["L4_mlp_lexical"]
    l5_dev = dev_summaries["L5_relational_neural"]
    l5_justified = bool(
        (l5_dev["pair_f1"] or 0.0) > (l4_dev["pair_f1"] or 0.0) + 0.01
        or (l5_dev["valid_resolvable_success_rate"] or 0.0)
        > (l4_dev["valid_resolvable_success_rate"] or 0.0) + 0.01
    )
    dev_gate_report = {
        "dev_worlds": len(dev_worlds),
        "dev_tasks": sum(len(w.tasks) for w in dev_worlds),
        "dev_contender_metrics": dev_summaries,
        "l5_minus_l4_pair_f1_dev": round((l5_dev["pair_f1"] or 0.0) - (l4_dev["pair_f1"] or 0.0), 6),
        "l5_minus_l4_resolvable_success_dev": round(
            (l5_dev["valid_resolvable_success_rate"] or 0.0)
            - (l4_dev["valid_resolvable_success_rate"] or 0.0),
            6,
        ),
        "l5_justified_for_locked_test": l5_justified,
        "decision_rationale": (
            "Promoted L5_relational_neural to locked-test tournament: relational graph context "
            "improved dev pairwise F1 and/or resolvable semantic workflow success over lexical-only L4."
            if l5_justified
            else "L5_relational_neural did not exceed L4_mlp_lexical on dev; retained as negative diagnostic."
        ),
    }

    return {
        "train_ds": train_ds,
        "dev_ds": dev_ds,
        "trained_models": trained_models,
        "neural_by_seed": neural_by_seed,
        "calibrators": calibrators,
        "thresholds": thresholds_by_key,
        "training_report": {
            "schema_version": 2,
            "feature_schema": {
                "base_features": list(BASE_FEATURE_NAMES),
                "relational_features": list(ALL_FEATURE_NAMES[len(BASE_FEATURE_NAMES) :]),
                "base_dim": len(BASE_FEATURE_NAMES),
                "all_dim": len(ALL_FEATURE_NAMES),
            },
            "training_seeds": seeds,
            "train_worlds": len(train_worlds),
            "dev_worlds": len(dev_worlds),
            "train_pairs": int(len(train_ds.y)),
            "train_positives": int(train_ds.y.sum()),
            "dev_pairs": int(len(dev_ds.y)),
            "dev_positives": int(dev_ds.y.sum()),
            "runs": training_records,
        },
        "calibration_report": {
            "schema_version": 2,
            "calibration_worlds": len(cal_worlds),
            "target_false_merge_risk": cal_cfg["target_false_merge_risk"],
            "matched_coverage_targets": cal_cfg["matched_coverage_targets"],
            "models": calibration_reports,
        },
        "dev_gate_report": dev_gate_report,
        "checkpoints": checkpoint_blobs,
    }


def run_dev_calibration_study(config_path: Path | str, output: Path | str) -> dict[str, Any]:
    """Run ONLY train + dev + calibration (never loading or touching locked test worlds)."""
    config = load_configuration_v2(config_path)
    out_dir = Path(output).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    split_manifest, worlds_by_split, leakage_audit = build_split_manifest_v2(
        config, include_splits=("train", "calibration", "dev")
    )
    bundle = _train_and_calibrate_all(config, worlds_by_split)
    write_json(out_dir / "leakage_audit.json", leakage_audit)
    write_json(out_dir / "training_report.json", bundle["training_report"])
    write_json(out_dir / "calibration_report.json", bundle["calibration_report"])
    write_json(out_dir / "dev_gate_report.json", bundle["dev_gate_report"])
    return {
        "leakage_audit": leakage_audit,
        "dev_gate_report": bundle["dev_gate_report"],
        "calibration_summary": {
            name: {
                "temperature": rep["calibrator"]["temperature"],
                "pre_brier": round(rep["calibrator"]["pre_brier"], 5),
                "post_brier": round(rep["calibrator"]["post_brier"], 5),
                "pre_ece": round(rep["calibrator"]["pre_ece"], 5),
                "post_ece": round(rep["calibrator"]["post_ece"], 5),
                "risk_guarded_threshold": rep["frozen_thresholds"]["risk_guarded"],
            }
            for name, rep in bundle["calibration_report"]["models"].items()
            if "__seed" not in name
        },
    }


def _aggregate_seed_variation(
    per_seed_summaries: dict[int, dict[str, Any]],
) -> dict[str, Any]:
    """Compute mean, std, min, and max across training seeds for key metrics."""
    keys = (
        ("valid_success", lambda s: s["metrics"]["valid_success"]["rate"]),
        ("valid_resolvable_success", lambda s: s["metrics"]["valid_resolvable_success"]["rate"]),
        ("valid_wrong_entity_action", lambda s: s["metrics"]["valid_wrong_entity_action"]["rate"]),
        ("reward_disagreement", lambda s: s["metrics"]["reward_disagreement"]["rate"]),
        ("semantic_false_pass", lambda s: s["metrics"]["semantic_false_pass"]["rate"]),
        ("pair_f1", lambda s: s["linkage"]["f1"]),
        ("b_cubed_f1", lambda s: s["linkage"]["b_cubed_f1"]),
        ("cal_post_brier", lambda s: s["calibration_post"]["brier"]),
        ("cal_post_ece", lambda s: s["calibration_post"]["ece"]),
        ("non_crm_coverage", lambda s: s["record_decisions"]["coverage"]),
        ("aurc", lambda s: (s["record_decisions"]["risk_coverage_curve"] or {}).get("aurc")),
    )
    out: dict[str, Any] = {"seeds": sorted(per_seed_summaries)}
    metrics_agg = {}
    for label, fn in keys:
        vals = [fn(per_seed_summaries[s]) for s in sorted(per_seed_summaries)]
        numeric = [float(v) for v in vals if v is not None]
        if not numeric:
            metrics_agg[label] = {"values": vals, "mean": None, "std": None, "min": None, "max": None}
        else:
            arr = np.asarray(numeric, dtype=np.float64)
            metrics_agg[label] = {
                "values": {str(s): vals[i] for i, s in enumerate(sorted(per_seed_summaries))},
                "mean": float(arr.mean()),
                "std": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
                "min": float(arr.min()),
                "max": float(arr.max()),
            }
    out["metrics"] = metrics_agg
    return out


def semantic_hash_v2(path: Path) -> str:
    digest = sha256()
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            ev = json.loads(line)
            ev.pop("resources", None)
            digest.update(json_bytes(ev) + b"\n")
    return digest.hexdigest()


def run_experiment_v2(config_path: Path | str, output: Path | str) -> dict[str, Any]:
    """Execute the complete prospective RB-WORLD-002 tournament and seal all evidence."""
    config = load_configuration_v2(config_path)
    out_dir = Path(output).resolve()
    if out_dir.exists():
        raise FileExistsError(f"experiment directory already exists: {out_dir}")
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f".{out_dir.name}-", dir=out_dir.parent))

    started = timestamp_utc()
    wall_start = perf_counter()
    cpu_start = process_time()
    run_id = uuid4().hex

    try:
        split_manifest, worlds_by_split, leakage_audit = build_split_manifest_v2(config)
        code_sha, git_commit, source_dirty = source_provenance_v2()

        write_json(stage / "configuration.json", config)
        write_json(stage / "split_manifest.json", split_manifest)
        write_json(stage / "leakage_audit.json", leakage_audit)

        # Train on `train`, gate on `dev`, calibrate & freeze thresholds strictly on `calibration`.
        bundle = _train_and_calibrate_all(config, worlds_by_split)
        write_json(stage / "training_report.json", bundle["training_report"])
        write_json(stage / "calibration_report.json", bundle["calibration_report"])
        write_json(stage / "dev_gate_report.json", bundle["dev_gate_report"])

        ckpt_dir = stage / "checkpoints"
        ckpt_dir.mkdir()
        ckpt_hashes: dict[str, str] = {}
        for filename, blob in sorted(bundle["checkpoints"].items()):
            path = ckpt_dir / filename
            write_json(path, blob)
            ckpt_hashes[f"checkpoints/{filename}"] = file_hash(path)

        # Evaluate ONCE on the LOCKED `test` split!
        test_worlds = worlds_by_split["test"]
        test_sources = {w.world_id: prepare_source_v2(w) for w in test_worlds}
        seeds: list[int] = list(config["training_seeds"])
        primary_seed = seeds[0]
        trained_models = bundle["trained_models"]
        neural_by_seed = bundle["neural_by_seed"]
        calibrators = bundle["calibrators"]
        thresholds = bundle["thresholds"]

        all_events: list[dict[str, Any]] = []
        all_paiec: list[dict[str, Any]] = []

        # Primary tournament arms at frozen risk-guarded operating point (+ L0_exact and Oracle).
        primary_arms = [
            "L0_exact",
            "L1_heuristic",
            "L2_logreg",
            "L2_logreg_rel",
            "L3_splink",
            "L4_mlp_lexical",
            "L5_relational_neural",
            "Oracle",
        ]
        # 1) Risk-guarded primary panel (primary seed for L4/L5 + all other arms)
        for arm in primary_arms:
            sc = trained_models.get(arm)
            cal = calibrators.get(arm)
            thr = thresholds.get(arm, {}).get("risk_guarded")
            t_seed = primary_seed if arm in ("L4_mlp_lexical", "L5_relational_neural") else None
            for w in test_worlds:
                ev, rows = evaluate_world_v2(
                    w,
                    arm,
                    scorer=sc,
                    calibrator=cal,
                    threshold=thr,
                    operating_regime="risk_guarded",
                    abstain=True,
                    train_seed=t_seed,
                    source=test_sources[w.world_id],
                )
                all_events.append(ev)
                all_paiec.extend(rows)

        # 2) Multi-seed panels for L4 and L5 across remaining seeds (202, 303) at risk_guarded!
        for arm in ("L4_mlp_lexical", "L5_relational_neural"):
            for seed in seeds[1:]:
                key = f"{arm}__seed{seed}"
                sc = neural_by_seed[arm][seed]
                cal = calibrators[key]
                thr = thresholds[key]["risk_guarded"]
                for w in test_worlds:
                    ev, rows = evaluate_world_v2(
                        w,
                        arm,
                        scorer=sc,
                        calibrator=cal,
                        threshold=thr,
                        operating_regime=f"risk_guarded_seed_{seed}",
                        abstain=True,
                        train_seed=seed,
                        source=test_sources[w.world_id],
                    )
                    all_events.append(ev)
                    all_paiec.extend(rows)

        # 3) Coverage-matched regimes (`cov_75`, `cov_85`) and unabstained diagnostic (`no_abstention`)
        #    for all scored deployable arms so comparison at matched coverage & raw risk is explicit!
        scored_arms = [
            "L1_heuristic",
            "L2_logreg",
            "L2_logreg_rel",
            "L3_splink",
            "L4_mlp_lexical",
            "L5_relational_neural",
        ]
        matched_tags = [f"cov_{int(round(c * 100))}" for c in config["calibration"]["matched_coverage_targets"]]
        for regime_tag in [*matched_tags, "no_abstention"]:
            for arm in scored_arms:
                sc = trained_models[arm]
                cal = calibrators[arm]
                thr = thresholds[arm].get(regime_tag)
                t_seed = primary_seed if arm in ("L4_mlp_lexical", "L5_relational_neural") else None
                for w in test_worlds:
                    ev, rows = evaluate_world_v2(
                        w,
                        arm,
                        scorer=sc,
                        calibrator=cal,
                        threshold=thr,
                        operating_regime=regime_tag,
                        abstain=(regime_tag != "no_abstention"),
                        train_seed=t_seed,
                        source=test_sources[w.world_id],
                    )
                    all_events.append(ev)
                    all_paiec.extend(rows)

        write_jsonl(stage / "world_events.jsonl", all_events)
        write_jsonl(stage / "paiec_ledger.jsonl", all_paiec)
        errors = iter_errors_v2(all_events, all_paiec)
        write_jsonl(stage / "errors.jsonl", errors)

        # Summarize all operating regimes + paired bootstrap contrasts + multi-seed variation!
        by_regime_arm: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
        for ev in all_events:
            by_regime_arm[ev["operating_regime"]][ev["arm"]].append(ev)

        b_seed = int(config["bootstrap_seed"])
        b_reps = int(config["bootstrap_repetitions"])

        regimes_summary: dict[str, Any] = {}
        for regime_name, arm_map in sorted(by_regime_arm.items()):
            arms_out = {
                arm: summarize_arm_events(evs, seed=b_seed, repetitions=b_reps)
                for arm, evs in sorted(arm_map.items())
            }
            paired_out = {}
            if regime_name in {"risk_guarded", *matched_tags, "no_abstention"}:
                for left, right in PRIMARY_PAIRED_CONTRASTS:
                    if left in arm_map and right in arm_map:
                        paired_out[f"{left}-minus-{right}"] = paired_contrast(
                            arm_map[left], arm_map[right], seed=b_seed, repetitions=b_reps
                        )
            regimes_summary[regime_name] = {"arms": arms_out, "paired": paired_out}

        # Seed variation across all 3 seeds for L4 and L5 under risk_guarded!
        seed_variation: dict[str, Any] = {}
        for arm in ("L4_mlp_lexical", "L5_relational_neural"):
            per_seed = {primary_seed: regimes_summary["risk_guarded"]["arms"][arm]}
            for s in seeds[1:]:
                per_seed[s] = regimes_summary[f"risk_guarded_seed_{s}"]["arms"][arm]
            seed_variation[arm] = _aggregate_seed_variation(per_seed)

        summary = {
            "schema": 2,
            "experiment_id": config["experiment_id"],
            "locked_test_worlds": len(test_worlds),
            "locked_test_tasks": sum(len(w.tasks) for w in test_worlds),
            "locked_test_resolvable_tasks": sum(t.resolvable for w in test_worlds for t in w.tasks),
            "locked_test_unresolvable_tasks": sum(not t.resolvable for w in test_worlds for t in w.tasks),
            "primary_training_seed": primary_seed,
            "training_seeds": seeds,
            "regimes": regimes_summary,
            "seed_variation": seed_variation,
            "dev_gate": {
                "l5_justified_for_locked_test": bundle["dev_gate_report"]["l5_justified_for_locked_test"],
                "l5_minus_l4_pair_f1_dev": bundle["dev_gate_report"]["l5_minus_l4_pair_f1_dev"],
                "l5_minus_l4_resolvable_success_dev": bundle["dev_gate_report"][
                    "l5_minus_l4_resolvable_success_dev"
                ],
            },
            "bootstrap": {
                "unit": "world",
                "seed": b_seed,
                "repetitions": b_reps,
                "confidence": 0.95,
                "interval": "percentile",
            },
        }
        write_json(stage / "summary.json", summary)

        import duckdb
        import numpy
        import pandas
        import scipy
        import sklearn
        import splink
        import torch

        runtime = {
            "python": platform.python_version(),
            "sqlite": sqlite3.sqlite_version,
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
            "pid_peak_rss_bytes": peak_rss_bytes(),
            "elapsed_seconds": perf_counter() - wall_start,
            "cpu_seconds": process_time() - cpu_start,
            "gpu_jobs": 0,
            "paid_api_calls": 0,
            "dependencies": {
                "torch": torch.__version__,
                "numpy": numpy.__version__,
                "scipy": scipy.__version__,
                "scikit-learn": sklearn.__version__,
                "pandas": pandas.__version__,
                "duckdb": duckdb.__version__,
                "splink": splink.__version__,
            },
        }
        finished = timestamp_utc()
        write_jsonl(stage / "ledger.jsonl", [
            {"event": "started", "run_id": run_id, "utc": started, "experiment_id": config["experiment_id"]},
            {
                "event": "completed",
                "run_id": run_id,
                "utc": finished,
                "locked_test_worlds": len(test_worlds),
                "world_arm_events": len(all_events),
                "paiec_ledger_rows": len(all_paiec),
            },
        ])

        file_hashes = {name: file_hash(stage / name) for name in sorted(SEALED_FILES_V2)}
        file_hashes.update(ckpt_hashes)

        manifest = {
            "schema_version": 2,
            "run_id": run_id,
            "experiment_id": config["experiment_id"],
            "baseline_commit": config.get("baseline_commit"),
            "started_utc": started,
            "finished_utc": finished,
            "runtime": runtime,
            "configuration_sha256": sha256(json_bytes(config)).hexdigest(),
            "split_manifest_sha256": file_hashes["split_manifest.json"],
            "semantic_events_sha256": semantic_hash_v2(stage / "world_events.jsonl"),
            "paiec_ledger_sha256": file_hashes["paiec_ledger.jsonl"],
            "code_sha256": code_sha,
            "git_commit": git_commit,
            "source_dirty": source_dirty,
            "locked_test_worlds": len(test_worlds),
            "locked_test_tasks": sum(len(w.tasks) for w in test_worlds),
            "world_arm_events": len(all_events),
            "paiec_ledger_rows": len(all_paiec),
            "files": file_hashes,
        }
        write_json(stage / "manifest.json", manifest)
        (stage / "SEAL.sha256").write_text(file_hash(stage / "manifest.json") + "\n", encoding="ascii")
        verify_run_v2(stage)
        stage.rename(out_dir)
        return manifest
    finally:
        if stage.exists():
            shutil.rmtree(stage)


def verify_run_v2(directory: Path | str, *, compare: Path | str | None = None) -> dict[str, Any]:
    """Verify SHA-256 seal, inventory, checkpoints, and optional deterministic replay comparison."""
    run_dir = Path(directory)
    seal = (run_dir / "SEAL.sha256").read_text(encoding="ascii").strip()
    if file_hash(run_dir / "manifest.json") != seal:
        raise ValueError("manifest seal mismatch")
    manifest = read_json(run_dir / "manifest.json")
    if manifest.get("schema_version") != 2:
        raise ValueError("unsupported RB-WORLD-002 manifest version")

    expected_rel = set(manifest["files"]) | {"manifest.json", "SEAL.sha256"}
    actual_rel = {
        str(p.relative_to(run_dir)).replace("\\", "/")
        for p in run_dir.rglob("*")
        if p.is_file() or p.is_symlink()
    }
    if actual_rel != expected_rel:
        raise ValueError(f"sealed inventory mismatch: diff={sorted(actual_rel ^ expected_rel)[:5]}")
    for rel in expected_rel:
        p = run_dir / rel
        if p.is_symlink() or not p.is_file():
            raise ValueError(f"artifact must be a regular file: {rel}")

    if not SEALED_FILES_V2.issubset(set(manifest["files"])):
        raise ValueError("missing required V2 sealed files")

    for rel, digest in manifest["files"].items():
        if file_hash(run_dir / rel) != digest:
            raise ValueError(f"artifact digest mismatch: {rel}")

    if semantic_hash_v2(run_dir / "world_events.jsonl") != manifest["semantic_events_sha256"]:
        raise ValueError("semantic event digest mismatch")
    if manifest["paiec_ledger_sha256"] != manifest["files"]["paiec_ledger.jsonl"]:
        raise ValueError("PAIEC ledger digest mismatch")

    if compare is not None:
        prev = verify_run_v2(compare)
        for key in (
            "configuration_sha256",
            "split_manifest_sha256",
            "semantic_events_sha256",
            "paiec_ledger_sha256",
        ):
            if prev[key] != manifest[key]:
                raise ValueError(f"replayed V2 run differs on {key}")
        if prev["files"]["errors.jsonl"] != manifest["files"]["errors.jsonl"]:
            raise ValueError("replayed V2 run differs on errors.jsonl")
    return manifest
