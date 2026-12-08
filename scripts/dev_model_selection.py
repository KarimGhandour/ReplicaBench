#!/usr/bin/env python3
"""Dev-only pretrained detector and compact encoder architecture selection benchmark.

Never touches locked test splits. Saves empirical selection evidence to
``outputs/private/rb-detect-002/dev_selection.json`` (and copies summary metrics
into the final sealed run report).
"""

from __future__ import annotations

import gc
import json
from pathlib import Path
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from replicabench.detection.baselines import ImprovedRuleDetector, LegacyReplicaBenchDetector
from replicabench.detection.benchmark import generate_contextual_world, load_privacy_bench
from replicabench.detection.metrics import evaluate_predictions
from replicabench.detection.ml.presidio_detector import PresidioDetector
from replicabench.detection.ml.pretrained_detectors import GlinerPIIDetector, HFTokenNERDetector
from replicabench.detection.ml.trainer import TrainingConfig, train_token_classifier


def main() -> None:
    cfg = json.loads(Path("configs/rb-detect-002.json").read_text(encoding="utf-8"))
    profiles = cfg["contextual_worlds"]["profiles"]
    task_count = cfg["contextual_worlds"]["task_count"]

    ctx_train, ctx_dev = [], []
    for idx, seed in enumerate(cfg["contextual_worlds"]["splits"]["train"]):
        _, docs = generate_contextual_world(seed, "train", task_count, profiles[idx % len(profiles)])
        ctx_train.extend(docs)
    for idx, seed in enumerate(cfg["contextual_worlds"]["splits"]["dev"]):
        _, docs = generate_contextual_world(seed, "dev", task_count, profiles[idx % len(profiles)])
        ctx_dev.extend(docs)

    pb = load_privacy_bench()
    pb_dev_slice = [d for d in pb["dev"] if d.format_kind == "privacy_bench_message"][:200]
    pb_train_slice = [d for d in pb["train"] if d.format_kind == "privacy_bench_message"][:1200]

    print(f"Loaded ctx_train={len(ctx_train)}, ctx_dev={len(ctx_dev)}, pb_dev_slice={len(pb_dev_slice)}")
    results: dict[str, object] = {"pretrained_dev_selection": [], "encoder_pilot": []}

    # 1. Pretrained & rule baselines on DEV ONLY
    detectors_specs = [
        ("D0_legacy_regex", "MIT (repo)", lambda: LegacyReplicaBenchDetector()),
        ("D1_improved_rules", "MIT (repo)", lambda: ImprovedRuleDetector()),
        ("D2_presidio_spacy", "MIT", lambda: PresidioDetector()),
        ("D3_bert_base_ner", "MIT", lambda: HFTokenNERDetector("dslim/bert-base-NER", name="D3_bert_base_ner")),
        ("D3_gliner_pii_edge", "Apache-2.0", lambda: GlinerPIIDetector("knowledgator/gliner-pii-edge-v1.0", name="D3_gliner_pii_edge")),
        ("D3_gliner_multi_pii", "Apache-2.0", lambda: GlinerPIIDetector("urchade/gliner_multi_pii-v1", name="D3_gliner_multi_pii")),
    ]

    def _f(v: float | None, digits: int = 4) -> str:
        return "None" if v is None else f"{v:.{digits}f}"

    for name, lic, factory in detectors_specs:
        print(f"\n--- Profiling {name} ({lic}) on DEV ---", flush=True)
        t0 = perf_counter()
        det = factory()
        load_s = perf_counter() - t0

        res_ctx = det.predict_documents(ctx_dev, threshold=0.05)
        m_ctx = evaluate_predictions(ctx_dev, res_ctx.predictions, threshold=0.50, bootstrap_reps=50)

        res_pb = det.predict_documents(pb_dev_slice, threshold=0.05)
        m_pb = evaluate_predictions(pb_dev_slice, res_pb.predictions, threshold=0.50, bootstrap_reps=50)

        row = {
            "name": name,
            "license": lic,
            "load_seconds": round(load_s, 3),
            "ctx_dev_wall_s": round(res_ctx.wall_seconds, 3),
            "ctx_dev_docs_per_s": round(len(ctx_dev) / max(res_ctx.wall_seconds, 1e-6), 2),
            "ctx_dev_person_exact": m_ctx["per_label_exact"]["PERSON"],
            "ctx_dev_person_overlap": m_ctx["per_label_overlap"]["PERSON"],
            "ctx_dev_distractor_fp_rate": m_ctx["collateral_damage"]["distractor_fp_rate"],
            "pb_dev_wall_s": round(res_pb.wall_seconds, 3),
            "pb_dev_docs_per_s": round(len(pb_dev_slice) / max(res_pb.wall_seconds, 1e-6), 2),
            "pb_dev_person_exact": m_pb["per_label_exact"]["PERSON"],
            "pb_dev_person_overlap": m_pb["per_label_overlap"]["PERSON"],
            "peak_rss_mb": round((res_pb.peak_rss_bytes or 0) / (1024 * 1024), 1),
        }
        results["pretrained_dev_selection"].append(row)
        print(
            f"  {name:22s} | ctx_P_F1={_f(row['ctx_dev_person_exact']['f1'])} "
            f"(R={_f(row['ctx_dev_person_exact']['recall'], 3)} P={_f(row['ctx_dev_person_exact']['precision'], 3)}) "
            f"| pb_P_F1={_f(row['pb_dev_person_exact']['f1'])} "
            f"(ovF1={_f(row['pb_dev_person_overlap']['f1'])}) "
            f"| {row['ctx_dev_docs_per_s']:.1f} docs/s | RSS={row['peak_rss_mb']}MB",
            flush=True,
        )
        del det
        gc.collect()

    # 2. Compact encoder architecture pilot (matched 45 steps on CPU, DEV ONLY)
    pilot_train = ctx_train + pb_train_slice
    pilot_dev = ctx_dev[:180] + pb_dev_slice[:120]
    out_root = Path("outputs/private/rb-detect-002/arch_pilot")
    out_root.mkdir(parents=True, exist_ok=True)

    for model_id, lic in (
        ("distilbert/distilbert-base-cased", "Apache-2.0"),
        ("microsoft/deberta-v3-xsmall", "MIT"),
    ):
        slug = model_id.split("/")[-1]
        print(f"\n--- Architecture Pilot: {model_id} ({lic}), 45 matched steps ---", flush=True)
        tcfg = TrainingConfig(
            model_id=model_id,
            seed=42,
            max_length=160,
            batch_size=16,
            eval_batch_size=32,
            learning_rate=5e-5,
            max_steps=45,
            eval_every_steps=45,
            early_stopping_patience=2,
        )
        det, rep = train_token_classifier(
            pilot_train,
            pilot_dev,
            out_root / slug,
            config=tcfg,
            detector_name=f"pilot_{slug}",
        )
        res_ctx = det.predict_documents(ctx_dev, threshold=0.05)
        m_ctx = evaluate_predictions(ctx_dev, res_ctx.predictions, threshold=0.50, bootstrap_reps=50)
        res_pb = det.predict_documents(pb_dev_slice, threshold=0.05)
        m_pb = evaluate_predictions(pb_dev_slice, res_pb.predictions, threshold=0.50, bootstrap_reps=50)

        prow = {
            "model_id": model_id,
            "license": lic,
            "num_parameters": rep["num_parameters"],
            "train_wall_seconds": rep["train_wall_seconds"],
            "train_cpu_seconds": rep["train_cpu_seconds"],
            "train_tokens_per_second": rep["train_tokens_per_second"],
            "ctx_dev_docs_per_s": round(len(ctx_dev) / max(res_ctx.wall_seconds, 1e-6), 2),
            "ctx_dev_person_exact": m_ctx["per_label_exact"]["PERSON"],
            "pb_dev_person_exact": m_pb["per_label_exact"]["PERSON"],
            "pb_dev_person_overlap": m_pb["per_label_overlap"]["PERSON"],
            "peak_rss_mb": round((rep["peak_rss_bytes"] or 0) / (1024 * 1024), 1),
        }
        results["encoder_pilot"].append(prow)
        print(
            f"  PILOT {slug:24s} | train={prow['train_wall_seconds']:.1f}s "
            f"| ctx_P_F1={_f(prow['ctx_dev_person_exact']['f1'])} "
            f"| pb_P_F1={_f(prow['pb_dev_person_exact']['f1'])} "
            f"| inf={prow['ctx_dev_docs_per_s']:.1f} docs/s | RSS={prow['peak_rss_mb']}MB",
            flush=True,
        )
        del det
        gc.collect()

    out_file = Path("outputs/private/rb-detect-002/dev_selection.json")
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"\nSaved dev selection results to {out_file}")


if __name__ == "__main__":
    main()
