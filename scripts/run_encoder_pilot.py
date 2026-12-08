#!/usr/bin/env python3
"""Standalone compact encoder architecture pilot on DEV ONLY (distilbert-cased vs deberta-v3-xsmall)."""

from __future__ import annotations

import gc
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from replicabench.detection.benchmark import generate_contextual_world, load_privacy_bench
from replicabench.detection.metrics import evaluate_predictions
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
    pb_train_slice = [d for d in pb["train"] if d.format_kind == "privacy_bench_message"][:1200]
    pb_dev_slice = [d for d in pb["dev"] if d.format_kind == "privacy_bench_message"][:200]

    pilot_train = ctx_train + pb_train_slice
    pilot_dev = ctx_dev[:180] + pb_dev_slice[:120]
    out_root = Path("outputs/private/rb-detect-002/arch_pilot")
    out_root.mkdir(parents=True, exist_ok=True)

    rows = []
    for model_id, lic in (
        ("distilbert/distilbert-base-cased", "Apache-2.0"),
        ("microsoft/deberta-v3-xsmall", "MIT"),
    ):
        slug = model_id.split("/")[-1]
        print(f"\n=== Encoder Pilot: {model_id} ({lic}), 40 matched steps ===", flush=True)
        tcfg = TrainingConfig(
            model_id=model_id,
            seed=42,
            max_length=160,
            batch_size=16,
            eval_batch_size=32,
            learning_rate=6e-5,
            max_steps=40,
            eval_every_steps=40,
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

        row = {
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
        rows.append(row)
        print(
            f"  {slug:24s} | train={row['train_wall_seconds']:.1f}s "
            f"| ctx_P_F1={row['ctx_dev_person_exact']['f1']:.4f} "
            f"(R={row['ctx_dev_person_exact']['recall']:.3f} P={row['ctx_dev_person_exact']['precision']:.3f}) "
            f"| pb_P_F1={row['pb_dev_person_exact']['f1']:.4f} "
            f"| inf={row['ctx_dev_docs_per_s']:.1f} docs/s | RSS={row['peak_rss_mb']}MB",
            flush=True,
        )
        del det
        gc.collect()

    out_path = Path("outputs/private/rb-detect-002/encoder_pilot.json")
    out_path.write_text(json.dumps(rows, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Saved encoder pilot to {out_path}", flush=True)


if __name__ == "__main__":
    main()
