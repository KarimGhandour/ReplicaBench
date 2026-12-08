#!/usr/bin/env python3
"""Generate the reproducible Colab GPU/CPU notebook notebooks/rb_detect_002_colab.ipynb.

No tokens, credentials, or secrets are embedded or printed anywhere in the notebook.
"""

from __future__ import annotations

import json
from pathlib import Path


def md_cell(source: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in source.strip("\n").splitlines()],
    }


def code_cell(source: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in source.strip("\n").splitlines()],
    }


def build_notebook() -> dict:
    cells = [
        md_cell(
            """# RB-DETECT-002 — Contextual Privacy Intelligence (Reproducible Colab / CPU Notebook)

**Repository:** `https://github.com/KarimGhandour/ReplicaBench`  
**Branch:** `main`

This notebook reproduces the full RB-DETECT-002 research pipeline on either **Google Colab GPU** (using existing authorized included compute only — capped at 2 accelerator-hours, zero paid APIs) or **local CPU**:

1. Environment & accelerator profiling (PyTorch version, CUDA/VRAM/bf16/fp16 support, CPU cores, RAM)
2. Pinned external dataset download (`TonicAI/Privacy-Bench` v2.5, CC BY 4.0, SHA `a558605ebae33fa8251661cbdec01f27984f3bfc`)
3. Public aggregate derivative verification and unit tests
4. Model tournament (`D0` legacy regex, `D1` schema/regex rules, `D2` Presidio+spaCy, `D3` pretrained neural NER/PII, `D4` custom PyTorch fine-tuned compact encoder, `D5` PAIEC/MDKD-inspired disagreement-curriculum fine-tuned encoder)
5. Temperature-scaling calibration, threshold freezing on `dev`, matched-precision/recall risk–coverage curves, downstream `entity_aware` workflow integrity audit, and SHA-256 sealed local output

**Security & Privacy Hygiene:** Never paste GitHub tokens, API keys, or secrets into notebook cells or outputs. All datasets used are 100% fictional or CC BY 4.0 synthetic data.
"""
        ),
        code_cell(
            """# 1. Clone public repository (read-only HTTPS, no secrets)
import os, subprocess, sys
from pathlib import Path

REPO_URL = "https://github.com/KarimGhandour/ReplicaBench.git"
BRANCH = "main"
WORKDIR = Path("ReplicaBench")

if not WORKDIR.exists():
    subprocess.check_call(["git", "clone", "--branch", BRANCH, REPO_URL, str(WORKDIR)])
os.chdir(WORKDIR)
print("PWD:", Path.cwd())
print("HEAD:", subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip())
"""
        ),
        code_cell(
            """# 2. Install pinned Python dependencies (uses existing Colab PyTorch if already installed with CUDA)
import importlib.util, subprocess, sys

pkgs = [
    "transformers>=4.45,<5",
    "tokenizers",
    "sentencepiece",
    "protobuf",
    "safetensors",
    "numpy",
    "scipy",
    "scikit-learn",
    "presidio-analyzer==2.2.366",
    "spacy==3.8.18",
    "gliner==0.2.30",
]
if importlib.util.find_spec("torch") is None:
    pkgs.insert(0, "torch")

subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *pkgs])
subprocess.check_call([sys.executable, "-m", "spacy", "download", "en_core_web_sm", "-q"])
"""
        ),
        code_cell(
            """# 3. Profile Hardware, Accelerator, VRAM, Precision Support, and Actual Throughput
import os, platform, time, torch

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
profile = {
    "python": platform.python_version(),
    "platform": platform.platform(),
    "cpu_count": os.cpu_count(),
    "torch_version": torch.__version__,
    "device": str(device),
    "cuda_available": torch.cuda.is_available(),
    "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    "gpu_vram_gb": round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2) if torch.cuda.is_available() else 0.0,
    "bf16_supported": bool(torch.cuda.is_bf16_supported()) if torch.cuda.is_available() else False,
    "fp16_amp_supported": bool(torch.cuda.is_available()),
}
for k, v in profile.items():
    print(f"{k:20s}: {v}")

# Microbenchmark matmul throughput on active device
x = torch.randn(1024, 1024, device=device)
if device.type == "cuda":
    torch.cuda.synchronize()
t0 = time.perf_counter()
for _ in range(20):
    _ = x @ x
if device.type == "cuda":
    torch.cuda.synchronize()
dt = (time.perf_counter() - t0) / 20 * 1000
print(f"1024x1024 matmul latency: {dt:.2f} ms on {device}")
"""
        ),
        code_cell(
            """# 4. Verify Public Aggregate Derivatives and Unit Tests
import os, subprocess, sys

env = {**os.environ, "PYTHONPATH": "src"}
subprocess.check_call([sys.executable, "scripts/demo_walkthrough.py", "--verify-only"], env=env)
subprocess.check_call([sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"], env=env)
"""
        ),
        code_cell(
            """# 5. Download Pinned TonicAI/Privacy-Bench v2.5 Human Annotations (CC BY 4.0)
import subprocess, sys

subprocess.check_call([sys.executable, "scripts/download_privacy_bench.py"])
"""
        ),
        code_cell(
            """# 6. Execute Full RB-DETECT-002 Tournament (D0-D5), Curriculum Ablation, Calibration & Sealed Output
# Automatically uses CUDA + AMP if a GPU is attached, or deterministic FP32 on CPU.
# Output is written to a fresh timestamped directory under outputs/private/.
import datetime, os, subprocess, sys

stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
out_dir = f"outputs/private/rb-detect-002-colab-{stamp}"
env = {**os.environ, "PYTHONPATH": "src"}
subprocess.check_call(
    [
        sys.executable,
        "scripts/run_rb_detect_002.py",
        "--config", "configs/rb-detect-002.json",
        "--output", out_dir,
    ],
    env=env,
)
print("Sealed run completed at:", out_dir)
"""
        ),
        code_cell(
            """# 7. Inspect Sealed Summary Metrics, Calibration, Curriculum Ablation & Resource Ledger
import json
from pathlib import Path

summary = json.loads(Path(out_dir, "summary.json").read_text(encoding="utf-8"))
print("=== Promotion Criteria & Model Tournament (Contextual Locked Test) ===")
for name, row in summary["suites"]["contextual_test"]["detectors"].items():
    p = row["calibrated_test"]["per_label_exact"]["PERSON"]
    surv = row["calibrated_test"]["distinct_value_survival"]["PERSON"]
    coll = row["calibrated_test"]["collateral_damage"]
    print(
        f"{name:28s} | P={p['precision']:.4f} R={p['recall']:.4f} F1={p['f1']:.4f} F5={p['f5']:.4f} "
        f"| Surv={surv['survived']}/{surv['total']} | DistFP={coll['distractor_fp_rate']:.4f}"
    )

print("\\n=== Resource & GPU Expenditure Ledger ===")
print(json.dumps(summary["resource_ledger"], indent=2))
"""
        ),
    ]
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.12",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main() -> None:
    dest = Path("notebooks/rb_detect_002_colab.ipynb")
    dest.parent.mkdir(parents=True, exist_ok=True)
    nb = build_notebook()
    dest.write_text(json.dumps(nb, indent=2) + "\n", encoding="utf-8")
    print(f"Generated reproducible Colab notebook: {dest} ({len(nb['cells'])} cells)")


if __name__ == "__main__":
    main()
