> **Public Release Note:** This public repository ships verified **public aggregate
> derivatives** under [`results/public/`](../results/public/PUBLIC_DERIVATIVES_MANIFEST.json)
> rather than the private sealed `results/rb-*` run directories. To verify public
> aggregate checksums and run the live transformation fixture with pure stdlib:
> ```sh
> PYTHONPATH=src python3 -m replicabench.demo
> PYTHONPATH=src python3 scripts/demo_walkthrough.py
> ```
> To run fresh local benchmarks from scratch, point `--output` to an ignored directory
> under `outputs/private/` (for example, `PYTHONPATH=src python3 -m replicabench run --config configs/rb-world-001.json --output outputs/private/v1-run`).

# Evidence verification and reproduction

## Inspect the recorded evidence offline

From the private release checkout, run these commands with Python 3.10 or later. The standard-library walkthrough checks each manifest and every listed file, then displays committed metrics and a synthetic V2 ledger case. Expect three verified runs with **6** RB-WORLD-001, **20** RB-WORLD-002, and **8** RB-DETECT-002 manifest-listed files. No installation, downloads, or experiment replay are needed. The archived detector failure artifacts contain external text excerpts and predictions and belong inside the private review boundary. [Three-minute demo](DEMO_SCRIPT.md) · [Publication audit](PUBLICATION_SAFETY.md)

```sh
python3 scripts/demo_walkthrough.py --verify-only
python3 scripts/demo_walkthrough.py
```

Open the saved reports in a local browser. [Public preview](../results/public/research_preview.html) · [V2 public aggregate summary](../results/public/rb-world-002/summary.json)

## Native verification, software tests, and generated figures

V1 and the detector verifier run with the standard library.

```sh
PYTHONPATH=src python3 -m replicabench verify --run results/rb-world-001
python3 scripts/verify_rb_detect_002.py --run results/rb-detect-002
```

Use a Python 3.12 virtual environment for the native V2 verifier, the complete software suite, and lint. The detector loss tests use Transformers with local tensors and require no model downloads. The figure generator rechecks its source artifacts and reads aggregate evidence.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements-v2.txt -r requirements-release-test.txt
export PYTHONPATH=src
.venv/bin/python -m replicabench.v2 verify --run results/rb-world-002
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python -m ruff check src tests scripts
.venv/bin/python scripts/generate_showcase_assets.py
```

Regenerate the V1 and V2 dashboards from the saved evidence into new output directories.

```sh
PYTHONPATH=src python3 -m replicabench report \
  --run results/rb-world-001 --output outputs/private/rb-world-001-review
PYTHONPATH=src .venv/bin/python -m replicabench.v2 report \
  --run results/rb-world-002 --output outputs/private/rb-world-002-review
```

## Replay the world benchmarks from their historical sources

The release audit checked stored evidence and exercised targeted code paths. The commands below are for reviewers who want to recompute the historical benchmarks. Run them from the root of the release checkout. Each historical source uses a separate detached worktree and new ignored output directory. The comparison verifies deterministic scientific data and event hashes. Runtime and timestamp fields vary with execution. [Scientific audit](RELEASE_AUDIT.md)

- **RB-WORLD-001** measured source is `471aac6`, and the sealed evidence was delivered at `d6eb7c9`. The recorded run used 9.97 s wall time, 9.95 CPU s, and 50.8 MiB peak process RSS. [Public derivatives manifest](../results/public/PUBLIC_DERIVATIVES_MANIFEST.json)
- **RB-WORLD-002** measured code and configuration are at `8a437e4`, and the sealed evidence was delivered at `0879b71`. The replay uses the Python 3.12 CPU environment installed above. The recorded run used 228.55 s wall time, 291.11 CPU s, and 659 MiB peak process RSS. [Public derivatives manifest](../results/public/PUBLIC_DERIVATIVES_MANIFEST.json) · [Source provenance audit](RELEASE_WORLD002_AUDIT.md)

```sh
review_checkout=$PWD
git worktree add --detach ../replicabench-v1-replay 471aac6
(
  cd ../replicabench-v1-replay
  export PYTHONPATH=src
  python3 -m replicabench run --config configs/rb-world-001.json --output outputs/private/rb-world-001-replay
  python3 -m replicabench verify \
    --run outputs/private/rb-world-001-replay --compare "$review_checkout/results/rb-world-001"
)

git worktree add --detach ../replicabench-v2-replay 8a437e4
(
  cd ../replicabench-v2-replay
  export PYTHONPATH=src
  "$review_checkout/.venv/bin/python" -m replicabench.v2 run \
    --config configs/rb-world-002.json --output outputs/private/rb-world-002-replay
  "$review_checkout/.venv/bin/python" -m replicabench.v2 verify \
    --run outputs/private/rb-world-002-replay --compare "$review_checkout/results/rb-world-002"
)
```

## Start a new detector experiment when authorized

The detector sources were delivered at `84b61f9`. The historical manifest records `d6eb7c9`, the V1 baseline, and does not identify the detector execution tree. Fine-tuned model weights and prediction caches are absent. The notebook's dependency recipe includes ranges and the historical runner did not pin every model download revision. This release provides a recipe for a fresh run. It makes no byte-exact detector reproduction claim. The release runner corrects two D0 promotion flags for future runs by preserving measured numeric zeros. The historical evidence and the overall promotion decision remain intact. [Detector audit](RELEASE_DETECT002_AUDIT.md) · [Detector report](RB_DETECT_002_REPORT.md) · [Public resource ledger](../results/public/rb-detect-002/resource_ledger.json)

Use a dedicated detector environment based on the notebook's installation cell. Set `DETECTOR_PYTHON` to its interpreter. The commands require model and dataset downloads and train the detector models. Use new private work and result directories. The downloader pins the external dataset revision and computes file hashes. Compare `repo_path` and `sha256` with the committed provenance before running the tournament. [Environment recipe](../notebooks/rb_detect_002_colab.ipynb) · [Attribution & notices](../NOTICE.md) · [Sources and terms](RB_DETECT_002_SOURCES.md)

```sh
python3 scripts/download_privacy_bench.py \
  --output-dir data/raw/privacy_bench \
  --manifest outputs/private/rb-detect-002-replay/dataset_manifest.json

run_detector() {
  PYTHONPATH=src "$DETECTOR_PYTHON" scripts/run_rb_detect_002.py \
    --config configs/rb-detect-002.json \
    --workdir outputs/private/rb-detect-002-replay/work \
    --output outputs/private/rb-detect-002-replay/sealed "$@"
}
run_detector --stage baselines
run_detector --stage d3_multi
run_detector --stage train_d4
run_detector --stage mine_d5
run_detector --stage train_d5
run_detector --stage train_d4_compute_matched
run_detector --stage eval_model --detector-name D4_finetuned_encoder
run_detector --stage eval_model --detector-name D5_disagreement_curriculum
run_detector --stage eval_model --detector-name D4_compute_matched
run_detector --stage evaluate_and_seal
python3 scripts/verify_rb_detect_002.py --run outputs/private/rb-detect-002-replay/sealed
```

A single `run_detector --stage all` is the alternative for a fresh work directory. The release audit did not rerun the detector training or inference tournament.
