# ReplicaBench Worlds · Public Research Release (v0.1)

**A replica can reward an agent for changing the wrong customer account.** In
RB-WORLD-001, an injected identity merge caused **28/300** valid reference
traces to mutate the wrong entity while still receiving operational reward.
The operational grader followed the corrupted identity binding; an independent
semantic state audit caught the writes. That gap matters whenever replica
rewards drive agent evaluation, training, or release decisions.
[V1 measured results](docs/RESULTS.md)

| Commission | What the audited evidence showed |
|---|---|
| **RB-WORLD-001** · Reward integrity | Globally consistent replacement preserved **300/300** valid workflows; per-file replacement preserved **0/300**. All 300 tasks had routable source addresses (including **139/300** direct CRM email matches). |
| **RB-WORLD-002** · Relational identity | On 240 resolvable locked-test tasks, relational logistic regression reached **95.83%**, and the L5 relational neural resolver reached **96.67%** on primary seed 101 (**95.69% ± 1.05 pp** mean ± sample SD across 3 seeds). |
| **RB-DETECT-002** · Contextual detection | On 600 held-out **synthetic** Privacy-Bench documents, fine-tuned DeBERTa-v3-xsmall (`D4`) reached **86.13%** exact PERSON F1 vs **72.55%** for GLiNER Multi-PII, at **11.3 vs. 1.2 docs/s** on CPU. |

**Start here** · [Founder brief](docs/FOUNDER_BRIEF.md) · [Three-minute demo](docs/DEMO_SCRIPT.md) · [Independent scientific audit](docs/RELEASE_AUDIT.md) · [Reproduction guide](docs/REPRODUCTION.md) · [Attribution & notices](NOTICE.md)

---

## How the benchmark separates the failure modes

![Architecture across the three research commissions](docs/assets/architecture.svg)

A generated source environment supplies independent expected actions and state.
A replica receives transformed records and runs its own operational grader.
The evaluation ledger compares the two. V2 deployable resolvers receive only
an audited observable projection — private routing and gold identifiers stay
in the evaluator. The detector study varies span detection while holding the
**V1** resolver fixed; a joint detector-plus-V2-resolver run has yet to be
measured.

Additional figures: [V1 workflow integrity](docs/assets/v1_workflow_integrity.svg) ·
[Reward vs. semantic gap](docs/assets/reward_vs_semantic_gap.svg) ·
[Calibration & operating regimes](docs/assets/calibration_and_regimes.svg)

## Relational context and risk-aware routing

![V2 locked-test entity-resolution results](docs/assets/tournament_comparison.svg)

V2 directly matched CRM emails on **16.7%** of task entries across the audited
worlds (vs. **46.3%** exact CRM matches in V1; V1's 100% routability included
source-provider plus-tag normalization). V2 evaluated 24 locked-test worlds
with 288 tasks, including 48 deliberately unresolvable cases. Metadata audits
found **0** gold-ID, task-ID, or canary leaks across 96 audited resolver
projections. [V2 independent audit](docs/RELEASE_WORLD002_AUDIT.md)

At the risk-guarded operating point, L5 primary seed 101 abstained safely on
**48/48** unresolvable tasks and recorded **0/288** wrong-entity workflow
writes (seed 202 recorded **2/288** wrong writes and **47/48** safe
abstentions; the primary seed also made **15/1,946** wrong accepted non-CRM
anchor assignments). The strict world-level gate blocked all **24/24** L5 test
worlds. Post-calibration candidate Brier error was **0.0290** for L5 vs.
**0.0395** for relational logistic regression. Under the `cov_85` calibration
target, L5 completed **96.25%** of resolvable tasks vs. **84.17%** for the
lexical MLP at near-equal realized non-CRM coverage (**83.75% vs. 83.30%**),
while relational logistic regression reached **82.50%** at **77.91%** realized
coverage. [V2 measured results](docs/RESULTS_V2.md)

## Contextual detection and finite survival scans

![Detector PERSON F1, CPU throughput and known-name survival](docs/assets/detector_results.svg)

Bridged into the fixed V1 `entity_aware` resolver via
[`src/replicabench/detection/adapter.py`](src/replicabench/detection/adapter.py),
`D4` reduced observed known fictional-name survival from **794/950 to 0/950**,
retaining **300/300** valid workflows and **0/900** reward disagreements. On
the external synthetic Privacy-Bench test panel, `D4` still left **20/188**
known name values surviving. **No detector cleared all prospective targets**,
and the V1 resolver gate still blocked **30/30** worlds due to unresolved
identities. [Detector audit](docs/RELEASE_DETECT002_AUDIT.md) ·
[Detector engineering report](docs/RB_DETECT_002_REPORT.md)

---

## Quickstart: Reproducible Demo & Tests (Python 3.10+ Stdlib)

No external packages, downloads, GPUs, or network access are required to verify
the public aggregate derivatives and run the executable workflow demo and core
unit tests:

```sh
# 1. Run the live minimal transformation & reward-integrity fixture
PYTHONPATH=src python3 -m replicabench.demo

# 2. Verify public aggregate derivative checksums and run the 3-commission walkthrough
PYTHONPATH=src python3 scripts/demo_walkthrough.py

# 3. Run the pure-stdlib benchmark and safety unit test suite
PYTHONPATH=src python3 -m unittest -v \
  tests/test_demo.py tests/test_world.py tests/test_transform.py \
  tests/test_environment.py tests/test_evaluation.py tests/test_runner.py \
  tests/test_report.py tests/test_v2_world_and_leakage.py \
  tests/test_v2_environment.py tests/test_detection.py
```

For full ML unit tests (V2 PyTorch/Splink models + detector training loop
tests) and full benchmark replay instructions, see
[docs/REPRODUCTION.md](docs/REPRODUCTION.md) and the standalone GPU/CPU
detector notebook
[`notebooks/rb_detect_002_colab.ipynb`](notebooks/rb_detect_002_colab.ipynb).

---

## Public Derivatives vs. Private Sealed Evidence

This repository (`KarimGhandour/ReplicaBench`) is a **fresh, history-free,
explicitly allowlisted public export** built from the audited private release
commit `2965a487d097eb91e8c7611810cfe0d0e9a3cfd6`:

- **Included here:** audited V1, V2, and contextual-detection source code;
  PyTorch training loops and tests; architecture and result SVGs; standalone
  aggregate preview ([`results/public/research_preview.html`](results/public/research_preview.html));
  and verified **public aggregate derivatives** under
  [`results/public/`](results/public/PUBLIC_DERIVATIVES_MANIFEST.json).
- **Intentionally kept private in the sealed research archive:** external
  Privacy-Bench text excerpts and row-level predictions
  (`failure_examples.jsonl`, `privacy_failure_atlas.md`), external dataset path
  manifests, multi-megabyte record-level event ledgers (`world_events.jsonl`,
  `paiec_ledger.jsonl`, `errors.jsonl`), fitted JSON weight checkpoints, and
  original private Git history.

[`results/public/PUBLIC_DERIVATIVES_MANIFEST.json`](results/public/PUBLIC_DERIVATIVES_MANIFEST.json)
authenticates every public aggregate file and cross-references the exact
SHA-256 digests of the three private sealed manifests.
[Publication safety record](docs/PUBLICATION_SAFETY.md)

## Scope, Attribution & Licensing

- **Independence:** ReplicaBench Worlds is an independent research project by
  Karim Ghandour, developed with AI-assisted engineering using OpenAI Codex and
  Gemini / Antigravity. It has **no affiliation with Secludy AI**.
- **Scientific boundaries:** All measurements cover fictional enterprise worlds
  and an external **synthetic** evaluation panel. Observed identifier counts
  are finite scans — this project makes **no claim** of formal differential
  privacy, regulatory compliance, production readiness, customer-environment
  validation, or trained-policy transfer.
- **Attribution:** External detector metrics derive in part from
  [Privacy-Bench v2.5 by Tonic AI](https://huggingface.co/datasets/TonicAI/Privacy-Bench/tree/a558605ebae33fa8251661cbdec01f27984f3bfc)
  ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)); no source
  documents or text excerpts are redistributed here.
- **Licensing status:** **No project-wide open-source license has been selected
  yet.** All rights in original project code and documentation remain reserved
  pending explicit license selection. See [`NOTICE.md`](NOTICE.md) and
  [`docs/RELEASE_SOURCES.md`](docs/RELEASE_SOURCES.md) for full upstream
  dependency and model notices.
