# Attribution, Licensing Status, and Notices

## Project Licensing Status

**No project-wide open-source license has been selected for ReplicaBench Worlds.**
Unless and until Karim Ghandour publishes an explicit project-wide license, all
rights in the original source code, benchmark environments, training loops,
tests, documentation, figures, and public aggregate derivatives authored for
this repository are reserved by the author.

This repository (`KarimGhandour/ReplicaBench`) is a fresh, history-free,
explicitly allowlisted public release authorized by the project owner from the
audited private research archive at commit `2965a487d097eb91e8c7611810cfe0d0e9a3cfd6`.
No third-party source code, external dataset records, row-level external model
predictions, or third-party model weights are redistributed in this repository.

## Independence Disclosure

ReplicaBench Worlds is an independent research project by Karim Ghandour,
developed with AI-assisted engineering using OpenAI Codex and Gemini /
Antigravity. It has **no affiliation with Secludy AI**.

## External Dataset Attribution

Aggregate contextual-detection metrics in [`results/public/rb-detect-002/`](results/public/rb-detect-002/summary.json)
and [`results/public/research_preview.html`](results/public/research_preview.html)
derive in part from an evaluated subset of:

- **TonicAI Privacy-Bench v2.5** by Tonic AI  
  Pinned revision: [`a558605ebae33fa8251661cbdec01f27984f3bfc`](https://huggingface.co/datasets/TonicAI/Privacy-Bench/tree/a558605ebae33fa8251661cbdec01f27984f3bfc)  
  License: [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/)  
  Scope note: Only aggregate benchmark metrics are published here. No source
  documents, text excerpts, annotation rows, or row-level predictions from
  Privacy-Bench are redistributed in this repository. The separate
  `TonicAI/privacy_bench_metrics` repository stated that its license was to be
  confirmed and was explicitly excluded; all evaluation metrics in this project
  are independently implemented.

## Upstream Models and Runtime Dependencies

This repository does not vendor upstream library code or redistribute model
weights. Users who install optional ML dependencies or download pretrained
models to run training or detector scripts are subject to each upstream
project's own terms:

| Component | Upstream Source / Revision | Declared License |
|---|---|---|
| `microsoft/deberta-v3-xsmall` | [`4b4198183308`](https://huggingface.co/microsoft/deberta-v3-xsmall/tree/4b419818330868dff6a60ad3e6b1c730f8b8c0c6) | MIT |
| `urchade/gliner_multi_pii-v1` | [`1fcf13e85f4e`](https://huggingface.co/urchade/gliner_multi_pii-v1/tree/1fcf13e85f4eef5394e1fcd406cf2ca9ea82351d) | Apache-2.0 |
| `knowledgator/gliner-pii-edge-v1.0` | [`9b7f39b0a2da`](https://huggingface.co/knowledgator/gliner-pii-edge-v1.0/tree/9b7f39b0a2da971a5beea78d35f1539d4009c891) | Apache-2.0 |
| `dslim/bert-base-NER` | [`d1a3e8f13f8c`](https://huggingface.co/dslim/bert-base-NER) | MIT |
| `distilbert/distilbert-base-cased` | [`6ea81172465e`](https://huggingface.co/distilbert/distilbert-base-cased) | Apache-2.0 |
| Microsoft Presidio / spaCy / `en_core_web_sm` | `presidio-analyzer`, `spacy` | MIT |
| PyTorch / scikit-learn | `requirements-v2.txt` | BSD-3-Clause |
| Splink / DuckDB | `requirements-v2.txt` | MIT |
| NumPy / SciPy / Pandas / NetworkX | `requirements-v2.txt` | BSD / multi-license (see upstream packages) |
| Hugging Face Transformers / GLiNER | Optional detector runtime | Apache-2.0 |

See [`docs/RELEASE_SOURCES.md`](docs/RELEASE_SOURCES.md),
[`docs/SOURCES.md`](docs/SOURCES.md), and
[`docs/RB_DETECT_002_SOURCES.md`](docs/RB_DETECT_002_SOURCES.md) for the full
dependency and licensing registries.
