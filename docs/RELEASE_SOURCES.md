# Release source and licensing index

The three studies have distinct dependencies, data scopes and provenance.
The private release preserves their original evidence. No source corpus or
checkpoint downloads are required for the evidence review.

| Study | Data or required dependencies | Terms and release decision |
|---|---|---|
| RB-WORLD-001 | Project-generated fictional CRM, communications and workflow records. Python standard library. | Retain generated aggregates and source provenance. [Original source registry](SOURCES.md) |
| RB-WORLD-002 | Project-generated adversarial worlds, with PyTorch, scikit-learn, Splink, DuckDB and scientific Python for the benchmark. | Review the declared upstream licenses before redistributing third-party code or weights. The founder packet excludes both. [V2 requirements](../requirements-v2.txt) · [V2 audit](RELEASE_WORLD002_AUDIT.md) |
| RB-DETECT-002 | TonicAI Privacy-Bench v2.5 at `a558605ebae33fa8251661cbdec01f27984f3bfc`. The external benchmark is synthetic and this study used a human-annotated subset. | **CC BY 4.0**. Attribute TonicAI, the dataset and license when referring to the evaluated sample. The founder packet uses aggregate results only. Sealed private evidence includes selected external text and model predictions. [Pinned dataset](https://huggingface.co/datasets/TonicAI/Privacy-Bench/tree/a558605ebae33fa8251661cbdec01f27984f3bfc) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · [Attribution & notices](../NOTICE.md) |
| Detector models | Microsoft DeBERTa-v3-xsmall (MIT), GLiNER Multi-PII (Apache-2.0), Presidio / spaCy (MIT). | The registry lists revisions and declared licenses. The founder packet contains no weights or code from these projects. The Tonic metrics implementation had unresolved licensing and was excluded. [Detector source registry](RB_DETECT_002_SOURCES.md) |

The project is independently authored and uses public references to Secludy
AI for research context. Public documentation and upstream licensing do
not confer permission to redistribute a private Git history. The publication
audit documents the material and metadata exclusions for a separate export.
[Publication safety](PUBLICATION_SAFETY.md)
