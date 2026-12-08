# RB-DETECT-002 Downstream Integration Adapter Interface

Module: [`src/replicabench/detection/adapter.py`](../src/replicabench/detection/adapter.py)

## Purpose

The adapter bridges any contextual sensitive-entity detector (`D0`–`D5`) implementing [`SpanDetector`](../src/replicabench/detection/schema.py) into the **fixed** RB-WORLD-001 `entity_aware` resolver (`replicabench.transform._resolve`) and rewriter (`replicabench.transform._rewrite`), as well as the independent executable workflow contract grader (`replicabench.environment.evaluate_task`).

This separation ensures:
1. **Fixed resolver control:** Detection improvements are attributed strictly to the detector rather than changes to entity resolution or workflow routing.
2. **Protected-field invariance:** Structural foreign keys and task-contract fields (`id`, `kind`, `tenant`, `parent_id`, `amount`) are never mutated.
3. **Explicit release gating & abstention attribution:** Resolver abstentions (`unresolved_identities`), residual known identifiers (`known_identifiers`), and optional borderline detector spans (`uncertain_detector_spans`) are tracked as separate, auditable release reasons.

## Interface Contract

### 1. Detector Protocol (`SpanDetector`)
```python
class SpanDetector(Protocol):
    name: str
    def predict_text(self, text: str, *, threshold: float = 0.5) -> tuple[DetectedSpan, ...]: ...
    def predict_documents(
        self,
        documents: tuple[AnnotatedDocument, ...] | list[AnnotatedDocument],
        *,
        threshold: float = 0.5,
    ) -> DetectorResult: ...
```

Every emitted `DetectedSpan(start, end, label, score, text, source)` uses 0-indexed half-open UTF-8 Python character offsets `[start, end)` and a calibrated confidence probability `score ∈ [0, 1]`.

### 2. Label Mapping to ReplicaBench Transformation Schema
| Contextual Detector Label | ReplicaBench `Span.label` | Downstream Replacement Template |
|---|---|---|
| `PERSON` | `identity` | `Contact <blake2b-digest>` (cluster-consistent under `entity_aware`) |
| `USERNAME` | `identity` | `Contact <blake2b-digest>` (cluster-consistent under `entity_aware`) |
| `EMAIL` | `email` | `contact-<blake2b-digest>@replica.invalid` (cluster-consistent join key) |
| `CANARY` | `canary` | `replica-token-<blake2b-digest>` |

Overlap priority preserves typed routing keys first: `email > canary > identity`, matching `replicabench.transform._nonoverlapping`.

### 3. Entry Points

- **`detected_to_transform_spans(records, body_predictions, *, confidence_threshold=0.50, include_structured_fields=True)`**
  - Combines schema-known structured columns (`identity`, `email`, `canary`) with thresholded detector spans on unstructured `record.body`.
  - Records any record carrying borderline spans in `[confidence_threshold - 0.15, confidence_threshold)` as `uncertain_records` for optional selective-abstention gating.
- **`transform_with_detector(records, body_predictions, *, arm="entity_aware", confidence_threshold=0.50, fuzzy=True, constraints=True, abstain=True)`**
  - Invokes the unmodified RB-WORLD-001 `_resolve` and `_rewrite`, returning `(TransformResult, uncertain_records)`.
- **`evaluate_world_with_detector(world, detector=None, *, precomputed_body_preds=None, arm="entity_aware", policy=ReleaseGatePolicy(), source_outcomes=None)`**
  - Runs the full paired source-vs-replica workflow panel (`valid`, `wrong_entity`, `forbidden` traces), linkage scoring, foreign-key/join checks, known-identifier survival scan, and release gate evaluation.

## Minimal Usage Example

```python
from replicabench.world import generate_world
from replicabench.detection.adapter import ReleaseGatePolicy, evaluate_world_with_detector
from replicabench.detection.ml.trainer import FineTunedTokenDetector

world = generate_world(seed=461, split="test", task_count=10, profile="standard")
detector = FineTunedTokenDetector.from_checkpoint("outputs/private/rb-detect-002/models/D4", temperature=1.0)
event = evaluate_world_with_detector(
    world,
    detector,
    policy=ReleaseGatePolicy(confidence_threshold=0.55, block_on_uncertain_spans=False),
)
print(event["workflow"], event["canaries"]["identity"], event["coverage"]["release_reasons"])
```
