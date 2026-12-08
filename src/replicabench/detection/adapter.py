"""Downstream integration adapter bridging contextual detectors to the fixed RB resolver."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from time import monotonic_ns, process_time_ns

from ..evaluation import (
    TRACES,
    _identifier_survival,
    _linkage,
    _outcome_payload,
    _relations,
    _span_counts,
    _evaluate_tasks,
    prepare_source,
)
from ..environment import CONTRACT_VERSION
from ..transform import (
    Span,
    TransformResult,
    _digest,
    _nonoverlapping,
    _resolve,
    _rewrite,
    _structured_spans,
    normalized_email,
)
from ..world import Record, World
from .schema import AnnotatedDocument, DetectedSpan, ENTITY_TO_REPLICABENCH, SpanDetector


@dataclass(frozen=True)
class ReleaseGatePolicy:
    """Release eligibility policy separating resolver abstentions, uncertainty, and leakage."""

    confidence_threshold: float = 0.50
    abstain_low_margin_band: float = 0.15
    block_on_resolver_abstention: bool = True
    block_on_uncertain_spans: bool = False


def detected_to_transform_spans(
    records: tuple[Record, ...],
    body_predictions: dict[str, tuple[DetectedSpan, ...]],
    *,
    confidence_threshold: float = 0.50,
    include_structured_fields: bool = True,
) -> tuple[tuple[Span, ...], tuple[str, ...]]:
    """Convert contextual detector outputs on record bodies into ReplicaBench Spans.

    Protected fields (id, kind, tenant, parent_id, amount) are never mutated.
    Structured PHI columns (identity, email, canary) remain schema-tagged when
    ``include_structured_fields`` is True, matching RB-WORLD-001's end-to-end interface.
    """
    all_spans: list[Span] = []
    uncertain_record_ids: list[str] = []

    for record in records:
        if include_structured_fields:
            all_spans.extend(_structured_spans(record))
        preds = body_predictions.get(record.id, ())
        body_candidates: list[Span] = []
        has_borderline = False
        for pred in preds:
            if pred.score < confidence_threshold:
                if pred.score >= max(0.0, confidence_threshold - 0.15):
                    has_borderline = True
                continue
            rb_label = ENTITY_TO_REPLICABENCH.get(pred.label)
            if rb_label is None:
                continue
            start = max(0, min(pred.start, len(record.body)))
            end = max(0, min(pred.end, len(record.body)))
            if start < end:
                body_candidates.append(Span(record.id, "body", start, end, rb_label))
        if has_borderline:
            uncertain_record_ids.append(record.id)
        all_spans.extend(_nonoverlapping(body_candidates))
    return tuple(sorted(all_spans)), tuple(sorted(uncertain_record_ids))


def transform_with_detector(
    records: tuple[Record, ...],
    body_predictions: dict[str, tuple[DetectedSpan, ...]],
    *,
    arm: str = "entity_aware",
    confidence_threshold: float = 0.50,
    fuzzy: bool = True,
    constraints: bool = True,
    abstain: bool = True,
) -> tuple[TransformResult, tuple[str, ...]]:
    """Run the FIXED RB-WORLD-001 resolver and rewriter using external detector spans."""
    spans, uncertain_records = detected_to_transform_spans(
        records, body_predictions, confidence_threshold=confidence_threshold
    )
    groups: dict[str, str] = {}
    unresolved: tuple[str, ...] = ()
    pair_scores: tuple[tuple[str, str, float], ...] = ()
    if arm == "entity_aware":
        groups, unresolved, pair_scores = _resolve(
            records, fuzzy=fuzzy, constraints=constraints, abstain=abstain
        )

    if arm != "source":
        by_record: dict[str, list[Span]] = defaultdict(list)
        for sp in spans:
            by_record[sp.record_id].append(sp)
        transformed = tuple(_rewrite(rec, by_record[rec.id], arm, groups) for rec in records)
    else:
        transformed = records

    assignments: dict[str, str] = {}
    for rec in transformed:
        route = normalized_email(rec.email, collapse_tags=True)
        if arm == "entity_aware":
            assignments[rec.id] = _digest("cluster", rec.tenant, groups[rec.id])
        elif route:
            assignments[rec.id] = _digest("route", rec.tenant, route)
        else:
            assignments[rec.id] = _digest("unroutable", rec.tenant, rec.id)

    return (
        TransformResult(transformed, assignments, unresolved, pair_scores, spans),
        uncertain_records,
    )


def evaluate_world_with_detector(
    world: World,
    detector: SpanDetector | None = None,
    *,
    precomputed_body_preds: dict[str, tuple[DetectedSpan, ...]] | None = None,
    arm: str = "entity_aware",
    policy: ReleaseGatePolicy | None = None,
    source_outcomes: dict | None = None,
) -> dict[str, object]:
    """Evaluate downstream transformation, leakage, workflow integrity & release eligibility."""
    gate = policy or ReleaseGatePolicy()
    if source_outcomes is None:
        source_outcomes = prepare_source(world)

    wall_start = monotonic_ns()
    cpu_start = process_time_ns()

    if precomputed_body_preds is not None:
        body_preds = precomputed_body_preds
        detector_name = "precomputed"
    elif detector is not None:
        detector_name = detector.name
        docs = [
            AnnotatedDocument(
                doc_id=rec.id,
                text=rec.body,
                spans=(),
                split=world.split,
                domain="downstream_world",
                format_kind=rec.kind,
                world_id=world.world_id,
                record_id=rec.id,
            )
            for rec in world.records
        ]
        det_res = detector.predict_documents(docs, threshold=0.0)
        body_preds = det_res.predictions
    else:
        raise ValueError("either detector or precomputed_body_preds must be provided")

    transform_result, uncertain_records = transform_with_detector(
        world.records,
        body_preds,
        arm=arm,
        confidence_threshold=gate.confidence_threshold,
    )
    transform_wall = monotonic_ns() - wall_start
    transform_cpu = process_time_ns() - cpu_start

    replicas = _evaluate_tasks(transform_result.records, world.tasks, world.records)
    tasks_payload = [
        {
            "task_id": task.id,
            "family": task.family,
            "traces": {
                trace: {
                    "source": _outcome_payload(source_outcomes[task.id][trace]),
                    "replica": _outcome_payload(replicas[task.id][trace]),
                }
                for trace in TRACES
            },
        }
        for task in world.tasks
    ]

    canaries = _identifier_survival(world.records, transform_result.records)
    release_reasons: list[str] = []
    if gate.block_on_resolver_abstention and transform_result.abstentions:
        release_reasons.append("unresolved_identities")
    if any(entry["count"] for entry in canaries.values()):
        release_reasons.append("known_identifiers")
    if gate.block_on_uncertain_spans and uncertain_records:
        release_reasons.append("uncertain_detector_spans")

    # Compute concise workflow summary counters
    valid_total = len(world.tasks)
    valid_success = sum(int(t["traces"]["valid"]["replica"]["semantic_success"]) for t in tasks_payload)
    valid_feasible = sum(int(t["traces"]["valid"]["replica"]["feasible"]) for t in tasks_payload)
    reward_total = 0
    reward_disagree = 0
    for t in tasks_payload:
        for pair in t["traces"].values():
            reward_total += 1
            if pair["source"]["reward"] != pair["replica"]["reward"]:
                reward_disagree += 1

    return {
        "schema": 1,
        "contract_version": CONTRACT_VERSION,
        "world_id": world.world_id,
        "split": world.split,
        "profile": world.profile,
        "arm": arm,
        "detector_name": detector_name,
        "confidence_threshold": gate.confidence_threshold,
        "workflow": {
            "valid_success": valid_success,
            "valid_feasible": valid_feasible,
            "valid_total": valid_total,
            "reward_disagreement": reward_disagree,
            "reward_total": reward_total,
        },
        "linkage": _linkage(world.records, world.truth, transform_result.assignments),
        "relations": _relations(world.records, transform_result.records, world.tasks, source_outcomes, replicas),
        "detection_rb_known": _span_counts(world.records, transform_result.spans),
        "canaries": canaries,
        "coverage": {
            "resolved_records": len(world.records) - len(transform_result.abstentions),
            "total_records": len(world.records),
            "uncertain_detector_records": len(uncertain_records),
            "release_eligible": not bool(release_reasons),
            "release_reasons": release_reasons,
        },
        "resources": {
            "wall_ns": monotonic_ns() - wall_start,
            "cpu_ns": process_time_ns() - cpu_start,
            "transform_wall_ns": transform_wall,
            "transform_cpu_ns": transform_cpu,
            "records": len(world.records),
        },
    }
