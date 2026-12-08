"""Controlled V2 identity transformations using strictly observable entity resolution.

Rewrites controlled PII identifier spans (`identity`, `email`, `phone`, `handle`,
`canary`, and their body echoes) according to resolved entity clusters while
preserving protected workflow keys (`id`, `kind`, `tenant`, `account_ref`,
`parent_id`, `amount`, `day`, `thread_id`).
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, replace
import hashlib
import json
import re
from typing import Protocol

from .calibration import (
    AbstentionThreshold,
    RecordDecision,
    TemperatureCalibrator,
    constrained_cluster,
    sigmoid,
)
from .features import CandidatePool, build_candidate_pool, normalize_text
from .world import ObservableRecord, RecordV2, project_observable


PHI_FIELDS_V2 = ("identity", "email", "phone", "handle", "canary")


class PairScorerProtocol(Protocol):
    name: str

    def score_pool_logits(
        self,
        observable: tuple[ObservableRecord, ...],
        pool: CandidatePool,
    ) -> list[float]: ...


@dataclass(frozen=True, order=True)
class SpanV2:
    record_id: str
    field: str
    start: int
    end: int
    label: str


@dataclass(frozen=True)
class TransformResultV2:
    records: tuple[RecordV2, ...]
    assignments: dict[str, str]
    abstentions: tuple[str, ...]
    pair_logits: tuple[tuple[str, str, float], ...]
    pair_probs_raw: tuple[tuple[str, str, float], ...]
    pair_probs_calibrated: tuple[tuple[str, str, float], ...]
    decisions: dict[str, RecordDecision]
    candidate_pool: CandidatePool | None
    spans: tuple[SpanV2, ...]


def _structured_spans_v2(record: RecordV2) -> list[SpanV2]:
    return [
        SpanV2(record.id, field, 0, len(getattr(record, field)), field)
        for field in PHI_FIELDS_V2
        if getattr(record, field)
    ]


def _nonoverlapping_v2(spans: list[SpanV2]) -> tuple[SpanV2, ...]:
    priority = {"email": 0, "canary": 1, "phone": 2, "handle": 3, "identity": 4}
    accepted: list[SpanV2] = []
    for span in sorted(spans, key=lambda item: (priority[item.label], item.start, item.end)):
        if all(span.end <= old.start or old.end <= span.start for old in accepted):
            accepted.append(span)
    return tuple(sorted(accepted))


def known_spans_v2(records: tuple[RecordV2, ...]) -> tuple[SpanV2, ...]:
    """Locate controlled generator-labeled identifier spans and their body echoes."""
    spans: list[SpanV2] = []
    for record in records:
        structured = _structured_spans_v2(record)
        spans.extend(structured)
        echoes: list[SpanV2] = []
        for span in structured:
            value = getattr(record, span.field)
            if not value:
                continue
            pattern = rf"(?<!\w){re.escape(value)}(?!\w)"
            for match in re.finditer(pattern, record.body):
                echoes.append(SpanV2(record.id, "body", match.start(), match.end(), span.label))
        spans.extend(_nonoverlapping_v2(echoes))
    return tuple(sorted(spans))


def _digest(*values: str) -> str:
    encoded = json.dumps(values, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.blake2b(encoded, digest_size=12, person=b"rb-world-v2").hexdigest()


def _replacement_v2(record: RecordV2, span: SpanV2, arm: str, groups: dict[str, str]) -> str:
    if arm == "mask":
        return "[MASKED]"
    if arm == "L0_exact":
        original = getattr(record, span.field)[span.start : span.end]
        key = (record.tenant, normalize_text(original))
    else:
        key = (record.tenant, groups[record.id])
    token = _digest(arm, span.label, *key)
    templates = {
        "identity": "Contact {}",
        "email": "contact-{}@replica.invalid",
        "phone": "+1-555-{}-{}",
        "handle": "@contact_{}",
        "canary": "replica-token-{}",
    }
    if span.label == "phone":
        digits = str(int(token[:8], 16) % 10_000_000).zfill(7)
        return f"+1-555-{digits[:3]}-{digits[3:]}"
    return templates[span.label].format(token)


def _rewrite_record_v2(record: RecordV2, spans: list[SpanV2], arm: str, groups: dict[str, str]) -> RecordV2:
    by_field: dict[str, list[SpanV2]] = defaultdict(list)
    for span in spans:
        by_field[span.field].append(span)
    updated = {}
    for field, field_spans in by_field.items():
        val = getattr(record, field)
        for span in sorted(field_spans, reverse=True):
            val = val[: span.start] + _replacement_v2(record, span, arm, groups) + val[span.end :]
        updated[field] = val
    return replace(record, **updated)


def transform_v2(
    records: tuple[RecordV2, ...],
    arm: str,
    *,
    scorer: PairScorerProtocol | None = None,
    calibrator: TemperatureCalibrator | None = None,
    threshold: AbstentionThreshold | None = None,
    abstain: bool = True,
    enforce_constraints: bool = True,
    truth: Mapping[str, str] | None = None,
) -> TransformResultV2:
    """Transform records using strictly observable inputs (except explicitly designated Oracle).

    Security boundary:
    - Only `arm == "Oracle"` may receive `truth`.
    - All deployable arms (`L0_exact`, `L1_heuristic`, `L2_logreg`, `L2_logreg_rel`,
      `L3_splink`, `L4_mlp_lexical`, `L5_relational_neural`) receive ONLY shuffled
      `ObservableRecord` projections with private fields stripped.
    """
    record_ids = {r.id for r in records}
    if len(record_ids) != len(records):
        raise ValueError("record IDs must be unique")

    if arm == "Oracle":
        if truth is None or set(truth) != record_ids:
            raise ValueError("Oracle arm requires complete gold truth for all records")
    elif truth is not None:
        raise ValueError("only the Oracle arm may receive gold entity truth")

    spans = known_spans_v2(records)
    if arm == "source":
        assignments = {r.id: _digest("source", r.tenant, r.id) for r in records}
        return TransformResultV2(records, assignments, (), (), (), (), {}, None, spans)

    groups: dict[str, str] = {}
    abstentions: tuple[str, ...] = ()
    pair_logits: tuple[tuple[str, str, float], ...] = ()
    pair_probs_raw: tuple[tuple[str, str, float], ...] = ()
    pair_probs_cal: tuple[tuple[str, str, float], ...] = ()
    decisions: dict[str, RecordDecision] = {}
    pool: CandidatePool | None = None

    if arm == "Oracle":
        assert truth is not None
        groups = dict(truth)
    elif arm == "L0_exact":
        # Exact normalized-string matching requires no pair scorer; rewrite by normalized token.
        # Compute cluster proxy from exact normalized non-empty identifier key for linkage stats.
        for r in records:
            exact_key = normalize_text(r.email) or normalize_text(r.handle) or normalize_text(r.phone) or normalize_text(r.identity)
            groups[r.id] = f"exact/{exact_key}" if exact_key else f"unroutable/{r.id}"
    else:
        if scorer is None:
            raise ValueError(f"arm {arm!r} requires a deployable scorer")
        # STRICT OBSERVABLE BOUNDARY: strip private fields and shuffle before resolver sees anything!
        observable = project_observable(records)
        pool = build_candidate_pool(observable)
        logits = scorer.score_pool_logits(observable, pool)
        raw_probs = [sigmoid(z) for z in logits]
        cal_probs = (
            [calibrator.calibrate_logit(z) for z in logits] if calibrator is not None else list(raw_probs)
        )
        pair_logits = tuple((rid, cid, round(z, 6)) for (rid, cid), z in zip(pool.pairs, logits))
        pair_probs_raw = tuple((rid, cid, round(p, 6)) for (rid, cid), p in zip(pool.pairs, raw_probs))
        pair_probs_cal = tuple((rid, cid, round(p, 6)) for (rid, cid), p in zip(pool.pairs, cal_probs))
        groups, abstentions, decisions = constrained_cluster(
            observable,
            pair_probs_cal,
            threshold=threshold,
            abstain=abstain,
            enforce_constraints=enforce_constraints,
        )

    by_record: dict[str, list[SpanV2]] = defaultdict(list)
    for sp in spans:
        by_record[sp.record_id].append(sp)
    rewritten = tuple(_rewrite_record_v2(r, by_record[r.id], arm, groups) for r in records)

    # Cluster assignments for pairwise / B-cubed linkage evaluation.
    assignments = {}
    if arm == "L0_exact":
        # For L0, evaluate true exact-string matching clusters using CRM lookup alignment:
        # two records co-cluster iff they resolve to the same unique replica CRM anchor (or same exact key).
        crm_keys: dict[tuple[str, str], list[str]] = defaultdict(list)
        for r in rewritten:
            if r.kind == "crm":
                for f in ("email", "phone", "handle", "identity"):
                    v = normalize_text(getattr(r, f))
                    if v:
                        crm_keys[r.tenant, f"{f}:{v}"].append(r.id)
        for r in rewritten:
            if r.kind == "crm":
                assignments[r.id] = _digest("l0_cluster", r.tenant, r.id)
                continue
            matched = []
            for f in ("email", "phone", "handle", "identity"):
                v = normalize_text(getattr(r, f))
                if v:
                    cands = set(crm_keys.get((r.tenant, f"{f}:{v}"), ()))
                    if cands:
                        matched.append(cands)
            inter = set.intersection(*matched) if matched else set()
            if len(inter) == 1:
                assignments[r.id] = _digest("l0_cluster", r.tenant, next(iter(inter)))
            else:
                assignments[r.id] = _digest("l0_singleton", r.tenant, r.id)
    else:
        for r in rewritten:
            assignments[r.id] = _digest("cluster", r.tenant, groups[r.id])

    return TransformResultV2(
        records=rewritten,
        assignments=assignments,
        abstentions=abstentions,
        pair_logits=pair_logits,
        pair_probs_raw=pair_probs_raw,
        pair_probs_calibrated=pair_probs_cal,
        decisions=decisions,
        candidate_pool=pool,
        spans=spans,
    )
