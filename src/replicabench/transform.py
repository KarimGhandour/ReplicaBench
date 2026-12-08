"""Controlled identity transformations with an explicitly bounded heuristic linker."""

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, replace
from difflib import SequenceMatcher
import hashlib
import json
import re
import unicodedata

from .world import Record


ARMS = ("source", "mask", "per_file", "exact_global", "entity_aware", "oracle_consistent")
PHI_FIELDS = ("identity", "email", "canary")
LINK_THRESHOLD = 0.63
LINK_MARGIN = 0.08
EMAIL_PATTERN = re.compile(r"[\w.+-]+@[\w.-]+\.invalid\b", re.IGNORECASE)
CANARY_PATTERN = re.compile(r"\brbid-[a-f0-9]{12}\b", re.IGNORECASE)
NAME_PATTERN = re.compile(r"\bContact:[ \t]*([^;\n]+)(?=;|\n|$)")


@dataclass(frozen=True, order=True)
class Span:
    record_id: str
    field: str
    start: int
    end: int
    label: str


@dataclass(frozen=True)
class TransformResult:
    records: tuple[Record, ...]
    assignments: dict[str, str]
    abstentions: tuple[str, ...]
    pair_scores: tuple[tuple[str, str, float], ...]
    spans: tuple[Span, ...]
    injected_records: tuple[str, ...] = ()
    fault_eligible_records: int = 0


def normalized_text(value: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def normalized_email(value: str, *, collapse_tags: bool = False) -> str:
    """Normalize addresses in this fictional provider's reserved domain."""
    email = value.strip().casefold()
    if not EMAIL_PATTERN.fullmatch(email):
        return ""
    if collapse_tags:
        local, domain = email.split("@")
        if domain.endswith(".example.invalid"):
            local = local.split("+", 1)[0]
        return f"{local}@{domain}" if local else ""
    return email


def _structured_spans(record: Record) -> list[Span]:
    return [
        Span(record.id, field, 0, len(getattr(record, field)), field)
        for field in PHI_FIELDS
        if getattr(record, field)
    ]


def _nonoverlapping(spans: list[Span]) -> tuple[Span, ...]:
    """Prefer typed addresses and tokens when a broad name rule overlaps."""
    priority = {"email": 0, "canary": 1, "identity": 2}
    accepted = []
    for span in sorted(spans, key=lambda item: (priority[item.label], item.start, item.end)):
        if all(span.end <= old.start or old.end <= span.start for old in accepted):
            accepted.append(span)
    return tuple(sorted(accepted))


def known_spans(records: tuple[Record, ...]) -> tuple[Span, ...]:
    """Locate the generator's own labeled fields and their exact body echoes."""
    spans = []
    for record in records:
        structured = _structured_spans(record)
        spans.extend(structured)
        echoes = []
        for span in structured:
            value = getattr(record, span.field)
            pattern = rf"(?<!\w){re.escape(value)}(?!\w)"
            echoes.extend(
                Span(record.id, "body", match.start(), match.end(), span.label)
                for match in re.finditer(pattern, record.body)
            )
        spans.extend(_nonoverlapping(echoes))
    return tuple(sorted(spans))


def detect_spans(records: tuple[Record, ...]) -> tuple[Span, ...]:
    """Apply schema labels and text-pattern detection without labeled body echoes."""
    spans = []
    for record in records:
        spans.extend(_structured_spans(record))
        candidates = []
        for label, pattern, group in (
            ("identity", NAME_PATTERN, 1), ("email", EMAIL_PATTERN, 0), ("canary", CANARY_PATTERN, 0),
        ):
            for match in pattern.finditer(record.body):
                start, end = match.span(group)
                end = start + len(record.body[start:end].rstrip())
                if start < end:
                    candidates.append(Span(record.id, "body", start, end, label))
        spans.extend(_nonoverlapping(candidates))
    return tuple(sorted(spans))


@dataclass(frozen=True)
class _Signals:
    name: str
    email: str
    contact_email: str
    context: str
    evidence: str

    @property
    def surname(self) -> str:
        return self.name.rsplit(" ", 1)[-1]


def _signals(record: Record, fuzzy: bool) -> _Signals:
    return _Signals(
        name=normalized_text(record.identity),
        email=normalized_email(record.email),
        contact_email=normalized_email(record.email, collapse_tags=fuzzy),
        context=normalized_text(record.context),
        evidence=normalized_text(record.evidence),
    )


def _same(left: str, right: str) -> bool:
    return bool(left and left == right)


def _block_keys(signals: _Signals, fuzzy: bool) -> tuple[tuple[str, str], ...]:
    keys = [
        ("email", signals.contact_email), ("name", signals.name),
        ("context", signals.context), ("evidence", signals.evidence),
    ]
    if fuzzy:
        keys.append(("surname", signals.surname))
    return tuple((kind, value) for kind, value in keys if value)


def _name_score(left: _Signals, right: _Signals, fuzzy: bool) -> float:
    if _same(left.name, right.name):
        return 0.44
    if not fuzzy or not left.name or not right.name:
        return 0.0
    if _same(left.surname, right.surname) and left.name[0] == right.name[0]:
        return 0.33
    similarity = SequenceMatcher(None, left.name, right.name, autojunk=False).ratio()
    return 0.32 * similarity if similarity >= 0.78 else 0.0


def _score(left: _Signals, right: _Signals, fuzzy: bool) -> float:
    if _same(left.email, right.email):
        return 0.99
    if _same(left.contact_email, right.contact_email):
        return 0.94
    score = 0.06 + _name_score(left, right, fuzzy)
    if _same(left.context, right.context):
        score += 0.24
    if _same(left.evidence, right.evidence):
        score += 0.23
    return round(score, 6)


def _resolve(
    records: tuple[Record, ...], *, fuzzy: bool, constraints: bool, abstain: bool,
) -> tuple[dict[str, str], tuple[str, ...], tuple[tuple[str, str, float], ...]]:
    """Form anchor-centered clusters using blocked, weighted record-to-anchor edges."""
    signals = {record.id: _signals(record, fuzzy) for record in records}
    anchors = defaultdict(set)
    routing_anchors = defaultdict(set)
    assignments = {}
    unresolved = []
    pair_scores = []
    for record in records:
        if record.kind == "crm":
            assignments[record.id] = record.id
            for key in _block_keys(signals[record.id], fuzzy):
                anchors[record.tenant, key].add(record.id)
            route = normalized_email(record.email, collapse_tags=True)
            if route:
                routing_anchors[record.tenant, route].add(record.id)

    for record in sorted(records, key=lambda item: item.id):
        if record.kind == "crm":
            continue
        observed = signals[record.id]
        candidate_ids = set().union(*(anchors[record.tenant, key] for key in _block_keys(observed, fuzzy)))
        known_routes = routing_anchors[record.tenant, normalized_email(record.email, collapse_tags=True)]
        ranked = []
        for anchor_id in sorted(candidate_ids):
            score = _score(observed, signals[anchor_id], fuzzy)
            pair_scores.append((record.id, anchor_id, score))
            if not constraints or not known_routes or anchor_id in known_routes:
                ranked.append((score, anchor_id))
        ranked.sort(key=lambda item: (-item[0], item[1]))
        confident = bool(ranked) and ranked[0][0] >= LINK_THRESHOLD and (
            len(ranked) == 1 or round(ranked[0][0] - ranked[1][0], 6) >= LINK_MARGIN
        )
        if ranked and (confident or not abstain):
            assignments[record.id] = ranked[0][1]
        else:
            unresolved.append(record.id)
            assignments[record.id] = record.id
    return assignments, tuple(unresolved), tuple(pair_scores)


def _digest(*values: str) -> str:
    encoded = json.dumps(values, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.blake2b(encoded, digest_size=12, person=b"rb-world-v1").hexdigest()


def _inject_fault(
    records: tuple[Record, ...], groups: dict[str, str], fault: str, rate: float,
) -> tuple[tuple[str, ...], int]:
    anchors = defaultdict(dict)
    for record in records:
        if record.kind == "crm":
            anchors[record.tenant][groups[record.id]] = record.id

    eligible = [
        record for record in records
        if record.kind != "crm" and groups[record.id] in anchors[record.tenant]
        and (fault == "split" or len(anchors[record.tenant]) > 1)
    ]
    ordered = sorted(eligible, key=lambda record: _digest(fault, record.id))
    injected = ordered[:round(rate * len(ordered))]
    for record in injected:
        current = groups[record.id]
        groups[record.id] = (
            f"split/{record.id}" if fault == "split" else
            min(candidate for candidate in anchors[record.tenant] if candidate != current)
        )
    return tuple(sorted(record.id for record in injected)), len(eligible)


def _file_scope(record: Record) -> str:
    return record.id if record.kind == "email" else record.kind


def _replacement(record: Record, span: Span, arm: str, groups: dict[str, str]) -> str:
    if arm == "mask":
        return "[MASKED]"
    if arm in ("entity_aware", "oracle_consistent"):
        key = (record.tenant, groups[record.id])
    else:
        original = getattr(record, span.field)[span.start:span.end]
        key = (normalized_text(original),)
        if arm == "per_file":
            key = (_file_scope(record), *key)
    token = _digest(arm, span.label, *key)
    templates = {"identity": "Contact {}", "email": "contact-{}@replica.invalid", "canary": "replica-token-{}"}
    return templates[span.label].format(token)


def _rewrite(
    record: Record, spans: list[Span], arm: str, groups: dict[str, str],
) -> Record:
    by_field = defaultdict(list)
    for span in spans:
        by_field[span.field].append(span)
    fields = {}
    for field, field_spans in by_field.items():
        value = getattr(record, field)
        for span in sorted(field_spans, reverse=True):
            value = value[:span.start] + _replacement(record, span, arm, groups) + value[span.end:]
        fields[field] = value
    return replace(record, **fields)


def transform(
    records: tuple[Record, ...], arm: str, *, truth: Mapping[str, str] | None = None,
    detector: str = "controlled", fuzzy: bool = True, constraints: bool = True,
    abstain: bool = True, fault: str | None = None, fault_rate: float = 0.1,
) -> TransformResult:
    """Transform observed records. Only the explicitly designated oracle accepts gold IDs."""
    if arm not in ARMS:
        raise ValueError(f"unknown transformation arm {arm!r}")
    if detector not in ("controlled", "end_to_end"):
        raise ValueError(f"unknown detector mode {detector!r}")
    if fault not in (None, "split", "merge") or not 0 <= fault_rate <= 1:
        raise ValueError("invalid fault mode or rate")
    if fault and arm not in ("oracle_consistent", "entity_aware"):
        raise ValueError("link fault injection requires an entity-cluster arm")
    record_ids = {record.id for record in records}
    if len(record_ids) != len(records):
        raise ValueError("record IDs must be unique")
    if arm == "oracle_consistent":
        if truth is None or set(truth) != record_ids:
            raise ValueError("oracle needs complete gold for exactly the observed records")
    elif truth is not None:
        raise ValueError("only the oracle may receive gold identity IDs")

    spans = known_spans(records) if detector == "controlled" else detect_spans(records)
    groups = {}
    unresolved = ()
    pair_scores = ()
    injected = ()
    eligible = 0
    if arm == "entity_aware":
        groups, unresolved, pair_scores = _resolve(records, fuzzy=fuzzy, constraints=constraints, abstain=abstain)
    elif truth is not None:
        groups = dict(truth)
    if fault:
        injected, eligible = _inject_fault(records, groups, fault, fault_rate)

    if arm != "source":
        by_record = defaultdict(list)
        for span in spans:
            by_record[span.record_id].append(span)
        result = tuple(_rewrite(record, by_record[record.id], arm, groups) for record in records)
    else:
        result = records
    assignments = {}
    for record in result:
        route = normalized_email(record.email, collapse_tags=True)
        if arm in ("entity_aware", "oracle_consistent"):
            assignments[record.id] = _digest("cluster", record.tenant, groups[record.id])
        elif route:
            assignments[record.id] = _digest("route", record.tenant, route)
        else:
            assignments[record.id] = _digest("unroutable", record.tenant, record.id)
    return TransformResult(result, assignments, unresolved, pair_scores, spans, injected, eligible)
