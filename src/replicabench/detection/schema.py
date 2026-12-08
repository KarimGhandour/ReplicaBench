"""Unified span, document, and label schemas for RB-DETECT-002."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol


ENTITY_LABELS: tuple[str, ...] = ("PERSON", "EMAIL", "USERNAME", "CANARY")

BIO_LABELS: tuple[str, ...] = (
    "O",
    "B-PERSON",
    "I-PERSON",
    "B-EMAIL",
    "I-EMAIL",
    "B-USERNAME",
    "I-USERNAME",
    "B-CANARY",
    "I-CANARY",
)
LABEL_TO_BIO_ID: dict[str, int] = {label: idx for idx, label in enumerate(BIO_LABELS)}
ID_TO_BIO: dict[int, str] = {idx: label for idx, label in enumerate(BIO_LABELS)}

REPLICABENCH_TO_ENTITY: dict[str, str] = {
    "identity": "PERSON",
    "email": "EMAIL",
    "canary": "CANARY",
}
ENTITY_TO_REPLICABENCH: dict[str, str] = {
    "PERSON": "identity",
    "EMAIL": "email",
    "USERNAME": "identity",
    "CANARY": "canary",
}

PRIVACY_BENCH_TO_ENTITY: dict[str, str] = {
    "NAME_GIVEN": "PERSON",
    "NAME_FAMILY": "PERSON",
    "EMAIL_ADDRESS": "EMAIL",
    "USERNAME": "USERNAME",
}

TAXONOMY_CATEGORIES: tuple[str, ...] = (
    "full_name",
    "initials",
    "short_name",
    "alias_inverted",
    "honorific_name",
    "ambiguous_word_name",
    "multilingual_name",
    "email_address",
    "username_handle",
    "canary_token",
    "structured_field",
    "unstructured_prose",
    "other",
)


@dataclass(frozen=True, order=True)
class GoldSpan:
    """Ground-truth sensitive entity span in character offsets [start, end)."""

    start: int
    end: int
    label: str
    category: str = "other"
    text: str = ""
    entity_key: str = ""


@dataclass(frozen=True, order=True)
class DetectedSpan:
    """Detector-emitted entity span with confidence score in [0, 1]."""

    start: int
    end: int
    label: str
    score: float = 1.0
    text: str = ""
    source: str = ""


@dataclass(frozen=True)
class AnnotatedDocument:
    """Single text unit with character-level gold spans and split provenance."""

    doc_id: str
    text: str
    spans: tuple[GoldSpan, ...]
    split: str
    domain: str
    format_kind: str
    world_id: str = ""
    record_id: str = ""
    field_name: str = "body"
    distractors: tuple[tuple[int, int, str], ...] = ()
    incomplete_annotations: bool = False
    metadata: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class DetectorResult:
    """Batch prediction output with measured runtime and resource metadata."""

    detector_name: str
    predictions: dict[str, tuple[DetectedSpan, ...]]
    wall_seconds: float
    cpu_seconds: float
    peak_rss_bytes: int | None = None
    peak_vram_bytes: int | None = None
    metadata: dict[str, object] = field(default_factory=dict)


class SpanDetector(Protocol):
    """Uniform interface implemented by D0 through D5 detectors."""

    name: str

    def predict_text(self, text: str, *, threshold: float = 0.5) -> tuple[DetectedSpan, ...]:
        """Return non-overlapping sensitive spans for a single text string."""

    def predict_documents(
        self,
        documents: tuple[AnnotatedDocument, ...] | list[AnnotatedDocument],
        *,
        threshold: float = 0.5,
    ) -> DetectorResult:
        """Run detection across a batch of documents and capture profiling metrics."""


def resolve_overlaps(spans: list[DetectedSpan]) -> tuple[DetectedSpan, ...]:
    """Resolve overlapping spans by label priority, higher score, then longer length."""
    priority = {"EMAIL": 0, "CANARY": 1, "USERNAME": 2, "PERSON": 3}
    ordered = sorted(
        spans,
        key=lambda s: (
            priority.get(s.label, 9),
            -s.score,
            -(s.end - s.start),
            s.start,
        ),
    )
    accepted: list[DetectedSpan] = []
    for candidate in ordered:
        if candidate.start >= candidate.end:
            continue
        if all(candidate.end <= old.start or old.end <= candidate.start for old in accepted):
            accepted.append(candidate)
    return tuple(sorted(accepted, key=lambda s: (s.start, s.end, s.label)))
