"""Contextual sensitive-entity detection modules for RB-DETECT-002.

Core schema, metrics, benchmark generation, rule baselines, and the downstream
resolver integration adapter depend only on the Python standard library so that
the repository's zero-dependency CPU test suite remains intact. Optional ML
detectors and custom PyTorch training live under ``replicabench.detection.ml``.
"""

from .schema import (
    BIO_LABELS,
    ENTITY_LABELS,
    ID_TO_BIO,
    LABEL_TO_BIO_ID,
    PRIVACY_BENCH_TO_ENTITY,
    REPLICABENCH_TO_ENTITY,
    ENTITY_TO_REPLICABENCH,
    TAXONOMY_CATEGORIES,
    AnnotatedDocument,
    DetectedSpan,
    DetectorResult,
    GoldSpan,
)

__all__ = [
    "AnnotatedDocument",
    "BIO_LABELS",
    "DetectedSpan",
    "DetectorResult",
    "ENTITY_LABELS",
    "ENTITY_TO_REPLICABENCH",
    "GoldSpan",
    "ID_TO_BIO",
    "LABEL_TO_BIO_ID",
    "PRIVACY_BENCH_TO_ENTITY",
    "REPLICABENCH_TO_ENTITY",
    "TAXONOMY_CATEGORIES",
]
