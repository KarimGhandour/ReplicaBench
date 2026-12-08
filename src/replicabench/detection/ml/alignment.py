"""Character-to-subword BIO alignment, sliding-window chunking, and span decoding."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

from ..schema import (
    AnnotatedDocument,
    BIO_LABELS,
    DetectedSpan,
    ID_TO_BIO,
    LABEL_TO_BIO_ID,
    resolve_overlaps,
)


IGNORE_INDEX = -100


@dataclass(frozen=True)
class AlignedWindow:
    """Single tokenized window with character offset mapping and BIO token labels."""

    doc_id: str
    window_idx: int
    input_ids: tuple[int, ...]
    attention_mask: tuple[int, ...]
    offsets: tuple[tuple[int, int], ...]
    labels: tuple[int, ...]
    weight: float = 1.0


def _trimmed_offset(text: str, start: int, end: int) -> tuple[int, int]:
    """Strip leading/trailing whitespace from a subword offset (handles SentencePiece ▁)."""
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


def align_document_to_windows(
    doc: AnnotatedDocument,
    tokenizer: Any,
    *,
    max_length: int = 192,
    doc_stride: int = 48,
    weight: float = 1.0,
) -> list[AlignedWindow]:
    """Tokenize a document with sliding windows and align all subwords of gold spans to BIO IDs.

    Every subword overlapping a gold span receives B-<LABEL> (first subword) or
    I-<LABEL> (continuation subwords), avoiding continuation-subword truncation.
    When ``doc.incomplete_annotations`` is True, tokens outside known gold spans
    receive ``IGNORE_INDEX`` (-100) rather than being forced to negative ``O``.
    """
    encoding = tokenizer(
        doc.text,
        truncation=True,
        max_length=max_length,
        stride=doc_stride,
        return_overflowing_tokens=True,
        return_offsets_mapping=True,
        padding=False,
    )
    windows: list[AlignedWindow] = []
    gold_spans = sorted(doc.spans, key=lambda s: (s.start, s.end))

    for win_idx, (ids, mask, raw_offsets) in enumerate(
        zip(encoding["input_ids"], encoding["attention_mask"], encoding["offset_mapping"])
    ):
        labels: list[int] = []
        clean_offsets: list[tuple[int, int]] = []
        prev_span_idx: int | None = None

        for tok_s, tok_e in raw_offsets:
            if tok_s == 0 and tok_e == 0:
                clean_offsets.append((0, 0))
                labels.append(IGNORE_INDEX)
                prev_span_idx = None
                continue

            cs, ce = _trimmed_offset(doc.text, int(tok_s), int(tok_e))
            clean_offsets.append((cs, ce))
            if cs >= ce:
                labels.append(IGNORE_INDEX)
                prev_span_idx = None
                continue

            matched_idx: int | None = None
            best_overlap = 0
            for sp_idx, sp in enumerate(gold_spans):
                ov = min(ce, sp.end) - max(cs, sp.start)
                if ov > best_overlap:
                    best_overlap = ov
                    matched_idx = sp_idx

            if matched_idx is not None and best_overlap > 0:
                ent_label = gold_spans[matched_idx].label
                prefix = "I-" if prev_span_idx == matched_idx else "B-"
                bio_tag = f"{prefix}{ent_label}"
                labels.append(LABEL_TO_BIO_ID.get(bio_tag, 0))
                prev_span_idx = matched_idx
            else:
                labels.append(IGNORE_INDEX if doc.incomplete_annotations else 0)
                prev_span_idx = None

        windows.append(
            AlignedWindow(
                doc_id=doc.doc_id,
                window_idx=win_idx,
                input_ids=tuple(int(x) for x in ids),
                attention_mask=tuple(int(x) for x in mask),
                offsets=tuple(clean_offsets),
                labels=tuple(labels),
                weight=float(weight),
            )
        )
    return windows


def decode_window_spans(
    text: str,
    offsets: tuple[tuple[int, int], ...] | list[tuple[int, int]],
    probs: list[list[float]],
    *,
    min_score: float = 0.05,
    source: str = "neural_bio",
) -> list[DetectedSpan]:
    """Decode per-token BIO probability vectors into character-offset spans.

    Uses entity-mass confidence ``1 - P(O)`` to form candidate spans down to
    ``min_score`` so downstream threshold sweeps and calibration curves have
    full support across [0.05, 0.99].
    """
    n_labels = len(BIO_LABELS)
    if not probs:
        return []
    spans: list[DetectedSpan] = []

    cur_label: str | None = None
    cur_start = -1
    cur_end = -1
    cur_scores: list[float] = []

    def flush() -> None:
        nonlocal cur_label, cur_start, cur_end, cur_scores
        if cur_label is not None and cur_start < cur_end and cur_scores:
            # Geometric mean of per-token entity probability across the span
            log_mean = sum(math.log(max(s, 1e-6)) for s in cur_scores) / len(cur_scores)
            span_score = min(max(math.exp(log_mean), 0.0), 1.0)
            if span_score >= min_score:
                s, e = _trimmed_offset(text, cur_start, cur_end)
                if s < e:
                    spans.append(
                        DetectedSpan(
                            start=s,
                            end=e,
                            label=cur_label,
                            score=round(span_score, 6),
                            text=text[s:e],
                            source=source,
                        )
                    )
        cur_label = None
        cur_start = -1
        cur_end = -1
        cur_scores = []

    for (tok_s, tok_e), tok_probs in zip(offsets, probs):
        if tok_s == 0 and tok_e == 0:
            flush()
            continue
        if len(tok_probs) != n_labels:
            continue
        p_o = tok_probs[0]
        entity_mass = 1.0 - p_o

        # Find highest-probability non-O tag
        best_ent_id = 1
        best_ent_p = tok_probs[1]
        for idx in range(2, n_labels):
            if tok_probs[idx] > best_ent_p:
                best_ent_p = tok_probs[idx]
                best_ent_id = idx

        if entity_mass < min_score:
            flush()
            continue

        tag = ID_TO_BIO[best_ent_id]
        prefix, ent_type = tag.split("-", 1)
        tok_conf = min(max(entity_mass, 0.0), 1.0)

        # Merge continuation tokens or adjacent subwords of same entity type
        if (
            cur_label == ent_type
            and (prefix == "I" or tok_s <= cur_end)
            and tok_s - cur_end <= 2
        ):
            cur_end = max(cur_end, tok_e)
            cur_scores.append(tok_conf)
        else:
            flush()
            cur_label = ent_type
            cur_start = tok_s
            cur_end = tok_e
            cur_scores = [tok_conf]

    flush()
    return spans


def merge_window_predictions(window_spans: list[DetectedSpan]) -> tuple[DetectedSpan, ...]:
    """Deduplicate and resolve overlapping spans emitted across sliding windows."""
    best_by_key: dict[tuple[int, int, str], DetectedSpan] = {}
    for sp in window_spans:
        key = (sp.start, sp.end, sp.label)
        prev = best_by_key.get(key)
        if prev is None or sp.score > prev.score:
            best_by_key[key] = sp
    return resolve_overlaps(list(best_by_key.values()))
