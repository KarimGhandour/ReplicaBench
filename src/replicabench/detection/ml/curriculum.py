"""PAIEC/MDKD-inspired disagreement-targeted hard-example curriculum mining (train-only).

This module implements a supervised hard-example curriculum inspired by:
  - PAIEC error auditing (structured failure decomposition & calibration auditing)
  - MDKD disagreement-targeted learning (concentrating updates on the model's
    uncovered mass / teacher-student disagreement rather than already-absorbed easy cases)

NOTE: This is NOT exact Maximum Divergence Knowledge Distillation (which uses
token-level rejection sampling on autoregressive teacher trajectories). Here we
construct a training-only hard-example pool from false negatives, false positives,
high-uncertainty student predictions, inter-detector disagreement, and ambiguous
contextual cues, while accounting for every second of mining/rescoring compute.
"""

from __future__ import annotations

from collections import Counter
from time import perf_counter, process_time

from ..metrics import match_spans_exact, span_iou
from ..schema import AnnotatedDocument, DetectedSpan

_HARD_TAXONOMY_CATEGORIES = {
    "ambiguous_word_name",
    "short_name",
    "initials",
    "honorific_name",
    "multilingual_name",
    "alias_inverted",
}


def _pairwise_disagreement(
    preds_a: tuple[DetectedSpan, ...],
    preds_b: tuple[DetectedSpan, ...],
    *,
    threshold: float = 0.5,
) -> float:
    """Symmetric span disagreement rate in [0, 1] between two detector outputs."""
    a = [s for s in preds_a if s.score >= threshold]
    b = [s for s in preds_b if s.score >= threshold]
    if not a and not b:
        return 0.0
    matched_b: set[int] = set()
    matches = 0
    for sa in a:
        for bi, sb in enumerate(b):
            if bi in matched_b or sa.label != sb.label:
                continue
            if span_iou(sa.start, sa.end, sb.start, sb.end) >= 0.5:
                matched_b.add(bi)
                matches += 1
                break
    union = len(a) + len(b) - matches
    return 1.0 - (matches / union) if union > 0 else 0.0


def build_disagreement_curriculum(
    train_docs: list[AnnotatedDocument],
    *,
    detector_predictions: dict[str, dict[str, tuple[DetectedSpan, ...]]],
    student_predictions: dict[str, tuple[DetectedSpan, ...]] | None = None,
    student_entropies: dict[str, float] | None = None,
    forbidden_doc_ids: set[str] | None = None,
    mining_wall_seconds: float = 0.0,
    mining_cpu_seconds: float = 0.0,
    alpha: float = 2.5,
    max_weight: float = 6.0,
) -> tuple[dict[str, float], dict[str, object]]:
    """Score every training document on 5 mining axes and produce tempered sampling weights.

    Strictly forbids any validation or locked-test document IDs from entering the pool.
    """
    t0 = perf_counter()
    c0 = process_time()

    train_ids = {doc.doc_id for doc in train_docs}
    if forbidden_doc_ids:
        leak = train_ids & forbidden_doc_ids
        if leak:
            raise ValueError(f"CURRICULUM LEAKAGE GUARD: {len(leak)} non-train docs in mining pool")

    det_names = sorted(detector_predictions)
    weights: dict[str, float] = {}
    pool_reasons: Counter[str] = Counter()
    hard_doc_count = 0
    difficulty_scores: list[float] = []

    for doc in train_docs:
        fn_signal = 0.0
        fp_signal = 0.0
        disagree_signal = 0.0
        uncertainty_signal = 0.0
        ambiguous_signal = 0.0
        reasons: list[str] = []

        # 1 & 2. False-negative and false-positive mining across reference detectors + warmup student
        sources: list[tuple[str, tuple[DetectedSpan, ...]]] = [
            (name, detector_predictions[name].get(doc.doc_id, ())) for name in det_names
        ]
        if student_predictions is not None:
            sources.append(("warmup_student", student_predictions.get(doc.doc_id, ())))

        fn_hits = 0
        fp_hits = 0
        for src_name, raw_preds in sources:
            filt = tuple(s for s in raw_preds if s.score >= 0.5)
            _, fps, fns = match_spans_exact(doc.spans, filt)
            if fns:
                fn_hits += 1
            if fps:
                fp_hits += 1

        if sources:
            fn_signal = fn_hits / len(sources)
            fp_signal = fp_hits / len(sources)
        if fn_hits > 0:
            reasons.append("false_negative")
        if fp_hits > 0:
            reasons.append("false_positive")

        # 3. Inter-detector disagreement (uncovered mass across distinct pretrained architectures)
        if len(det_names) >= 2:
            pair_vals = []
            for i in range(len(det_names)):
                for j in range(i + 1, len(det_names)):
                    pa = detector_predictions[det_names[i]].get(doc.doc_id, ())
                    pb = detector_predictions[det_names[j]].get(doc.doc_id, ())
                    pair_vals.append(_pairwise_disagreement(pa, pb))
            disagree_signal = sum(pair_vals) / len(pair_vals) if pair_vals else 0.0
            if disagree_signal >= 0.25:
                reasons.append("detector_disagreement")

        # 4. Student predictive uncertainty (normalized top-k token entropy)
        if student_entropies is not None:
            ent = float(student_entropies.get(doc.doc_id, 0.0))
            # Normalize by log(9) ~= 2.197
            uncertainty_signal = min(ent / 2.197, 1.0)
            if uncertainty_signal >= 0.20:
                reasons.append("high_uncertainty")

        # 5. Ambiguous contextual cues (hard taxonomy categories or planted distractors)
        has_hard_cat = any(sp.category in _HARD_TAXONOMY_CATEGORIES for sp in doc.spans)
        has_distractor = bool(doc.distractors)
        if has_hard_cat or has_distractor:
            ambiguous_signal = 0.5 * float(has_hard_cat) + 0.5 * float(has_distractor)
            reasons.append("ambiguous_context")

        # Weighted difficulty combining FN (highest privacy weight), FP, disagreement, uncertainty, context
        difficulty = (
            1.40 * fn_signal
            + 1.00 * fp_signal
            + 0.90 * disagree_signal
            + 1.10 * uncertainty_signal
            + 0.60 * ambiguous_signal
        )
        # Tempered importance weight >= 1.0 so easy examples retain non-zero support
        w = min(1.0 + alpha * difficulty, max_weight)
        weights[doc.doc_id] = round(w, 6)
        difficulty_scores.append(difficulty)
        if reasons:
            hard_doc_count += 1
            for r in reasons:
                pool_reasons[r] += 1

    scoring_wall = perf_counter() - t0
    scoring_cpu = process_time() - c0
    mean_w = sum(weights.values()) / max(len(weights), 1)
    top_quartile_cutoff = sorted(difficulty_scores)[int(0.75 * len(difficulty_scores))] if difficulty_scores else 0.0

    audit = {
        "method": "PAIEC_MDKD_inspired_disagreement_curriculum",
        "is_exact_mdkd": False,
        "train_pool_size": len(train_docs),
        "hard_pool_size": hard_doc_count,
        "hard_pool_fraction": round(hard_doc_count / max(len(train_docs), 1), 4),
        "reason_counts": dict(sorted(pool_reasons.items())),
        "detectors_used_for_disagreement": det_names,
        "used_student_uncertainty": student_entropies is not None,
        "alpha": alpha,
        "max_weight": max_weight,
        "mean_weight": round(mean_w, 4),
        "top_quartile_difficulty": round(top_quartile_cutoff, 4),
        "mining_wall_seconds": round(mining_wall_seconds + scoring_wall, 4),
        "mining_cpu_seconds": round(mining_cpu_seconds + scoring_cpu, 4),
    }
    return weights, audit
