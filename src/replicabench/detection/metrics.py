"""Span, survival, leakage, collateral-damage, calibration and risk-coverage metrics."""

from __future__ import annotations

from collections import Counter, defaultdict
import math
from random import Random
import re
import unicodedata

from .schema import AnnotatedDocument, DetectedSpan, ENTITY_LABELS, GoldSpan


def normalize_surface(value: str) -> str:
    """Casefold and collapse whitespace after NFKC normalization."""
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def _safe_ratio(num: float, den: float) -> float | None:
    return num / den if den else None


def f_beta(precision: float | None, recall: float | None, beta: float = 1.0) -> float | None:
    if precision is None or recall is None:
        return None
    if precision == 0.0 and recall == 0.0:
        return 0.0
    b2 = beta * beta
    return (1.0 + b2) * precision * recall / (b2 * precision + recall)


def _counts_summary(tp: int, fp: int, fn: int, unknown: int = 0) -> dict[str, float | int | None]:
    precision = _safe_ratio(tp, tp + fp)
    recall = _safe_ratio(tp, tp + fn)
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "unknown_unannotated": unknown,
        "support": tp + fn,
        "predicted": tp + fp + unknown,
        "precision": precision,
        "recall": recall,
        "f1": f_beta(precision, recall, 1.0),
        "f5": f_beta(precision, recall, 5.0),
    }


def span_iou(a_start: int, a_end: int, b_start: int, b_end: int) -> float:
    inter = max(0, min(a_end, b_end) - max(a_start, b_start))
    if inter <= 0:
        return 0.0
    union = max(a_end, b_end) - min(a_start, b_start)
    return inter / union if union > 0 else 0.0


def match_spans_exact(
    gold: tuple[GoldSpan, ...],
    preds: tuple[DetectedSpan, ...],
    *,
    allowed_labels: set[str] | None = None,
) -> tuple[list[tuple[GoldSpan, DetectedSpan]], list[DetectedSpan], list[GoldSpan]]:
    """Match predicted spans to gold spans requiring identical (start, end, label)."""
    gold_filtered = [g for g in gold if allowed_labels is None or g.label in allowed_labels]
    pred_filtered = [p for p in preds if allowed_labels is None or p.label in allowed_labels]
    gold_by_key: dict[tuple[int, int, str], list[GoldSpan]] = defaultdict(list)
    for g in gold_filtered:
        gold_by_key[(g.start, g.end, g.label)].append(g)

    matched: list[tuple[GoldSpan, DetectedSpan]] = []
    unmatched_preds: list[DetectedSpan] = []
    for p in pred_filtered:
        bucket = gold_by_key.get((p.start, p.end, p.label))
        if bucket:
            matched.append((bucket.pop(0), p))
        else:
            unmatched_preds.append(p)
    unmatched_gold = [g for bucket in gold_by_key.values() for g in bucket]
    return matched, unmatched_preds, unmatched_gold


def match_spans_overlap(
    gold: tuple[GoldSpan, ...],
    preds: tuple[DetectedSpan, ...],
    *,
    min_iou: float = 0.01,
    allowed_labels: set[str] | None = None,
) -> tuple[list[tuple[GoldSpan, DetectedSpan]], list[DetectedSpan], list[GoldSpan]]:
    """Greedy maximum-IoU one-to-one matching with identical entity label."""
    gold_filtered = [g for g in gold if allowed_labels is None or g.label in allowed_labels]
    pred_filtered = [p for p in preds if allowed_labels is None or p.label in allowed_labels]
    pairs: list[tuple[float, int, int]] = []
    for gi, g in enumerate(gold_filtered):
        for pi, p in enumerate(pred_filtered):
            if g.label != p.label:
                continue
            iou = span_iou(g.start, g.end, p.start, p.end)
            if iou >= min_iou:
                pairs.append((iou, gi, pi))
    pairs.sort(key=lambda item: (-item[0], item[1], item[2]))
    used_g: set[int] = set()
    used_p: set[int] = set()
    matched: list[tuple[GoldSpan, DetectedSpan]] = []
    for _, gi, pi in pairs:
        if gi not in used_g and pi not in used_p:
            used_g.add(gi)
            used_p.add(pi)
            matched.append((gold_filtered[gi], pred_filtered[pi]))
    unmatched_preds = [p for pi, p in enumerate(pred_filtered) if pi not in used_p]
    unmatched_gold = [g for gi, g in enumerate(gold_filtered) if gi not in used_g]
    return matched, unmatched_preds, unmatched_gold


def _apply_mask_to_text(text: str, preds: tuple[DetectedSpan, ...]) -> str:
    """Replace predicted spans with neutral placeholders for survival scanning."""
    ordered = sorted(preds, key=lambda s: (s.start, s.end), reverse=True)
    masked = text
    for span in ordered:
        masked = masked[: span.start] + f"[{span.label}]" + masked[span.end :]
    return masked


def _contains_normalized_value(corpus: str, value: str, label: str) -> bool:
    if not value:
        return False
    extra = "@._+-" if label == "EMAIL" else "-_" if label in ("CANARY", "USERNAME") else "_"

    def is_id_char(ch: str) -> bool:
        return ch.isalnum() or ch in extra

    pos = corpus.find(value)
    while pos >= 0:
        end = pos + len(value)
        left_ok = pos == 0 or not is_id_char(corpus[pos - 1])
        right_ok = end == len(corpus) or not is_id_char(corpus[end])
        if label == "EMAIL" and corpus[end : end + 1] == ".":
            right_ok = end + 1 == len(corpus) or not is_id_char(corpus[end + 1])
        if left_ok and right_ok:
            return True
        pos = corpus.find(value, pos + 1)
    return False


def compute_calibration(
    observations: list[tuple[float, int]],
    *,
    num_bins: int = 10,
) -> dict[str, object]:
    """Compute Brier score, ECE, NLL and denominator-aware reliability bins."""
    bins = [[0, 0.0, 0] for _ in range(num_bins)]
    brier_sum = 0.0
    nll_sum = 0.0
    eps = 1e-7
    for score, label in observations:
        p = min(max(float(score), 0.0), 1.0)
        y = int(label)
        idx = min(int(p * num_bins), num_bins - 1)
        bins[idx][0] += 1
        bins[idx][1] += p
        bins[idx][2] += y
        brier_sum += (p - y) ** 2
        p_clip = min(max(p, eps), 1.0 - eps)
        nll_sum += -(y * math.log(p_clip) + (1 - y) * math.log(1.0 - p_clip))
    total = sum(b[0] for b in bins)
    reliability = [
        {
            "lower": idx / num_bins,
            "upper": (idx + 1) / num_bins,
            "count": count,
            "mean_score": _safe_ratio(score_sum, count),
            "empirical_rate": _safe_ratio(pos_count, count),
        }
        for idx, (count, score_sum, pos_count) in enumerate(bins)
    ]
    ece = _safe_ratio(sum(abs(score_sum - pos_count) for _, score_sum, pos_count in bins), total)
    return {
        "count": total,
        "positive_count": sum(b[2] for b in bins),
        "brier": _safe_ratio(brier_sum, total),
        "ece": ece,
        "nll": _safe_ratio(nll_sum, total),
        "bins": reliability,
    }


def _logit(p: float) -> float:
    p_clip = min(max(p, 1e-6), 1.0 - 1e-6)
    return math.log(p_clip / (1.0 - p_clip))


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def apply_temperature(score: float, temperature: float) -> float:
    """Apply single-parameter temperature scaling to a probability in (0, 1)."""
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    return _sigmoid(_logit(score) / temperature)


def fit_temperature(observations: list[tuple[float, int]]) -> dict[str, float | None]:
    """Fit a 1-parameter temperature T > 0 minimizing NLL on calibration observations."""
    if not observations:
        return {"temperature": 1.0, "nll_before": None, "nll_after": None}

    def nll(temp: float) -> float:
        total = 0.0
        for p, y in observations:
            q = min(max(apply_temperature(p, temp), 1e-7), 1.0 - 1e-7)
            total += -(y * math.log(q) + (1 - y) * math.log(1.0 - q))
        return total / len(observations)

    best_t = 1.0
    best_loss = nll(1.0)
    # Coarse log-grid then local golden-section refinement
    for exp_idx in range(-25, 36):
        cand = math.exp(exp_idx * 0.1)
        loss = nll(cand)
        if loss < best_loss:
            best_loss = loss
            best_t = cand
    low = max(0.05, best_t * 0.75)
    high = min(50.0, best_t * 1.35)
    phi = (math.sqrt(5.0) - 1.0) / 2.0
    for _ in range(35):
        m1 = high - phi * (high - low)
        m2 = low + phi * (high - low)
        if nll(m1) < nll(m2):
            high = m2
        else:
            low = m1
    best_t = 0.5 * (low + high)
    return {
        "temperature": round(best_t, 6),
        "nll_before": nll(1.0),
        "nll_after": nll(best_t),
    }


def evaluate_predictions(
    documents: tuple[AnnotatedDocument, ...] | list[AnnotatedDocument],
    predictions: dict[str, tuple[DetectedSpan, ...]],
    *,
    threshold: float = 0.5,
    temperature: float = 1.0,
    allowed_labels: tuple[str, ...] = ENTITY_LABELS,
    bootstrap_seed: int = 20261208,
    bootstrap_reps: int = 1000,
) -> dict[str, object]:
    """Evaluate detector predictions across span, survival, leakage, collateral and calibration axes."""
    label_set = set(allowed_labels)
    exact_counts: dict[str, Counter[str]] = {lab: Counter() for lab in allowed_labels}
    overlap_counts: dict[str, Counter[str]] = {lab: Counter() for lab in allowed_labels}
    category_counts: dict[str, Counter[str]] = defaultdict(Counter)
    format_counts: dict[str, Counter[str]] = defaultdict(Counter)

    # World-grouped structures for distinct-original-value survival and bootstrap
    by_world_docs: dict[str, list[AnnotatedDocument]] = defaultdict(list)
    by_world_preds: dict[str, dict[str, tuple[DetectedSpan, ...]]] = defaultdict(dict)
    by_world_person_counts: dict[str, Counter[str]] = defaultdict(Counter)

    doc_with_gold_person = 0
    doc_person_leakage = 0
    doc_with_any_gold = 0
    doc_any_leakage = 0

    non_pii_chars_total = 0
    non_pii_chars_masked = 0
    non_pii_tokens_total = 0
    non_pii_tokens_masked = 0
    distractor_total = 0
    distractor_fp = 0
    distractor_by_kind: dict[str, Counter[str]] = defaultdict(Counter)

    calibration_obs_exact: list[tuple[float, int]] = []
    calibration_obs_overlap: list[tuple[float, int]] = []

    token_re = re.compile(r"\w+")

    for doc in documents:
        world_key = doc.world_id or doc.domain or doc.doc_id
        by_world_docs[world_key].append(doc)

        raw_preds = predictions.get(doc.doc_id, ())
        scaled_preds: list[DetectedSpan] = []
        for sp in raw_preds:
            if sp.label not in label_set:
                continue
            cal_score = apply_temperature(sp.score, temperature) if temperature != 1.0 else sp.score
            if cal_score >= threshold:
                scaled_preds.append(
                    DetectedSpan(sp.start, sp.end, sp.label, cal_score, sp.text, sp.source)
                )
        filtered = tuple(scaled_preds)
        by_world_preds[world_key][doc.doc_id] = filtered

        # Exact matching
        ex_matched, ex_fp, ex_fn = match_spans_exact(doc.spans, filtered, allowed_labels=label_set)
        for g, p in ex_matched:
            exact_counts[g.label]["tp"] += 1
            category_counts[g.category]["tp"] += 1
            format_counts[doc.format_kind]["tp"] += 1
            if g.label == "PERSON":
                by_world_person_counts[world_key]["tp"] += 1
            calibration_obs_exact.append((p.score, 1))
        for p in ex_fp:
            if doc.incomplete_annotations:
                exact_counts[p.label]["unknown"] += 1
            else:
                exact_counts[p.label]["fp"] += 1
                format_counts[doc.format_kind]["fp"] += 1
                if p.label == "PERSON":
                    by_world_person_counts[world_key]["fp"] += 1
                calibration_obs_exact.append((p.score, 0))
        for g in ex_fn:
            exact_counts[g.label]["fn"] += 1
            category_counts[g.category]["fn"] += 1
            format_counts[doc.format_kind]["fn"] += 1
            if g.label == "PERSON":
                by_world_person_counts[world_key]["fn"] += 1

        # Overlap matching
        ov_matched, ov_fp, ov_fn = match_spans_overlap(doc.spans, filtered, allowed_labels=label_set)
        for g, p in ov_matched:
            overlap_counts[g.label]["tp"] += 1
            calibration_obs_overlap.append((p.score, 1))
        for p in ov_fp:
            if doc.incomplete_annotations:
                overlap_counts[p.label]["unknown"] += 1
            else:
                overlap_counts[p.label]["fp"] += 1
                calibration_obs_overlap.append((p.score, 0))
        for g in ov_fn:
            overlap_counts[g.label]["fn"] += 1

        # Document-level leakage occurrence (any gold span surviving unmasked in doc)
        gold_relevant = [g for g in doc.spans if g.label in label_set]
        masked_text = normalize_surface(_apply_mask_to_text(doc.text, filtered))
        if gold_relevant:
            doc_with_any_gold += 1
            leaked_any = False
            for g in gold_relevant:
                val = normalize_surface(g.text or doc.text[g.start : g.end])
                if val and _contains_normalized_value(masked_text, val, g.label):
                    leaked_any = True
                    break
            if leaked_any:
                doc_any_leakage += 1

        gold_persons = [g for g in doc.spans if g.label == "PERSON"]
        if gold_persons:
            doc_with_gold_person += 1
            leaked_person = False
            for g in gold_persons:
                val = normalize_surface(g.text or doc.text[g.start : g.end])
                if val and _contains_normalized_value(masked_text, val, "PERSON"):
                    leaked_person = True
                    break
            if leaked_person:
                doc_person_leakage += 1

        # False-positive collateral damage (only meaningful when exhaustively annotated)
        if not doc.incomplete_annotations:
            gold_mask = bytearray(len(doc.text))
            for g in gold_relevant:
                for idx in range(max(0, g.start), min(len(doc.text), g.end)):
                    gold_mask[idx] = 1
            pred_mask = bytearray(len(doc.text))
            for p in filtered:
                for idx in range(max(0, p.start), min(len(doc.text), p.end)):
                    pred_mask[idx] = 1
            for idx in range(len(doc.text)):
                if not gold_mask[idx]:
                    non_pii_chars_total += 1
                    if pred_mask[idx]:
                        non_pii_chars_masked += 1
            for match in token_re.finditer(doc.text):
                s, e = match.start(), match.end()
                if not any(gold_mask[s:e]):
                    non_pii_tokens_total += 1
                    if any(pred_mask[s:e]):
                        non_pii_tokens_masked += 1

            for ds, de, dkind in doc.distractors:
                distractor_total += 1
                distractor_by_kind[dkind]["total"] += 1
                hit = any(p.start < de and ds < p.end for p in filtered)
                if hit:
                    distractor_fp += 1
                    distractor_by_kind[dkind]["fp"] += 1

    # Distinct-original-value survival pooled across worlds/exports
    survival_counts: dict[str, Counter[str]] = {lab: Counter() for lab in allowed_labels}
    for world_key, world_docs in sorted(by_world_docs.items()):
        world_preds = by_world_preds[world_key]
        masked_corpus = "\n".join(
            normalize_surface(_apply_mask_to_text(doc.text, world_preds.get(doc.doc_id, ())))
            for doc in world_docs
        )
        known_by_label: dict[str, set[str]] = {lab: set() for lab in allowed_labels}
        for doc in world_docs:
            for g in doc.spans:
                if g.label in label_set:
                    val = normalize_surface(g.text or doc.text[g.start : g.end])
                    if val:
                        known_by_label[g.label].add(val)
        for lab, values in known_by_label.items():
            survival_counts[lab]["total"] += len(values)
            for val in values:
                if _contains_normalized_value(masked_corpus, val, lab):
                    survival_counts[lab]["survived"] += 1

    # Aggregate exact and overlap across all labels
    tot_ex = Counter()
    tot_ov = Counter()
    per_label_exact = {}
    per_label_overlap = {}
    for lab in allowed_labels:
        c_ex = exact_counts[lab]
        c_ov = overlap_counts[lab]
        tot_ex.update(c_ex)
        tot_ov.update(c_ov)
        per_label_exact[lab] = _counts_summary(c_ex["tp"], c_ex["fp"], c_ex["fn"], c_ex["unknown"])
        per_label_overlap[lab] = _counts_summary(c_ov["tp"], c_ov["fp"], c_ov["fn"], c_ov["unknown"])

    per_category = {
        cat: {
            "tp": c["tp"],
            "fn": c["fn"],
            "support": c["tp"] + c["fn"],
            "recall": _safe_ratio(c["tp"], c["tp"] + c["fn"]),
        }
        for cat, c in sorted(category_counts.items())
    }
    per_format = {
        fmt: _counts_summary(c["tp"], c["fp"], c["fn"])
        for fmt, c in sorted(format_counts.items())
    }

    # World-cluster bootstrap for PERSON exact precision/recall/F1/F5
    world_keys = sorted(by_world_docs)
    bootstrap_ci = _world_bootstrap_person(
        [by_world_person_counts[k] for k in world_keys],
        seed=bootstrap_seed,
        reps=bootstrap_reps,
    )

    survival_summary = {
        lab: {
            "survived": survival_counts[lab]["survived"],
            "total": survival_counts[lab]["total"],
            "rate": _safe_ratio(survival_counts[lab]["survived"], survival_counts[lab]["total"]),
        }
        for lab in allowed_labels
    }

    return {
        "threshold": threshold,
        "temperature": temperature,
        "documents": len(documents),
        "worlds": len(world_keys),
        "overall_exact": _counts_summary(
            tot_ex["tp"], tot_ex["fp"], tot_ex["fn"], tot_ex["unknown"]
        ),
        "overall_overlap": _counts_summary(
            tot_ov["tp"], tot_ov["fp"], tot_ov["fn"], tot_ov["unknown"]
        ),
        "per_label_exact": per_label_exact,
        "per_label_overlap": per_label_overlap,
        "person_bootstrap_ci95": bootstrap_ci,
        "per_category_recall": per_category,
        "per_format_exact": per_format,
        "distinct_value_survival": survival_summary,
        "document_leakage": {
            "any_entity": {
                "leaked_docs": doc_any_leakage,
                "total_docs_with_entity": doc_with_any_gold,
                "rate": _safe_ratio(doc_any_leakage, doc_with_any_gold),
            },
            "person": {
                "leaked_docs": doc_person_leakage,
                "total_docs_with_person": doc_with_gold_person,
                "rate": _safe_ratio(doc_person_leakage, doc_with_gold_person),
            },
        },
        "collateral_damage": {
            "non_pii_char_mask_rate": _safe_ratio(non_pii_chars_masked, non_pii_chars_total),
            "non_pii_chars_masked": non_pii_chars_masked,
            "non_pii_chars_total": non_pii_chars_total,
            "non_pii_token_mask_rate": _safe_ratio(non_pii_tokens_masked, non_pii_tokens_total),
            "non_pii_tokens_masked": non_pii_tokens_masked,
            "non_pii_tokens_total": non_pii_tokens_total,
            "distractor_fp_rate": _safe_ratio(distractor_fp, distractor_total),
            "distractor_fp": distractor_fp,
            "distractor_total": distractor_total,
            "distractor_by_kind": {
                k: {"fp": v["fp"], "total": v["total"], "rate": _safe_ratio(v["fp"], v["total"])}
                for k, v in sorted(distractor_by_kind.items())
            },
        },
        "calibration_exact": compute_calibration(calibration_obs_exact),
        "calibration_overlap": compute_calibration(calibration_obs_overlap),
    }


def _quantile(sorted_vals: list[float], q: float) -> float | None:
    if not sorted_vals:
        return None
    pos = q * (len(sorted_vals) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(sorted_vals) - 1)
    return sorted_vals[lo] + (pos - lo) * (sorted_vals[hi] - sorted_vals[lo])


def _world_bootstrap_person(
    world_counts: list[Counter[str]],
    *,
    seed: int = 20261208,
    reps: int = 1000,
) -> dict[str, list[float | None]]:
    if not world_counts:
        return {m: [None, None] for m in ("precision", "recall", "f1", "f5")}
    rng = Random(seed)
    n = len(world_counts)
    samples: dict[str, list[float]] = {m: [] for m in ("precision", "recall", "f1", "f5")}
    for _ in range(reps):
        tp = fp = fn = 0
        for _ in range(n):
            c = world_counts[rng.randrange(n)]
            tp += c["tp"]
            fp += c["fp"]
            fn += c["fn"]
        p = _safe_ratio(tp, tp + fp)
        r = _safe_ratio(tp, tp + fn)
        f1 = f_beta(p, r, 1.0)
        f5 = f_beta(p, r, 5.0)
        if p is not None:
            samples["precision"].append(p)
        if r is not None:
            samples["recall"].append(r)
        if f1 is not None:
            samples["f1"].append(f1)
        if f5 is not None:
            samples["f5"].append(f5)
    out: dict[str, list[float | None]] = {}
    for m, vals in samples.items():
        vals.sort()
        out[m] = [_quantile(vals, 0.025), _quantile(vals, 0.975)]
    return out


def risk_coverage_curve(
    documents: tuple[AnnotatedDocument, ...] | list[AnnotatedDocument],
    predictions: dict[str, tuple[DetectedSpan, ...]],
    *,
    thresholds: tuple[float, ...] = (0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95),
    temperature: float = 1.0,
    allowed_labels: tuple[str, ...] = ENTITY_LABELS,
) -> list[dict[str, float | int | None]]:
    """Evaluate precision, recall, F1, F5, survival, leakage and collateral damage across thresholds."""
    rows: list[dict[str, float | int | None]] = []
    for tau in thresholds:
        res = evaluate_predictions(
            documents,
            predictions,
            threshold=tau,
            temperature=temperature,
            allowed_labels=allowed_labels,
            bootstrap_reps=50,
        )
        person = res["per_label_exact"]["PERSON"]
        overall = res["overall_exact"]
        surv = res["distinct_value_survival"]["PERSON"]
        leak = res["document_leakage"]["person"]
        coll = res["collateral_damage"]
        # Selective-prediction view: fraction of gold/predicted docs auto-cleared at threshold tau
        rows.append({
            "threshold": tau,
            "person_precision": person["precision"],
            "person_recall": person["recall"],
            "person_f1": person["f1"],
            "person_f5": person["f5"],
            "overall_f1": overall["f1"],
            "overall_f5": overall["f5"],
            "person_distinct_survival": surv["rate"],
            "person_doc_leakage": leak["rate"],
            "non_pii_token_mask_rate": coll["non_pii_token_mask_rate"],
            "distractor_fp_rate": coll["distractor_fp_rate"],
            "predicted_person_spans": person["predicted"],
        })
    return rows


def select_operating_threshold(
    documents: tuple[AnnotatedDocument, ...] | list[AnnotatedDocument],
    predictions: dict[str, tuple[DetectedSpan, ...]],
    *,
    temperature: float = 1.0,
    min_precision: float = 0.85,
    max_collateral_token_rate: float = 0.02,
    allowed_labels: tuple[str, ...] = ENTITY_LABELS,
) -> dict[str, object]:
    """Choose threshold on dev/calibration split maximizing PERSON F5 subject to precision guard."""
    grid = tuple(round(0.05 * i, 2) for i in range(2, 20))  # 0.10 .. 0.95
    curve = risk_coverage_curve(
        documents, predictions, thresholds=grid, temperature=temperature, allowed_labels=allowed_labels
    )
    feasible = [
        row
        for row in curve
        if (row["person_precision"] or 0.0) >= min_precision
        and (row["non_pii_token_mask_rate"] or 0.0) <= max_collateral_token_rate
    ]
    pool = feasible if feasible else curve
    best = max(
        pool,
        key=lambda row: (
            row["person_f5"] if row["person_f5"] is not None else -1.0,
            row["person_f1"] if row["person_f1"] is not None else -1.0,
            row["person_precision"] if row["person_precision"] is not None else -1.0,
        ),
    )
    return {
        "selected_threshold": best["threshold"],
        "met_precision_guard": bool(feasible),
        "dev_metrics": best,
        "curve": curve,
    }


def matched_operating_point(
    curve: list[dict[str, float | int | None]],
    *,
    target_metric: str,
    target_value: float,
) -> dict[str, float | int | None] | None:
    """Return the curve point closest to a matched precision or recall operating point."""
    valid = [row for row in curve if row.get(target_metric) is not None]
    if not valid:
        return None
    return min(valid, key=lambda row: abs(float(row[target_metric]) - target_value))
