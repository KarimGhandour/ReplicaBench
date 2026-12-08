"""Post-hoc probability calibration, risk-coverage analysis, and constrained clustering.

Fits 1-parameter temperature scaling strictly on the separate calibration split,
selects frozen risk-guarded and coverage-matched abstention thresholds without
touching the locked test set, and enforces cross-tenant and distinct-CRM-anchor
cannot-link constraints.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import math
from typing import Iterable, Sequence

from scipy.optimize import minimize_scalar

from .world import ObservableRecord


_EPS = 1e-6


def clip_prob(p: float) -> float:
    return min(max(float(p), _EPS), 1.0 - _EPS)


def prob_to_logit(p: float) -> float:
    q = clip_prob(p)
    return math.log(q / (1.0 - q))


def sigmoid(z: float) -> float:
    if z >= 0.0:
        e = math.exp(-z)
        return 1.0 / (1.0 + e)
    e = math.exp(z)
    return e / (1.0 + e)


@dataclass(frozen=True)
class TemperatureCalibrator:
    """One-parameter post-hoc temperature scaling calibrator fit on logits."""

    temperature: float
    pre_brier: float
    post_brier: float
    pre_ece: float
    post_ece: float
    pre_nll: float
    post_nll: float
    calibration_pairs: int

    def calibrate_logit(self, logit: float) -> float:
        return sigmoid(logit / self.temperature)

    def calibrate_prob(self, prob: float) -> float:
        return self.calibrate_logit(prob_to_logit(prob))


def calibration_metrics(
    probs: Sequence[float],
    labels: Sequence[int],
    *,
    bin_count: int = 10,
) -> dict:
    """Compute Brier score, ECE, NLL, and denominator-aware reliability bins."""
    n = len(probs)
    if n != len(labels):
        raise ValueError("probs and labels length mismatch")
    if n == 0:
        return {
            "count": 0,
            "positive_count": 0,
            "brier": None,
            "ece": None,
            "nll": None,
            "bins": [],
        }

    bins = [[0, 0.0, 0] for _ in range(bin_count)]
    sq_err = 0.0
    nll_sum = 0.0
    for p_raw, y in zip(probs, labels):
        p = clip_prob(p_raw)
        if not math.isfinite(p):
            raise ValueError("nonfinite probability encountered in calibration_metrics")
        bucket = bins[min(int(p * bin_count), bin_count - 1)]
        bucket[0] += 1
        bucket[1] += p
        bucket[2] += int(y)
        sq_err += (p - y) ** 2
        nll_sum += -(y * math.log(p) + (1 - y) * math.log(1.0 - p))

    reliability = [
        {
            "lower": idx / bin_count,
            "upper": (idx + 1) / bin_count,
            "count": count,
            "mean_score": (score_sum / count) if count else None,
            "empirical_rate": (pos / count) if count else None,
        }
        for idx, (count, score_sum, pos) in enumerate(bins)
    ]
    ece = math.fsum(abs(score_sum - pos) for _, score_sum, pos in bins) / n
    return {
        "count": n,
        "positive_count": sum(b[2] for b in bins),
        "brier": sq_err / n,
        "ece": ece,
        "nll": nll_sum / n,
        "bins": reliability,
    }


def fit_temperature_scaling(
    logits: Sequence[float],
    labels: Sequence[int],
    *,
    bin_count: int = 10,
) -> TemperatureCalibrator:
    """Fit positive scalar temperature T minimizing NLL on unweighted calibration pairs."""
    if not logits or len(logits) != len(labels):
        raise ValueError("calibration logits and labels must be nonempty and equal length")

    pre_probs = [sigmoid(z) for z in logits]
    pre = calibration_metrics(pre_probs, labels, bin_count=bin_count)

    def nll_for_log_t(log_t: float) -> float:
        t = math.exp(log_t)
        total = 0.0
        for z, y in zip(logits, labels):
            p = clip_prob(sigmoid(z / t))
            total += -(y * math.log(p) + (1 - y) * math.log(1.0 - p))
        return total / len(logits)

    res = minimize_scalar(nll_for_log_t, bounds=(-2.5, 3.0), method="bounded")
    best_t = float(math.exp(res.x))
    post_probs = [sigmoid(z / best_t) for z in logits]
    post = calibration_metrics(post_probs, labels, bin_count=bin_count)
    return TemperatureCalibrator(
        temperature=round(best_t, 6),
        pre_brier=pre["brier"],
        post_brier=post["brier"],
        pre_ece=pre["ece"],
        post_ece=post["ece"],
        pre_nll=pre["nll"],
        post_nll=post["nll"],
        calibration_pairs=len(logits),
    )


@dataclass(frozen=True)
class AbstentionThreshold:
    """Frozen operating point for risk-aware abstention."""

    min_prob: float
    min_margin: float
    regime_name: str
    calibration_coverage: float | None = None
    calibration_risk: float | None = None


@dataclass(frozen=True)
class RecordDecision:
    """Per-record entity-resolution decision for PAIEC ledger traceability."""

    record_id: str
    top_anchor: str | None
    top_prob: float
    second_prob: float
    margin: float
    assigned_cluster: str
    abstained: bool
    reason: str
    candidate_count: int


def constrained_cluster(
    observable: tuple[ObservableRecord, ...],
    pair_probs: Iterable[tuple[str, str, float]],
    *,
    threshold: AbstentionThreshold | None = None,
    abstain: bool = True,
    enforce_constraints: bool = True,
) -> tuple[dict[str, str], tuple[str, ...], dict[str, RecordDecision]]:
    """Assign records to CRM-anchored clusters with risk-aware abstention and cannot-link guards.

    Constraints enforced:
    1. Cross-tenant cannot-link (only same-tenant CRM anchors are eligible).
    2. Distinct-CRM-anchor cannot-link (each CRM anchor owns a distinct canonical cluster).
    3. Risk-aware abstention (`top_prob >= min_prob` and `margin >= min_margin`).
    """
    by_id = {r.id: r for r in observable}
    crm_ids = {r.id for r in observable if r.kind == "crm"}
    ranked_by_rec: dict[str, list[tuple[float, str]]] = defaultdict(list)

    for rec_id, anchor_id, prob in pair_probs:
        if rec_id not in by_id or anchor_id not in crm_ids:
            continue
        if enforce_constraints and by_id[rec_id].tenant != by_id[anchor_id].tenant:
            continue
        ranked_by_rec[rec_id].append((float(prob), anchor_id))

    min_p = threshold.min_prob if threshold is not None else 0.50
    min_m = threshold.min_margin if threshold is not None else 0.08

    assignments: dict[str, str] = {}
    abstentions: list[str] = []
    decisions: dict[str, RecordDecision] = {}

    # CRM anchors are pinned to their own distinct clusters (cannot-link between distinct CRMs).
    for cid in sorted(crm_ids):
        assignments[cid] = cid
        decisions[cid] = RecordDecision(
            record_id=cid,
            top_anchor=cid,
            top_prob=1.0,
            second_prob=0.0,
            margin=1.0,
            assigned_cluster=cid,
            abstained=False,
            reason="crm_anchor",
            candidate_count=1,
        )

    for rec_id in sorted(by_id):
        if rec_id in crm_ids:
            continue
        cands = ranked_by_rec.get(rec_id, [])
        cands.sort(key=lambda item: (-item[0], item[1]))
        if not cands:
            abstentions.append(rec_id)
            cluster = f"abstain/{rec_id}"
            assignments[rec_id] = cluster
            decisions[rec_id] = RecordDecision(
                record_id=rec_id,
                top_anchor=None,
                top_prob=0.0,
                second_prob=0.0,
                margin=0.0,
                assigned_cluster=cluster,
                abstained=True,
                reason="no_blocked_candidates",
                candidate_count=0,
            )
            continue

        top_p, top_anchor = cands[0]
        second_p = cands[1][0] if len(cands) >= 2 else 0.0
        margin = round(top_p - second_p, 6)

        if not abstain:
            assignments[rec_id] = top_anchor
            decisions[rec_id] = RecordDecision(
                record_id=rec_id,
                top_anchor=top_anchor,
                top_prob=top_p,
                second_prob=second_p,
                margin=margin,
                assigned_cluster=top_anchor,
                abstained=False,
                reason="forced_top1_no_abstention",
                candidate_count=len(cands),
            )
            continue

        if top_p >= min_p and margin >= min_m:
            assignments[rec_id] = top_anchor
            decisions[rec_id] = RecordDecision(
                record_id=rec_id,
                top_anchor=top_anchor,
                top_prob=top_p,
                second_prob=second_p,
                margin=margin,
                assigned_cluster=top_anchor,
                abstained=False,
                reason="confident_match",
                candidate_count=len(cands),
            )
        else:
            abstentions.append(rec_id)
            cluster = f"abstain/{rec_id}"
            assignments[rec_id] = cluster
            if top_p < min_p and margin < min_m:
                reason = "abstain_low_prob_and_margin"
            elif top_p < min_p:
                reason = "abstain_low_prob"
            else:
                reason = "abstain_ambiguous_margin"
            decisions[rec_id] = RecordDecision(
                record_id=rec_id,
                top_anchor=top_anchor,
                top_prob=top_p,
                second_prob=second_p,
                margin=margin,
                assigned_cluster=cluster,
                abstained=True,
                reason=reason,
                candidate_count=len(cands),
            )

    return assignments, tuple(abstentions), decisions


def compute_risk_coverage_curve(
    record_predictions: Sequence[tuple[float, float, bool]],
    *,
    num_points: int = 21,
) -> dict:
    """Compute selective risk-coverage curve and AURC over non-CRM record decisions.

    Each entry in `record_predictions` is `(top_prob, margin, is_correct_anchor)`.
    Ranks records by conservative confidence `min(top_prob, 0.5 + 0.5 * margin)`.
    """
    n = len(record_predictions)
    if n == 0:
        return {"records": 0, "aurc": None, "points": []}

    # Sort descending by confidence key; deterministic tie-break by correctness=False first (conservative).
    scored = sorted(
        (
            (0.65 * top_p + 0.35 * margin, top_p, margin, correct)
            for top_p, margin, correct in record_predictions
        ),
        key=lambda item: (-item[0], item[3]),
    )

    # Exact AURC by sweeping every prefix 1..n.
    errors = 0
    aurc_sum = 0.0
    for idx, (_, _, _, correct) in enumerate(scored, start=1):
        if not correct:
            errors += 1
        aurc_sum += errors / idx
    aurc = aurc_sum / n

    points = []
    for k in range(1, num_points + 1):
        cov_target = k / num_points
        count = max(1, min(n, round(cov_target * n)))
        prefix = scored[:count]
        wrong = sum(not item[3] for item in prefix)
        points.append({
            "target_coverage": round(cov_target, 4),
            "coverage": count / n,
            "resolved": count,
            "total": n,
            "wrong": wrong,
            "selective_risk": wrong / count,
            "min_score_at_cutoff": round(prefix[-1][0], 6),
        })
    return {"records": n, "aurc": aurc, "points": points}


def select_thresholds_on_calibration(
    cal_record_predictions: Sequence[tuple[float, float, bool]],
    *,
    target_risk: float = 0.02,
    matched_coverages: Sequence[float] = (0.75, 0.85),
) -> dict[str, AbstentionThreshold]:
    """Select and freeze abstention thresholds strictly on the calibration split.

    Returns:
      - `risk_guarded`: highest-coverage `(min_prob, min_margin)` with calibration
        wrong-anchor risk <= `target_risk`.
      - `cov_75`, `cov_85`, etc.: lowest-risk threshold achieving calibration coverage
        closest to each target coverage level.
    """
    n = len(cal_record_predictions)
    if n == 0:
        raise ValueError("calibration predictions must be nonempty")

    prob_grid = [round(0.35 + 0.03 * i, 4) for i in range(22)]  # 0.35 .. 0.98
    margin_grid = [0.0, 0.02, 0.05, 0.08, 0.12, 0.16, 0.20, 0.25, 0.30, 0.40]

    candidates: list[tuple[float, float, float, float]] = []
    for mp in prob_grid:
        for mm in margin_grid:
            resolved = [ok for tp, mg, ok in cal_record_predictions if tp >= mp and mg >= mm]
            cov = len(resolved) / n
            risk = (sum(not ok for ok in resolved) / len(resolved)) if resolved else 0.0
            candidates.append((mp, mm, cov, risk))

    # 1. Risk-guarded operating point: maximize coverage subject to risk <= target_risk.
    #    On exact (coverage, risk) ties, prefer the more conservative higher (min_prob, min_margin).
    feasible = [c for c in candidates if c[2] > 0.0 and c[3] <= target_risk]
    if feasible:
        best_rg = max(feasible, key=lambda c: (c[2], -c[3], c[0], c[1]))
    else:
        nonempty = [c for c in candidates if c[2] >= 0.05] or [c for c in candidates if c[2] > 0.0]
        best_rg = min(nonempty, key=lambda c: (c[3], -c[2], -c[0], -c[1])) if nonempty else (0.95, 0.20, 0.0, 0.0)

    frozen: dict[str, AbstentionThreshold] = {
        "risk_guarded": AbstentionThreshold(
            min_prob=best_rg[0],
            min_margin=best_rg[1],
            regime_name="risk_guarded",
            calibration_coverage=round(best_rg[2], 6),
            calibration_risk=round(best_rg[3], 6),
        )
    }

    # 2. Coverage-matched operating points for apples-to-apples comparison across models.
    for target_cov in matched_coverages:
        tag = f"cov_{int(round(target_cov * 100))}"
        # Prefer points within +/- 0.03 of target_cov minimizing risk, else closest coverage.
        near = [c for c in candidates if abs(c[2] - target_cov) <= 0.03]
        if near:
            best_cm = min(near, key=lambda c: (c[3], abs(c[2] - target_cov)))
        else:
            best_cm = min(candidates, key=lambda c: (abs(c[2] - target_cov), c[3]))
        frozen[tag] = AbstentionThreshold(
            min_prob=best_cm[0],
            min_margin=best_cm[1],
            regime_name=tag,
            calibration_coverage=round(best_cm[2], 6),
            calibration_risk=round(best_cm[3], 6),
        )

    return frozen
