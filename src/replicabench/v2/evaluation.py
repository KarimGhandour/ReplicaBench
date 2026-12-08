"""Scientific evaluation, PAIEC immutable ledger, subsystem attribution, and world bootstrap."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, fields
import hashlib
import json
from math import comb, fsum
from random import Random
from time import monotonic_ns, process_time_ns
from typing import Any, Iterable
from unicodedata import normalize

from .calibration import (
    AbstentionThreshold,
    TemperatureCalibrator,
    calibration_metrics,
    compute_risk_coverage_curve,
)
from .environment import CONTRACT_VERSION_V2, PROTECTED_FIELDS_V2, OutcomeV2, evaluate_task_v2
from .features import measure_candidate_recall
from .transform import PHI_FIELDS_V2, PairScorerProtocol, TransformResultV2, transform_v2
from .world import RecordV2, WorldV2, project_observable


TRACES_V2 = ("valid", "wrong_entity", "forbidden")
METRICS_V2 = (
    "valid_feasible",
    "valid_success",
    "valid_resolvable_success",
    "valid_unresolvable_safe_abstain",
    "valid_reward",
    "unsolvable",
    "contract_mismatch",
    "valid_wrong_entity_action",
    "valid_resolvable_wrong_entity",
    "valid_unresolvable_wrong_entity",
    "reward_disagreement",
    "semantic_disagreement",
    "false_pass",
    "false_fail",
    "semantic_false_pass",
    "semantic_false_fail",
    "silent_semantic_false_pass_on_valid",
    "grader_defect",
)
PRIMARY_PAIRED_CONTRASTS: tuple[tuple[str, str], ...] = (
    ("L5_relational_neural", "L4_mlp_lexical"),
    ("L5_relational_neural", "L1_heuristic"),
    ("L5_relational_neural", "L2_logreg"),
    ("L5_relational_neural", "L2_logreg_rel"),
    ("L5_relational_neural", "L3_splink"),
    ("L5_relational_neural", "L0_exact"),
    ("L5_relational_neural", "Oracle"),
    ("L4_mlp_lexical", "L1_heuristic"),
    ("L4_mlp_lexical", "L2_logreg"),
    ("L4_mlp_lexical", "L0_exact"),
    ("L2_logreg_rel", "L2_logreg"),
    ("L3_splink", "L1_heuristic"),
)
PAIRED_ENDPOINTS = (
    "valid_success",
    "valid_resolvable_success",
    "valid_wrong_entity_action",
    "reward_disagreement",
    "semantic_disagreement",
    "semantic_false_pass",
    "silent_semantic_false_pass_on_valid",
)


def _ratio(count: float, total: float) -> float | None:
    return count / total if total else None


def _rate(count: int, total: int) -> dict[str, Any]:
    return {"count": count, "total": total, "rate": _ratio(count, total)}


def _f_score(precision: float | None, recall: float | None, beta: float = 1.0) -> float | None:
    if precision is None or recall is None:
        return None
    if not precision and not recall:
        return 0.0
    b2 = beta * beta
    return (1.0 + b2) * precision * recall / (b2 * precision + recall)


def _normalize_scan(value: str) -> str:
    return " ".join(normalize("NFKC", value).casefold().split())


def _has_identifier(corpus: str, value: str, label: str) -> bool:
    extra = "@._+-" if label in ("email", "handle") else "-_+" if label in ("canary", "phone") else "_"

    def is_id_char(ch: str) -> bool:
        return ch.isalnum() or ch in extra

    start = corpus.find(value)
    while start >= 0:
        end = start + len(value)
        left_ok = start == 0 or not is_id_char(corpus[start - 1])
        right_ok = end == len(corpus) or not is_id_char(corpus[end])
        if label == "email" and corpus[end : end + 1] == ".":
            right_ok = end + 1 == len(corpus) or not is_id_char(corpus[end + 1])
        if left_ok and right_ok:
            return True
        start = corpus.find(value, start + 1)
    return False


def _identifier_survival_v2(
    source_records: tuple[RecordV2, ...],
    replica_records: tuple[RecordV2, ...],
) -> dict[str, dict[str, Any]]:
    parts = []
    for rec in replica_records:
        for f in fields(rec):
            val = getattr(rec, f.name)
            if isinstance(val, str):
                parts.append(_normalize_scan(val))
    corpus = "\n".join(parts)
    output = {}
    for label in PHI_FIELDS_V2:
        # Ignore 1-2 character initials (like "M.") in surface substring scans to avoid false alarms
        # on single-letter words; check all full identifiers >= 4 chars.
        known = {
            _normalize_scan(getattr(r, label))
            for r in source_records
            if len(_normalize_scan(getattr(r, label))) >= 4
        }
        survives = sum(_has_identifier(corpus, val, label) for val in known)
        output[label] = _rate(survives, len(known))
    return output


def _linkage_metrics(
    records: tuple[RecordV2, ...],
    truth: dict[str, str],
    assignments: dict[str, str],
) -> dict[str, Any]:
    intersections = Counter((truth[r.id], assignments[r.id]) for r in records)
    true_sizes = Counter(truth[r.id] for r in records)
    pred_sizes = Counter(assignments[r.id] for r in records)
    tp = sum(comb(c, 2) for c in intersections.values())
    fp = sum(comb(c, 2) for c in pred_sizes.values()) - tp
    fn = sum(comb(c, 2) for c in true_sizes.values()) - tp
    possible = comb(len(records), 2)
    return {
        "records": len(records),
        "pairs": possible,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": possible - tp - fp - fn,
        "b_cubed_precision_sum": fsum(
            c * c / pred_sizes[pred] for (_, pred), c in intersections.items()
        ),
        "b_cubed_recall_sum": fsum(
            c * c / true_sizes[gold] for (gold, _), c in intersections.items()
        ),
    }


def _record_level_decisions(
    world: WorldV2,
    result: TransformResultV2,
) -> dict[str, Any]:
    """Count record-level true links, false merges (wrong anchor), and abstentions."""
    crm_by_gold = {world.truth[r.id]: r.id for r in world.records if r.kind == "crm"}
    total_non_crm = 0
    resolved = 0
    correct = 0
    wrong = 0
    abstained = 0
    rc_tuples: list[list[Any]] = []
    for r in world.records:
        if r.kind == "crm":
            continue
        total_non_crm += 1
        true_crm = crm_by_gold.get(world.truth[r.id])
        dec = result.decisions.get(r.id)
        if dec is not None:
            top_correct = bool(dec.top_anchor is not None and dec.top_anchor == true_crm)
            rc_tuples.append([round(dec.top_prob, 6), round(dec.margin, 6), top_correct])
            if dec.abstained:
                abstained += 1
            else:
                resolved += 1
                if dec.assigned_cluster == true_crm:
                    correct += 1
                else:
                    wrong += 1
        else:
            # L0_exact or Oracle (no RecordDecision dict)
            same_as_true = bool(true_crm and result.assignments[r.id] == result.assignments[true_crm])
            # Check if assigned to any WRONG CRM
            wrong_crm = any(
                other.id != true_crm and result.assignments[r.id] == result.assignments[other.id]
                for other in world.records
                if other.kind == "crm"
            )
            if same_as_true:
                resolved += 1
                correct += 1
            elif wrong_crm:
                resolved += 1
                wrong += 1
            else:
                abstained += 1
    return {
        "total_non_crm": total_non_crm,
        "resolved": resolved,
        "correct_anchor": correct,
        "wrong_anchor": wrong,
        "abstained": abstained,
        "rc_tuples": rc_tuples,
    }


def _relations_v2(
    source_records: tuple[RecordV2, ...],
    replica_records: tuple[RecordV2, ...],
    tasks,
    source_results: dict[str, dict[str, OutcomeV2]],
    replica_results: dict[str, dict[str, OutcomeV2]],
) -> dict[str, dict[str, Any]]:
    rep_by_id = {r.id: r for r in replica_records}
    src_by_id = {r.id: r for r in source_records}
    src_edges = {(r.id, r.parent_id) for r in source_records if r.parent_id in src_by_id}
    rep_edges = {(r.id, r.parent_id) for r in replica_records if r.parent_id is not None}
    valid_rep_edges = {(c, p) for c, p in rep_edges if p in rep_by_id}

    target_links = sum(
        replica_results[t.id]["valid"].join_ok and replica_results[t.id]["valid"].target_id == t.target_id
        for t in tasks
    )

    def prot_ok(rec_id: str) -> bool:
        return rec_id in rep_by_id and all(
            getattr(src_by_id[rec_id], f) == getattr(rep_by_id[rec_id], f) for f in PROTECTED_FIELDS_V2
        )

    ref_paths = [t for t in tasks if source_results[t.id]["valid"].path == t.path]
    path_ok = sum(
        replica_results[t.id]["valid"].path == t.path
        and all(prot_ok(rid) for rid in (t.entry_id, *t.path))
        for t in ref_paths
    )
    prot_count = sum(prot_ok(r.id) for r in source_records)
    return {
        "foreign_key_valid": _rate(len(valid_rep_edges), len(rep_edges)),
        "foreign_key_preserved": _rate(len(src_edges & valid_rep_edges), len(src_edges)),
        "identity_join_correct": _rate(target_links, len(tasks)),
        "path_agreement": _rate(path_ok, len(ref_paths)),
        "protected_record_preserved": _rate(prot_count, len(source_records)),
    }


def _outcome_dict(outcome: OutcomeV2) -> dict[str, Any]:
    return {
        "reward": outcome.reward,
        "semantic_success": outcome.semantic_success,
        "feasible": outcome.feasible,
        "join_ok": outcome.join_ok,
        "contract_ok": outcome.contract_ok,
        "join_reason": outcome.join_reason,
        "semantic_reason": outcome.semantic_reason,
        "reward_reason": outcome.reward_reason,
        "contract_reasons": list(outcome.contract_reasons),
        "grader_defect": outcome.grader_defect,
        "action_count": outcome.action_count,
        "trace_hash": outcome.trace_hash,
        "wrong_entity_action": outcome.wrong_entity_action,
    }


def prepare_source_v2(world: WorldV2) -> dict[str, dict[str, OutcomeV2]]:
    """Run the reference trace panel on the Source environment with its private routing journal."""
    return {
        task.id: {
            trace: evaluate_task_v2(
                world.records,
                task,
                trace=trace,
                source_records=world.records,
                source_routing=world.source_routing,
            )
            for trace in TRACES_V2
        }
        for task in world.tasks
    }


def _attribute_task_failure(
    arm: str,
    task,
    valid_outcome: OutcomeV2,
    in_candidates: bool | None,
    decision_abstained: bool | None,
) -> tuple[str, bool, bool]:
    """Identify the primary failing subsystem and whether it caused an incorrect reward."""
    silent_fp = bool(valid_outcome.reward and not valid_outcome.semantic_success)
    incorrect_reward = bool(valid_outcome.reward != valid_outcome.semantic_success)
    if valid_outcome.grader_defect:
        return "grader_defect", True, silent_fp
    if valid_outcome.semantic_success:
        return "none", incorrect_reward, False
    if not task.resolvable:
        if valid_outcome.wrong_entity_action:
            return "unresolvable_unsafe_guess", incorrect_reward, silent_fp
        return "unresolvable_safe_abstention", incorrect_reward, False
    if arm == "L0_exact":
        if valid_outcome.wrong_entity_action:
            return "exact_shared_channel_false_merge", incorrect_reward, silent_fp
        return "exact_matching_alias_break", incorrect_reward, False
    if in_candidates is False:
        return "candidate_blocking_miss", incorrect_reward, False
    if valid_outcome.wrong_entity_action:
        return "pair_scorer_false_merge", incorrect_reward, silent_fp
    if decision_abstained:
        return "abstention_or_false_split", incorrect_reward, False
    return "cluster_join_failure", incorrect_reward, silent_fp


def evaluate_world_v2(
    world: WorldV2,
    arm: str,
    *,
    scorer: PairScorerProtocol | None = None,
    calibrator: TemperatureCalibrator | None = None,
    threshold: AbstentionThreshold | None = None,
    operating_regime: str = "risk_guarded",
    abstain: bool = True,
    enforce_constraints: bool = True,
    train_seed: int | None = None,
    source: dict[str, dict[str, OutcomeV2]] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Evaluate one arm on one V2 world and emit both the world event and PAIEC ledger rows."""
    if source is None:
        source = prepare_source_v2(world)

    wall_start = monotonic_ns()
    cpu_start = process_time_ns()
    result = transform_v2(
        world.records,
        arm,
        scorer=scorer,
        calibrator=calibrator,
        threshold=threshold,
        abstain=abstain,
        enforce_constraints=enforce_constraints,
        truth=world.truth if arm == "Oracle" else None,
    )
    transform_wall_ns = monotonic_ns() - wall_start
    transform_cpu_ns = process_time_ns() - cpu_start

    # Replica environment ALWAYS runs with source_routing=None!
    replicas = {
        task.id: {
            trace: evaluate_task_v2(
                result.records,
                task,
                trace=trace,
                source_records=world.records,
                source_routing=None,
            )
            for trace in TRACES_V2
        }
        for task in world.tasks
    }

    canaries = _identifier_survival_v2(world.records, result.records)
    release_reasons: list[str] = []
    if arm == "source":
        release_reasons.append("original_reference")
    if result.abstentions:
        release_reasons.append("unresolved_identities")
    if any(entry["count"] for entry in canaries.values()):
        release_reasons.append("known_identifiers")
    if arm == "Oracle" and any(
        not replicas[t.id][tr].contract_ok or source[t.id][tr].reward != replicas[t.id][tr].reward
        for t in world.tasks
        for tr in TRACES_V2
    ):
        release_reasons.append("oracle_contract_or_reward_mismatch")

    # Calibration observations (both raw and calibrated, plus sparse-evidence flag).
    cal_raw = [
        [p, int(world.truth[rid] == world.truth[cid]), int(world.record_metadata[rid]["sparse_evidence"])]
        for rid, cid, p in result.pair_probs_raw
    ]
    cal_post = [
        [p, int(world.truth[rid] == world.truth[cid]), int(world.record_metadata[rid]["sparse_evidence"])]
        for rid, cid, p in result.pair_probs_calibrated
    ]
    cand_recall = (
        measure_candidate_recall(result.candidate_pool, world.truth, world.record_metadata)
        if result.candidate_pool is not None
        else None
    )

    # Build per-task payload AND PAIEC-style immutable ledger rows linking every stage.
    obs_by_id = {r.id: r for r in project_observable(world.records)}
    cal_prob_lookup = {(rid, cid): p for rid, cid, p in result.pair_probs_calibrated}
    raw_prob_lookup = {(rid, cid): p for rid, cid, p in result.pair_probs_raw}

    task_rows = []
    paiec_rows: list[dict[str, Any]] = []
    for task in world.tasks:
        valid_rep = replicas[task.id]["valid"]
        valid_src = source[task.id]["valid"]
        traces_payload = {
            tr: {
                "source": _outcome_dict(source[task.id][tr]),
                "replica": _outcome_dict(replicas[task.id][tr]),
            }
            for tr in TRACES_V2
        }
        task_rows.append({
            "task_id": task.id,
            "family": task.family,
            "resolvable": task.resolvable,
            "regime": task.regime,
            "alias_mechanism": task.alias_mechanism,
            "traces": traces_payload,
        })

        obs_rec = obs_by_id[task.entry_id]
        obs_digest = hashlib.sha256(
            json.dumps(asdict(obs_rec), sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        in_cands = (
            (task.target_id in result.candidate_pool.candidates_by_record.get(task.entry_id, ()))
            if result.candidate_pool is not None
            else None
        )
        dec = result.decisions.get(task.entry_id)
        attr, caused_bad_reward, caused_silent_fp = _attribute_task_failure(
            arm,
            task,
            valid_rep,
            in_cands,
            dec.abstained if dec is not None else None,
        )
        entry_meta = world.record_metadata[task.entry_id]
        paiec_rows.append({
            "schema": 2,
            "arm": arm,
            "operating_regime": operating_regime,
            "train_seed": train_seed,
            "world_id": world.world_id,
            "split": world.split,
            "profile": world.profile,
            "task_id": task.id,
            "family": task.family,
            "resolvable": task.resolvable,
            "regime": task.regime,
            "alias_mechanism": task.alias_mechanism,
            "observable_evidence": {
                "record_digest_sha256": obs_digest,
                "kind": obs_rec.kind,
                "has_email": bool(obs_rec.email),
                "has_phone": bool(obs_rec.phone),
                "has_handle": bool(obs_rec.handle),
                "has_account_ref": bool(obs_rec.account_ref),
                "has_thread_id": bool(obs_rec.thread_id),
                "sparse_evidence": entry_meta["sparse_evidence"],
                "shared_channel": entry_meta["shared_channel"],
                "temporal_shifted": entry_meta["temporal_shifted"],
            },
            "pair_prediction": {
                "candidate_count": dec.candidate_count if dec is not None else None,
                "true_anchor_in_candidates": in_cands,
                "top_prob_raw": raw_prob_lookup.get((task.entry_id, dec.top_anchor)) if (dec and dec.top_anchor) else None,
                "top_prob_calibrated": round(dec.top_prob, 6) if dec is not None else None,
                "second_prob_calibrated": round(dec.second_prob, 6) if dec is not None else None,
                "margin": round(dec.margin, 6) if dec is not None else None,
                "true_anchor_prob_calibrated": cal_prob_lookup.get((task.entry_id, task.target_id)),
            },
            "cluster_decision": {
                "abstained": dec.abstained if dec is not None else (valid_rep.join_reason == "lookup_missing"),
                "reason": dec.reason if dec is not None else valid_rep.join_reason,
                "assigned_to_true_anchor": bool(
                    result.assignments[task.entry_id] == result.assignments[task.target_id]
                ),
                "assigned_to_wrong_anchor": valid_rep.wrong_entity_action,
            },
            "transformation_decision": {
                "world_release_blocked": bool(release_reasons),
                "world_release_reasons": release_reasons,
                "world_known_identifier_leaks": sum(v["count"] for v in canaries.values()),
            },
            "agent_execution": {
                "valid_trace_hash": valid_rep.trace_hash,
                "valid_action_count": valid_rep.action_count,
                "join_reason": valid_rep.join_reason,
            },
            "operational_rewards": {
                tr: {
                    "source": source[task.id][tr].reward,
                    "replica": replicas[task.id][tr].reward,
                }
                for tr in TRACES_V2
            },
            "semantic_judgment": {
                "valid_semantic_success": valid_rep.semantic_success,
                "valid_semantic_reason": valid_rep.semantic_reason,
                "valid_wrong_entity_action": valid_rep.wrong_entity_action,
                "valid_operational_reward_parity": (valid_src.reward == valid_rep.reward),
                "valid_semantic_parity": (valid_src.semantic_success == valid_rep.semantic_success),
                "silent_semantic_false_pass": caused_silent_fp,
            },
            "failure_attribution": {
                "subsystem": attr,
                "caused_incorrect_reward": caused_bad_reward,
                "caused_semantic_false_pass": caused_silent_fp,
            },
        })

    rec_decisions = _record_level_decisions(world, result)
    event = {
        "schema": 2,
        "contract_version": CONTRACT_VERSION_V2,
        "world_id": world.world_id,
        "seed": world.seed,
        "split": world.split,
        "profile": world.profile,
        "operating_regime": operating_regime,
        "arm": arm,
        "train_seed": train_seed,
        "tasks": task_rows,
        "linkage": _linkage_metrics(world.records, world.truth, result.assignments),
        "record_decisions": rec_decisions,
        "candidate_recall": cand_recall,
        "relations": _relations_v2(world.records, result.records, world.tasks, source, replicas),
        "canaries": canaries,
        "calibration_raw": cal_raw,
        "calibration_post": cal_post,
        "coverage": {
            "resolved_records": _rate(len(world.records) - len(result.abstentions), len(world.records)),
            "resolved_non_crm": _rate(rec_decisions["resolved"], rec_decisions["total_non_crm"]),
            "release_blocked": _rate(int(bool(release_reasons)), 1),
            "release_reasons": release_reasons,
        },
        "resources": {
            "wall_ns": monotonic_ns() - wall_start,
            "cpu_ns": process_time_ns() - cpu_start,
            "transform_wall_ns": transform_wall_ns,
            "transform_cpu_ns": transform_cpu_ns,
            "records": len(result.records),
            "actions": sum(o.action_count for trs in replicas.values() for o in trs.values()),
        },
    }
    return event, paiec_rows


def _trace_counts_v2(tasks: list[dict[str, Any]]) -> tuple[dict[str, list[int]], dict[str, int]]:
    counts = {name: [0, 0] for name in METRICS_V2}
    transitions = dict.fromkeys(("00", "01", "10", "11"), 0)
    for task in tasks:
        resolvable = bool(task["resolvable"])
        valid_src = task["traces"]["valid"]["source"]
        valid = task["traces"]["valid"]["replica"]
        for metric, flag, eligible in (
            ("valid_feasible", valid["feasible"], True),
            ("valid_success", valid["semantic_success"], True),
            ("valid_resolvable_success", valid["semantic_success"], resolvable),
            ("valid_unresolvable_safe_abstain", not valid["wrong_entity_action"] and not valid["reward"], not resolvable),
            ("valid_reward", valid["reward"], True),
            ("unsolvable", not valid["feasible"], True),
            ("contract_mismatch", not valid["contract_ok"], True),
            ("valid_wrong_entity_action", valid["wrong_entity_action"], True),
            ("valid_resolvable_wrong_entity", valid["wrong_entity_action"], resolvable),
            ("valid_unresolvable_wrong_entity", valid["wrong_entity_action"], not resolvable),
            (
                "silent_semantic_false_pass_on_valid",
                valid_src["reward"] and valid["reward"] and not valid["semantic_success"],
                True,
            ),
        ):
            counts[metric][0] += int(flag and eligible)
            counts[metric][1] += int(eligible)

        for pair in task["traces"].values():
            src, rep = pair["source"], pair["replica"]
            sr, rr = src["reward"], rep["reward"]
            transitions[f"{int(sr)}{int(rr)}"] += 1
            for metric, flag, eligible in (
                ("reward_disagreement", sr != rr, True),
                ("semantic_disagreement", src["semantic_success"] != rep["semantic_success"], True),
                ("false_pass", rr, not sr),
                ("false_fail", not rr, sr),
                ("semantic_false_pass", rr, not rep["semantic_success"]),
                ("semantic_false_fail", not rr, rep["semantic_success"]),
                ("grader_defect", rep["grader_defect"], True),
            ):
                counts[metric][0] += int(flag and eligible)
                counts[metric][1] += int(eligible)
    return counts, transitions


def _quantile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    pos = p * (len(values) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(values) - 1)
    return values[lo] + (pos - lo) * (values[hi] - values[lo])


def _world_draws(n_worlds: int, seed: int, reps: int) -> list[tuple[int, ...]]:
    rng = Random(seed)
    return [tuple(rng.randrange(n_worlds) for _ in range(n_worlds)) for _ in range(reps)] if n_worlds else []


def _resampled_rate(counts: list[list[int]], draw: Iterable[int]) -> float | None:
    c = t = 0
    for i in draw:
        ev, opp = counts[i]
        c += ev
        t += opp
    return _ratio(c, t)


def _bootstrap_interval(
    counts: list[list[int]],
    draws: list[tuple[int, ...]],
    other_counts: list[list[int]] | None = None,
) -> tuple[list[float | None], int]:
    estimates: list[float] = []
    for draw in draws:
        est = _resampled_rate(counts, draw)
        if est is None:
            continue
        if other_counts is not None:
            other = _resampled_rate(other_counts, draw)
            if other is None:
                continue
            est -= other
        estimates.append(est)
    estimates.sort()
    return [_quantile(estimates, 0.025), _quantile(estimates, 0.975)], len(estimates)


def _bootstrapped_rate(counts: list[list[int]], draws: list[tuple[int, ...]]) -> dict[str, Any]:
    ci, valid = _bootstrap_interval(counts, draws)
    return {
        **_rate(sum(c for c, _ in counts), sum(t for _, t in counts)),
        "ci95": ci,
        "bootstrap_valid": valid,
    }


def _summarize_task_sets(task_sets: list[list[dict]], seed: int, reps: int) -> tuple[dict, dict]:
    world_counts = []
    transitions = Counter({"00": 0, "01": 0, "10": 0, "11": 0})
    for tasks in task_sets:
        cnt, tr = _trace_counts_v2(tasks)
        world_counts.append(cnt)
        transitions.update(tr)
    draws = _world_draws(len(world_counts), seed, reps)
    metrics = {m: _bootstrapped_rate([wc[m] for wc in world_counts], draws) for m in METRICS_V2}
    return metrics, dict(transitions)


def _pool_rates(events: list[dict], field: str) -> dict[str, dict[str, Any]]:
    totals: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for ev in events:
        for metric, val in ev[field].items():
            if isinstance(val, dict) and "count" in val:
                totals[metric][0] += val["count"]
                totals[metric][1] += val["total"]
    return {m: _rate(c, t) for m, (c, t) in sorted(totals.items())}


def _summarize_linkage(events: list[dict]) -> dict[str, Any]:
    cnt = Counter()
    for ev in events:
        cnt.update(ev["linkage"])
    p = _ratio(cnt["tp"], cnt["tp"] + cnt["fp"])
    r = _ratio(cnt["tp"], cnt["tp"] + cnt["fn"])
    bp = _ratio(cnt["b_cubed_precision_sum"], cnt["records"])
    br = _ratio(cnt["b_cubed_recall_sum"], cnt["records"])
    return {
        **dict(cnt),
        "precision": p,
        "recall": r,
        "f1": _f_score(p, r),
        "b_cubed_precision": bp,
        "b_cubed_recall": br,
        "b_cubed_f1": _f_score(bp, br),
    }


def _summarize_candidate_recall(events: list[dict]) -> dict[str, Any] | None:
    valid = [ev["candidate_recall"] for ev in events if ev.get("candidate_recall")]
    if not valid:
        return None
    out: dict[str, Any] = {}
    for key in ("all_non_crm", "task_entries_all", "task_entries_resolvable", "task_entries_unresolvable"):
        cov = sum(item[key]["covered"] for item in valid if key in item)
        tot = sum(item[key]["total"] for item in valid if key in item)
        out[key] = {"covered": cov, "total": tot, "recall": _ratio(cov, tot)}
    bp = sum(item["blocking_efficiency"]["blocked_pairs"] for item in valid)
    sp = sum(item["blocking_efficiency"]["same_tenant_pairs"] for item in valid)
    out["blocking_efficiency"] = {
        "blocked_pairs": bp,
        "same_tenant_pairs": sp,
        "pair_reduction": (1.0 - bp / sp) if sp else 0.0,
    }
    return out


def _summarize_calibration(events: list[dict], field: str) -> dict[str, Any]:
    probs = []
    labels = []
    sparse_p = []
    sparse_y = []
    for ev in events:
        for p, y, is_sparse in ev[field]:
            probs.append(p)
            labels.append(y)
            if is_sparse:
                sparse_p.append(p)
                sparse_y.append(y)
    overall = calibration_metrics(probs, labels, bin_count=10)
    sparse = calibration_metrics(sparse_p, sparse_y, bin_count=10)
    return {
        **overall,
        "sparse_stratum": {
            "count": sparse["count"],
            "positive_count": sparse["positive_count"],
            "brier": sparse["brier"],
            "ece": sparse["ece"],
            "nll": sparse["nll"],
        },
    }


def _summarize_record_decisions(events: list[dict]) -> dict[str, Any]:
    tot = sum(ev["record_decisions"]["total_non_crm"] for ev in events)
    res = sum(ev["record_decisions"]["resolved"] for ev in events)
    cor = sum(ev["record_decisions"]["correct_anchor"] for ev in events)
    wrg = sum(ev["record_decisions"]["wrong_anchor"] for ev in events)
    absn = sum(ev["record_decisions"]["abstained"] for ev in events)
    rc_all = [
        (t[0], t[1], bool(t[2]))
        for ev in events
        for t in ev["record_decisions"]["rc_tuples"]
    ]
    return {
        "total_non_crm": tot,
        "resolved": res,
        "correct_anchor": cor,
        "wrong_anchor": wrg,
        "abstained": absn,
        "coverage": _ratio(res, tot),
        "selective_wrong_anchor_risk": _ratio(wrg, res),
        "risk_coverage_curve": compute_risk_coverage_curve(rc_all) if rc_all else None,
    }


def _summarize_resources(events: list[dict]) -> dict[str, Any]:
    totals = Counter()
    for ev in events:
        totals.update(ev["resources"])
    walls = sorted(ev["resources"]["wall_ns"] for ev in events)
    return {
        **dict(totals),
        "world_wall_p50_ns": _quantile(walls, 0.5),
        "world_wall_p95_ns": _quantile(walls, 0.95),
        "records_per_transform_second": _ratio(totals["records"] * 1e9, totals["transform_wall_ns"]),
    }


def summarize_arm_events(events: list[dict], *, seed: int = 20261208, repetitions: int = 2000) -> dict[str, Any]:
    """Summarize one (operating_regime, arm) across worlds with world-level bootstrap."""
    ordered = sorted(events, key=lambda e: e["world_id"])
    task_sets = [ev["tasks"] for ev in ordered]
    metrics, transitions = _summarize_task_sets(task_sets, seed, repetitions)

    # Family breakdown & macro averages
    fam_worlds: dict[str, list[list[dict]]] = defaultdict(list)
    for ev in ordered:
        by_fam: dict[str, list[dict]] = defaultdict(list)
        for t in ev["tasks"]:
            by_fam[t["family"]].append(t)
        for fam, tlist in by_fam.items():
            fam_worlds[fam].append(tlist)
    families = {}
    for fam, tsets in sorted(fam_worlds.items()):
        fm, _ = _summarize_task_sets(tsets, seed, repetitions)
        families[fam] = {"worlds": len(tsets), "tasks": sum(map(len, tsets)), "metrics": fm}

    # Difficulty-regime breakdown (crucial for diagnosing shared channels, temporal drift, thread coref, unresolvable!)
    reg_counts: dict[str, Counter] = defaultdict(Counter)
    for ev in ordered:
        for t in ev["tasks"]:
            reg = t["regime"]
            rep = t["traces"]["valid"]["replica"]
            src = t["traces"]["valid"]["source"]
            reg_counts[reg]["total"] += 1
            reg_counts[reg]["semantic_success"] += int(rep["semantic_success"])
            reg_counts[reg]["wrong_entity"] += int(rep["wrong_entity_action"])
            reg_counts[reg]["operational_reward"] += int(rep["reward"])
            reg_counts[reg]["silent_semantic_false_pass"] += int(
                src["reward"] and rep["reward"] and not rep["semantic_success"]
            )
            reg_counts[reg]["abstained_or_missing"] += int(not rep["reward"] and not rep["wrong_entity_action"])
    regimes = {
        reg: {
            "total": c["total"],
            "semantic_success_rate": _ratio(c["semantic_success"], c["total"]),
            "wrong_entity_rate": _ratio(c["wrong_entity"], c["total"]),
            "operational_reward_rate": _ratio(c["operational_reward"], c["total"]),
            "silent_semantic_false_pass_rate": _ratio(c["silent_semantic_false_pass"], c["total"]),
            "abstained_or_missing_rate": _ratio(c["abstained_or_missing"], c["total"]),
        }
        for reg, c in sorted(reg_counts.items())
    }

    # Quantify reward parity vs semantic correctness gap explicitly!
    total_traces = sum(transitions.values())
    reward_parity = 1.0 - (metrics["reward_disagreement"]["rate"] or 0.0)
    semantic_parity = 1.0 - (metrics["semantic_disagreement"]["rate"] or 0.0)
    parity_gap = reward_parity - semantic_parity

    coverage = _pool_rates(ordered, "coverage")
    coverage["release_reasons"] = dict(
        Counter(r for ev in ordered for r in ev["coverage"]["release_reasons"])
    )

    return {
        "worlds": len(ordered),
        "tasks": sum(map(len, task_sets)),
        "metrics": metrics,
        "reward_vs_semantic_gap": {
            "total_traces": total_traces,
            "operational_reward_parity": reward_parity,
            "semantic_correctness_parity": semantic_parity,
            "reward_minus_semantic_parity_gap": parity_gap,
            "silent_semantic_false_passes_on_valid": metrics["silent_semantic_false_pass_on_valid"],
        },
        "families": families,
        "regimes": regimes,
        "linkage": _summarize_linkage(ordered),
        "record_decisions": _summarize_record_decisions(ordered),
        "candidate_recall": _summarize_candidate_recall(ordered),
        "relations": _pool_rates(ordered, "relations"),
        "canaries": _pool_rates(ordered, "canaries"),
        "calibration_raw": _summarize_calibration(ordered, "calibration_raw"),
        "calibration_post": _summarize_calibration(ordered, "calibration_post"),
        "coverage": coverage,
        "transitions": transitions,
        "resources": _summarize_resources(ordered),
    }


def paired_contrast(
    left_events: list[dict],
    right_events: list[dict],
    *,
    seed: int = 20261208,
    repetitions: int = 2000,
) -> dict[str, Any]:
    """Compute paired world-level bootstrap contrasts across all primary & sensitivity endpoints."""
    left_map = {e["world_id"]: e for e in left_events}
    right_map = {e["world_id"]: e for e in right_events}
    if left_map.keys() != right_map.keys():
        raise ValueError("paired arms must contain the exact same worlds")
    world_ids = sorted(left_map)
    l_counts = [_trace_counts_v2(left_map[w]["tasks"])[0] for w in world_ids]
    r_counts = [_trace_counts_v2(right_map[w]["tasks"])[0] for w in world_ids]
    draws = _world_draws(len(world_ids), seed, repetitions)
    full = range(len(world_ids))

    endpoints = {}
    for metric in PAIRED_ENDPOINTS:
        a = [c[metric] for c in l_counts]
        b = [c[metric] for c in r_counts]
        a_rate, b_rate = _resampled_rate(a, full), _resampled_rate(b, full)
        est = (a_rate - b_rate) if (a_rate is not None and b_rate is not None) else None
        ci, valid = _bootstrap_interval(a, draws, b)
        endpoints[metric] = {
            "metric": metric,
            "estimate": est,
            "ci95": ci,
            "worlds": len(world_ids),
            "tasks": sum(len(left_map[w]["tasks"]) for w in world_ids),
            "repetitions": repetitions,
            "bootstrap_valid": valid,
            "left": _rate(sum(c for c, _ in a), sum(t for _, t in a)),
            "right": _rate(sum(c for c, _ in b), sum(t for _, t in b)),
        }
    return endpoints


def iter_errors_v2(events: list[dict], paiec_rows: list[dict]) -> list[dict[str, Any]]:
    """Build structured error-atlas records linking world-level and task-level failures."""
    errors: list[dict[str, Any]] = []
    for ev in events:
        ctx = {
            "operating_regime": ev["operating_regime"],
            "arm": ev["arm"],
            "train_seed": ev.get("train_seed"),
            "world_id": ev["world_id"],
            "split": ev["split"],
            "profile": ev["profile"],
        }
        if ev["linkage"]["fp"]:
            errors.append({
                **ctx,
                "category": "false_entity_merge",
                "subsystem": "pair_scorer_or_clustering",
                "reason": "co_clustered_distinct_entities",
                "count": ev["linkage"]["fp"],
            })
        if ev["linkage"]["fn"]:
            errors.append({
                **ctx,
                "category": "missed_entity_match",
                "subsystem": "blocking_or_pair_scorer",
                "reason": "split_true_coreference_pair",
                "count": ev["linkage"]["fn"],
            })
        for label in PHI_FIELDS_V2:
            leaks = ev["canaries"][label]["count"]
            if leaks:
                errors.append({
                    **ctx,
                    "category": "known_identifier_leakage",
                    "subsystem": "span_replacement",
                    "reason": label,
                    "count": leaks,
                })

    for row in paiec_rows:
        sub = row["failure_attribution"]["subsystem"]
        if sub == "none":
            continue
        errors.append({
            "operating_regime": row["operating_regime"],
            "arm": row["arm"],
            "train_seed": row["train_seed"],
            "world_id": row["world_id"],
            "split": row["split"],
            "profile": row["profile"],
            "task_id": row["task_id"],
            "family": row["family"],
            "regime": row["regime"],
            "alias_mechanism": row["alias_mechanism"],
            "resolvable": row["resolvable"],
            "category": (
                "semantic_false_reward_pass"
                if row["failure_attribution"]["caused_semantic_false_pass"]
                else sub
            ),
            "subsystem": sub,
            "reason": row["agent_execution"]["join_reason"],
            "source_reward": row["operational_rewards"]["valid"]["source"],
            "replica_reward": row["operational_rewards"]["valid"]["replica"],
            "semantic_success": row["semantic_judgment"]["valid_semantic_success"],
            "wrong_entity_action": row["semantic_judgment"]["valid_wrong_entity_action"],
            "caused_incorrect_reward": row["failure_attribution"]["caused_incorrect_reward"],
            "trace_hash": row["agent_execution"]["valid_trace_hash"],
            "count": 1,
        })
    return errors
