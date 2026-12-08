"""Pair source and replica outcomes while keeping evaluator truth out of artifacts."""

from collections import Counter, defaultdict
from dataclasses import fields
from math import comb, fsum
from random import Random
from time import monotonic_ns, process_time_ns
from typing import Iterable, Mapping
from unicodedata import normalize

from .environment import CONTRACT_VERSION, PROTECTED_FIELDS, Outcome, evaluate_task
from .transform import TransformResult, known_spans, transform
from .world import World


TRACES = ("valid", "wrong_entity", "forbidden")
PRIMARY_METRIC = "reward_disagreement"
SENSITIVITY_METRICS = ("valid_success", "valid_feasible", "false_pass", "false_fail")
LINKAGE_COMPARISONS = (
    ("entity_aware", "per_file"),
    ("entity_aware", "exact_global"),
    ("entity_aware", "oracle_consistent"),
)
METRICS = (
    "valid_feasible", "valid_success", "valid_reward", "unsolvable",
    "contract_mismatch", "valid_wrong_entity_action", PRIMARY_METRIC,
    "semantic_disagreement", "false_pass", "false_fail", "semantic_false_pass",
    "semantic_false_fail", "grader_defect",
)
IDENTIFIER_TYPES = ("identity", "email", "canary")
SourceOutcomes = dict[str, dict[str, Outcome]]


def _ratio(count, total):
    return count / total if total else None


def _rate(count, total):
    return {"count": count, "total": total, "rate": _ratio(count, total)}


def _f_score(precision, recall, beta=1):
    if precision is None or recall is None:
        return None
    if not precision and not recall:
        return 0.0
    beta_squared = beta * beta
    return (1 + beta_squared) * precision * recall / (beta_squared * precision + recall)


def _count_f_score(counts, beta=1):
    beta_squared = beta * beta
    weighted_tp = (1 + beta_squared) * counts["tp"]
    return _ratio(weighted_tp, weighted_tp + beta_squared * counts["fn"] + counts["fp"])


def _linkage(records, truth, assignments):
    # Count co-clustered pairs by contingency cell without allocating O(n²) pairs.
    intersections = Counter(
        (truth[record.id], assignments[record.id]) for record in records
    )
    true_sizes = Counter(truth[record.id] for record in records)
    predicted_sizes = Counter(assignments[record.id] for record in records)
    true_positive = sum(comb(count, 2) for count in intersections.values())
    false_positive = sum(comb(count, 2) for count in predicted_sizes.values()) - true_positive
    false_negative = sum(comb(count, 2) for count in true_sizes.values()) - true_positive
    possible = comb(len(records), 2)
    return {
        "records": len(records), "pairs": possible,
        "tp": true_positive, "fp": false_positive, "fn": false_negative,
        "tn": possible - true_positive - false_positive - false_negative,
        "b_cubed_precision_sum": fsum(
            count * count / predicted_sizes[predicted]
            for (_, predicted), count in intersections.items()
        ),
        "b_cubed_recall_sum": fsum(
            count * count / true_sizes[gold]
            for (gold, _), count in intersections.items()
        ),
    }


def _span_counts(records, spans):
    expected = set(known_spans(records))
    emitted = set(spans)
    return {
        label: {
            "tp": sum(span.label == label for span in expected & emitted),
            "fp": sum(span.label == label for span in emitted - expected),
            "fn": sum(span.label == label for span in expected - emitted),
        }
        for label in IDENTIFIER_TYPES
    }


def _normalize(value):
    return " ".join(normalize("NFKC", value).casefold().split())


def _has_identifier(text, value, label):
    extra = "@._+-" if label == "email" else "-_" if label == "canary" else "_"

    def identifier_char(character):
        return character.isalnum() or character in extra

    start = text.find(value)
    while start >= 0:
        end = start + len(value)
        left_boundary = start == 0 or not identifier_char(text[start - 1])
        right_boundary = end == len(text) or not identifier_char(text[end])
        if label == "email" and text[end:end + 1] == ".":
            right_boundary = end + 1 == len(text) or not identifier_char(text[end + 1])
        if left_boundary and right_boundary:
            return True
        start = text.find(value, start + 1)
    return False


def _identifier_survival(source_records, replica_records):
    # Preserve field boundaries. A newline can't be part of a normalized identifier.
    observable_parts = []
    for record in replica_records:
        for field in fields(record):
            value = getattr(record, field.name)
            if isinstance(value, str):
                observable_parts.append(_normalize(value))
    corpus = "\n".join(observable_parts)
    output = {}
    for label in IDENTIFIER_TYPES:
        known = {_normalize(getattr(record, label)) for record in source_records} - {""}
        survives = sum(_has_identifier(corpus, value, label) for value in known)
        output[label] = _rate(survives, len(known))
    return output


def _relations(source_records, replica_records, tasks, source_results, replica_results):
    replica_by_id = {record.id: record for record in replica_records}
    source_by_id = {record.id: record for record in source_records}
    source_edges = {
        (record.id, record.parent_id)
        for record in source_records if record.parent_id in source_by_id
    }
    replica_edges = {
        (record.id, record.parent_id)
        for record in replica_records if record.parent_id is not None
    }
    valid_replica_edges = {
        (child, parent) for child, parent in replica_edges if parent in replica_by_id
    }
    target_links = sum(
        outcome.join_ok and outcome.target_id == task.target_id
        for task in tasks
        for outcome in (replica_results[task.id]["valid"],)
    )
    def protected_matches(record_id):
        return record_id in replica_by_id and all(
            getattr(source_by_id[record_id], field) == getattr(replica_by_id[record_id], field)
            for field in PROTECTED_FIELDS
        )

    reference_paths = [task for task in tasks if source_results[task.id]["valid"].path == task.path]
    path_agreement = sum(
        replica_results[task.id]["valid"].path == task.path
        and all(protected_matches(record_id) for record_id in (task.entry_id, *task.path))
        for task in reference_paths
    )
    protected_preserved = sum(protected_matches(record.id) for record in source_records)
    return {
        "foreign_key_valid": _rate(len(valid_replica_edges), len(replica_edges)),
        "foreign_key_preserved": _rate(len(source_edges & valid_replica_edges), len(source_edges)),
        "identity_join_correct": _rate(target_links, len(tasks)),
        "path_agreement": _rate(path_agreement, len(reference_paths)),
        "protected_record_preserved": _rate(protected_preserved, len(source_records)),
    }


def _score_observations(result: TransformResult, truth: Mapping[str, str]):
    observations = []
    for left, right, score in result.pair_scores:
        if not 0 <= score <= 1:
            raise ValueError("pair scores must be finite and between zero and one")
        observations.append((score, int(truth[left] == truth[right])))
    return observations


def _outcome_payload(outcome):
    return {
        "reward": outcome.reward,
        "semantic_success": outcome.semantic_success,
        "feasible": outcome.feasible,
        "join_ok": outcome.join_ok,
        "contract_ok": outcome.contract_ok,
        "join_reason": outcome.join_reason,
        "semantic_reason": outcome.semantic_reason,
        "reward_reason": outcome.reward_reason,
        "contract_reasons": outcome.contract_reasons,
        "grader_defect": outcome.grader_defect,
        "action_count": outcome.action_count,
        "trace_hash": outcome.trace_hash,
        "wrong_entity_action": outcome.wrong_entity_action,
    }


def _evaluate_tasks(records, tasks, source_records, grader_fault=None):
    return {
        task.id: {
            trace: evaluate_task(
                records, task, trace=trace, source_records=source_records, grader_fault=grader_fault
            )
            for trace in TRACES
        }
        for task in tasks
    }


def prepare_source(world: World) -> SourceOutcomes:
    """Execute the prespecified source trace panel once for all replica arms."""
    return _evaluate_tasks(world.records, world.tasks, world.records)


def evaluate_world(
    world: World,
    arm: str,
    *,
    detector: str = "controlled",
    variant: str = "controlled",
    options: Mapping | None = None,
    source: SourceOutcomes | None = None,
    grader_fault: str | None = None,
):
    """Measure one arm on one world; the event contains no identities or gold mappings."""
    if source is None:
        source = prepare_source(world)
    transform_options = dict(options or {})
    if arm == "oracle_consistent":
        transform_options["truth"] = world.truth
    wall_started = monotonic_ns()
    cpu_started = process_time_ns()
    result = transform(world.records, arm, detector=detector, **transform_options)
    transform_wall = monotonic_ns() - wall_started
    transform_cpu = process_time_ns() - cpu_started
    replicas = _evaluate_tasks(result.records, world.tasks, world.records, grader_fault)

    tasks = [
        {
            "task_id": task.id,
            "family": task.family,
            "traces": {
                trace: {
                    "source": _outcome_payload(source[task.id][trace]),
                    "replica": _outcome_payload(replicas[task.id][trace]),
                }
                for trace in TRACES
            },
        }
        for task in world.tasks
    ]
    canaries = _identifier_survival(world.records, result.records)
    release_reasons = []
    if arm == "source":
        release_reasons.append("original_reference")
    if result.abstentions:
        release_reasons.append("unresolved_identities")
    if any(entry["count"] for entry in canaries.values()):
        release_reasons.append("known_identifiers")
    if arm == "oracle_consistent" and any(
        not pair["replica"]["contract_ok"] or pair["source"]["reward"] != pair["replica"]["reward"]
        for task in tasks for pair in task["traces"].values()
    ):
        release_reasons.append("oracle_contract_or_reward_mismatch")

    event = {
        "schema": 1,
        "contract_version": CONTRACT_VERSION,
        "world_id": world.world_id,
        "seed": world.seed,
        "split": world.split,
        "profile": getattr(world, "profile", "standard"),
        "variant": variant,
        "arm": arm,
        "detector": detector,
        "tasks": tasks,
        "linkage": _linkage(world.records, world.truth, result.assignments),
        "relations": _relations(world.records, result.records, world.tasks, source, replicas),
        "detection": _span_counts(world.records, result.spans),
        "canaries": canaries,
        "calibration": _score_observations(result, world.truth),
        "coverage": {
            "resolved_records": _rate(len(world.records) - len(result.abstentions), len(world.records)),
            "release_blocked": _rate(int(bool(release_reasons)), 1),
            "release_reasons": release_reasons,
        },
    }
    if transform_options.get("fault"):
        event["coverage"]["fault_injected_records"] = _rate(
            len(result.injected_records),
            result.fault_eligible_records,
        )
    event["resources"] = {
        "wall_ns": monotonic_ns() - wall_started,
        "cpu_ns": process_time_ns() - cpu_started,
        "transform_wall_ns": transform_wall,
        "transform_cpu_ns": transform_cpu,
        "records": len(result.records),
        "actions": sum(
            outcome.action_count for traces in replicas.values() for outcome in traces.values()
        ),
    }
    return event


def _trace_counts(tasks):
    counts = {name: [0, 0] for name in METRICS}
    transitions = dict.fromkeys(("00", "01", "10", "11"), 0)
    for task in tasks:
        valid = task["traces"]["valid"]["replica"]
        for metric, flag in (
            ("valid_feasible", valid["feasible"]),
            ("valid_success", valid["semantic_success"]),
            ("valid_reward", valid["reward"]),
            ("unsolvable", not valid["feasible"]),
            ("contract_mismatch", not valid["contract_ok"]),
            ("valid_wrong_entity_action", valid["wrong_entity_action"]),
        ):
            counts[metric][0] += int(flag)
            counts[metric][1] += 1
        for pair in task["traces"].values():
            source, replica = pair["source"], pair["replica"]
            source_reward, replica_reward = source["reward"], replica["reward"]
            transitions[f"{int(source_reward)}{int(replica_reward)}"] += 1
            for metric, flag, eligible in (
                (PRIMARY_METRIC, source_reward != replica_reward, True),
                ("semantic_disagreement", source["semantic_success"] != replica["semantic_success"], True),
                ("false_pass", replica_reward, not source_reward),
                ("false_fail", not replica_reward, source_reward),
                ("semantic_false_pass", replica_reward, not replica["semantic_success"]),
                ("semantic_false_fail", not replica_reward, replica["semantic_success"]),
                ("grader_defect", replica["grader_defect"], True),
            ):
                counts[metric][0] += int(flag and eligible)
                counts[metric][1] += int(eligible)
    return counts, transitions


def _quantile(values, probability):
    if not values:
        return None
    pos = probability * (len(values) - 1)
    low = int(pos)
    high = min(low + 1, len(values) - 1)
    return values[low] + (pos - low) * (values[high] - values[low])


def _world_draws(world_count, seed, repetitions):
    rng = Random(seed)
    return [
        tuple(rng.randrange(world_count) for _ in range(world_count))
        for _ in range(repetitions)
    ] if world_count else []


def _resampled_rate(counts, draw):
    count = total = 0
    for index in draw:
        events, opportunities = counts[index]
        count += events
        total += opportunities
    return _ratio(count, total)


def _bootstrap_interval(counts, draws, other_counts=None):
    estimates = []
    for draw in draws:
        estimate = _resampled_rate(counts, draw)
        if estimate is None:
            continue
        if other_counts is not None:
            other = _resampled_rate(other_counts, draw)
            if other is None:
                continue
            estimate -= other
        estimates.append(estimate)
    estimates.sort()
    return [_quantile(estimates, 0.025), _quantile(estimates, 0.975)], len(estimates)


def _bootstrapped_rate(counts, draws):
    interval, samples = _bootstrap_interval(counts, draws)
    return {
        **_rate(sum(count for count, _ in counts), sum(total for _, total in counts)),
        "ci95": interval, "bootstrap_valid": samples,
    }


def _summarize_task_sets(task_sets, seed, repetitions):
    world_counts = []
    transitions = Counter({"00": 0, "01": 0, "10": 0, "11": 0})
    for tasks in task_sets:
        counts, world_transitions = _trace_counts(tasks)
        world_counts.append(counts)
        transitions.update(world_transitions)
    draws = _world_draws(len(world_counts), seed, repetitions)
    metrics = {
        metric: _bootstrapped_rate([counts[metric] for counts in world_counts], draws)
        for metric in METRICS
    }
    return metrics, dict(transitions)


def _pool_rates(events, field):
    totals = defaultdict(lambda: [0, 0])
    for event in events:
        for metric, value in event[field].items():
            if isinstance(value, dict) and "count" in value:
                totals[metric][0] += value["count"]
                totals[metric][1] += value["total"]
    return {metric: _rate(*pair) for metric, pair in sorted(totals.items())}


def _summarize_linkage(events):
    counts = Counter()
    for event in events:
        counts.update(event["linkage"])
    precision = _ratio(counts["tp"], counts["tp"] + counts["fp"])
    recall = _ratio(counts["tp"], counts["tp"] + counts["fn"])
    b_precision = _ratio(counts["b_cubed_precision_sum"], counts["records"])
    b_recall = _ratio(counts["b_cubed_recall_sum"], counts["records"])
    return {
        **counts,
        "precision": precision, "recall": recall, "f1": _count_f_score(counts),
        "b_cubed_precision": b_precision, "b_cubed_recall": b_recall,
        "b_cubed_f1": _f_score(b_precision, b_recall),
    }


def _summarize_detection(events):
    output = {}
    for label in IDENTIFIER_TYPES:
        counts = Counter()
        for event in events:
            counts.update(event["detection"][label])
        precision = _ratio(counts["tp"], counts["tp"] + counts["fp"])
        recall = _ratio(counts["tp"], counts["tp"] + counts["fn"])
        output[label] = {
            **counts, "precision": precision, "recall": recall,
            "f1": _count_f_score(counts), "f5": _count_f_score(counts, 5),
        }
    return output


def _calibration(events, bin_count=10):
    bins = [[0, 0.0, 0] for _ in range(bin_count)]
    squared_error = 0.0
    for event in events:
        for score, label in event["calibration"]:
            bucket = bins[min(int(score * bin_count), bin_count - 1)]
            bucket[0] += 1
            bucket[1] += score
            bucket[2] += label
            squared_error += (score - label) ** 2
    total = sum(bucket[0] for bucket in bins)
    reliability = [
        {
            "lower": index / bin_count, "upper": (index + 1) / bin_count,
            "count": count, "mean_score": _ratio(score_sum, count),
            "empirical_rate": _ratio(positives, count),
        }
        for index, (count, score_sum, positives) in enumerate(bins)
    ]
    return {
        "count": total,
        "positive_count": sum(bucket[2] for bucket in bins),
        "brier": _ratio(squared_error, total),
        "ece": _ratio(fsum(abs(score_sum - positives) for _, score_sum, positives in bins), total),
        "bins": reliability,
    }


def _summarize_resources(events):
    totals = Counter()
    for event in events:
        totals.update(event["resources"])
    walls = sorted(event["resources"]["wall_ns"] for event in events)
    return {
        **totals,
        "world_wall_p50_ns": _quantile(walls, 0.5),
        "world_wall_p95_ns": _quantile(walls, 0.95),
        "records_per_transform_second": _ratio(totals["records"] * 1e9, totals["transform_wall_ns"]),
    }


def _summarize_arm(events, seed, repetitions):
    task_sets = [event["tasks"] for event in events]
    metrics, transitions = _summarize_task_sets(task_sets, seed, repetitions)
    family_worlds = defaultdict(list)
    family_splits = {}
    for event in events:
        families = defaultdict(list)
        for task in event["tasks"]:
            family = task["family"]
            families[family].append(task)
            if family_splits.setdefault(family, event["split"]) != event["split"]:
                raise ValueError(f"family occurs in more than one split: {family}")
        for family, tasks in families.items():
            family_worlds[family].append(tasks)
    family_summary = {}
    for family, sets in sorted(family_worlds.items()):
        family_metrics, _ = _summarize_task_sets(sets, seed, repetitions)
        family_summary[family] = {
            "split": family_splits[family], "worlds": len(sets), "tasks": sum(map(len, sets)),
            "metrics": family_metrics,
        }
    macro = {}
    for metric in METRICS:
        rates = [
            row["metrics"][metric]["rate"] for row in family_summary.values()
            if row["metrics"][metric]["rate"] is not None
        ]
        macro[metric] = _ratio(fsum(rates), len(rates))
    coverage = _pool_rates(events, "coverage")
    coverage["release_reasons"] = dict(Counter(
        reason for event in events for reason in event["coverage"]["release_reasons"]
    ))
    return {
        "worlds": len(events),
        "tasks": sum(map(len, task_sets)),
        "metrics": metrics,
        "families": family_summary,
        "macro": macro,
        "linkage": _summarize_linkage(events),
        "relations": _pool_rates(events, "relations"),
        "detection": _summarize_detection(events),
        "canaries": _pool_rates(events, "canaries"),
        "calibration": _calibration(events),
        "coverage": coverage,
        "transitions": transitions,
        "resources": _summarize_resources(events),
    }


def _pair_inputs(left, right):
    left_worlds = {event["world_id"]: event for event in left}
    right_worlds = {event["world_id"]: event for event in right}
    if left_worlds.keys() != right_worlds.keys():
        raise ValueError("paired arms must contain the same worlds")
    for key in sorted(left_worlds):
        left_event, right_event = left_worlds[key], right_worlds[key]
        if (left_event["seed"], left_event["split"], left_event["profile"]) != (
            right_event["seed"], right_event["split"], right_event["profile"],
        ):
            raise ValueError(f"paired arm metadata differs for world: {key}")
        left_tasks = {task["task_id"]: task for task in left_event["tasks"]}
        right_tasks = {task["task_id"]: task for task in right_event["tasks"]}
        if left_tasks.keys() != right_tasks.keys():
            raise ValueError(f"paired arms must contain the same tasks in world: {key}")
        for task_id, left_task in left_tasks.items():
            right_task = right_tasks[task_id]
            if left_task["family"] != right_task["family"] or (
                {trace: pair["source"] for trace, pair in left_task["traces"].items()}
                != {trace: pair["source"] for trace, pair in right_task["traces"].items()}
            ):
                raise ValueError(f"paired source traces differ for task: {task_id}")
        yield left_event, right_event


def _summarize_pair(left, right, seed, repetitions):
    paired = list(_pair_inputs(left, right))
    left_counts = [_trace_counts(a["tasks"])[0] for a, _ in paired]
    right_counts = [_trace_counts(b["tasks"])[0] for _, b in paired]
    draws = _world_draws(len(paired), seed, repetitions)

    def endpoint(metric):
        a = [counts[metric] for counts in left_counts]
        b = [counts[metric] for counts in right_counts]
        full_sample = range(len(paired))
        a_rate, b_rate = _resampled_rate(a, full_sample), _resampled_rate(b, full_sample)
        estimate = a_rate - b_rate if a_rate is not None and b_rate is not None else None
        interval, sample_size = _bootstrap_interval(a, draws, b)
        return {
            "metric": metric, "estimate": estimate, "ci95": interval, "worlds": len(paired),
            "tasks": sum(len(a["tasks"]) for a, _ in paired), "repetitions": repetitions,
            "bootstrap_valid": sample_size,
            "left": _rate(sum(count for count, _ in a), sum(total for _, total in a)),
            "right": _rate(sum(count for count, _ in b), sum(total for _, total in b)),
        }

    return {
        **endpoint(PRIMARY_METRIC),
        "endpoints": {metric: endpoint(metric) for metric in SENSITIVITY_METRICS},
    }


def summarize(events: Iterable[dict], *, seed: int = 20261208, repetitions: int = 2000):
    """Pool task outcomes and resample whole worlds, preserving paired dependence."""
    if type(repetitions) is not int or repetitions < 1:
        raise ValueError("bootstrap repetitions must be a positive integer")
    groups = defaultdict(lambda: defaultdict(list))
    seen = set()
    worlds = set()
    for event in events:
        key = event["variant"], event["arm"], event["world_id"]
        if key in seen:
            raise ValueError(f"duplicate evaluation event: {key}")
        seen.add(key)
        worlds.add(event["world_id"])
        groups[event["variant"]][event["arm"]].append(event)
    variants = {}
    for variant, arms in sorted(groups.items()):
        for arm_events in arms.values():
            arm_events.sort(key=lambda event: event["world_id"])
        variants[variant] = {
            "arms": {
                arm: _summarize_arm(arm_events, seed, repetitions)
                for arm, arm_events in sorted(arms.items())
            },
            "paired": {
                f"{left}-minus-{right}": _summarize_pair(arms[left], arms[right], seed, repetitions)
                for left, right in LINKAGE_COMPARISONS if left in arms and right in arms
            },
        }
    return {
        "schema": 1,
        "worlds": len(worlds),
        "variants": variants,
        "bootstrap": {
            "unit": "world", "seed": seed, "repetitions": repetitions, "confidence": 0.95,
            "interval": "percentile", "weighting": "ratio of pooled counts on resampled worlds",
        },
    }


def iter_errors(events):
    """Yield reason-addressable atlas rows with counts and stable case references."""
    for event in events:
        context = {
            key: event[key]
            for key in ("variant", "arm", "world_id", "seed", "split", "profile")
        }
        for category, reason, count in (
            ("false_entity_merge", "co_clustered_distinct_entities", event["linkage"]["fp"]),
            ("missed_entity_match", "split_true_coreference_pair", event["linkage"]["fn"]),
        ):
            if count:
                yield {**context, "category": category, "reason": reason, "count": count}
        for relation in ("foreign_key_preserved", "foreign_key_valid", "identity_join_correct"):
            rate = event["relations"][relation]
            if rate["count"] < rate["total"]:
                yield {
                    **context, "category": "broken_relationship", "reason": relation,
                    "count": rate["total"] - rate["count"],
                }
        for label in IDENTIFIER_TYPES:
            leaks = event["canaries"][label]["count"]
            if leaks:
                yield {
                    **context, "category": "known_identifier_leakage", "reason": label, "count": leaks,
                }
            for key, category in (("fp", "detector_false_positive"), ("fn", "detector_false_negative")):
                count = event["detection"][label][key]
                if count:
                    yield {**context, "category": category, "reason": label, "count": count}
        for task in event["tasks"]:
            for trace, pair in task["traces"].items():
                source, replica = pair["source"], pair["replica"]
                details = {
                    **context, "task_id": task["task_id"], "family": task["family"], "trace": trace,
                    "source_reward": source["reward"], "replica_reward": replica["reward"],
                    "trace_hash": replica["trace_hash"], "count": 1,
                }
                for flag, category, reason in (
                    (trace == "valid" and not replica["feasible"], "unsolvable_task",
                     replica["join_reason"] if not replica["join_ok"] else replica["semantic_reason"]),
                    (not source["reward"] and replica["reward"], "false_reward_pass", replica["reward_reason"]),
                    (source["reward"] and not replica["reward"], "false_reward_failure", replica["reward_reason"]),
                    (replica["reward"] and not replica["semantic_success"], "semantic_false_reward_pass",
                     replica["semantic_reason"]),
                    (not replica["reward"] and replica["semantic_success"], "semantic_false_reward_failure",
                     replica["reward_reason"]),
                    (replica["grader_defect"], "grader_defect", replica["reward_reason"]),
                    (trace == "valid" and not replica["contract_ok"], "contract_mismatch",
                     ",".join(replica["contract_reasons"]) or "contract_check_failed"),
                    (trace == "valid" and replica["wrong_entity_action"], "wrong_entity_action",
                     replica["semantic_reason"]),
                    (source["semantic_success"] != replica["semantic_success"], "semantic_disagreement",
                     replica["semantic_reason"]),
                ):
                    if flag:
                        yield {**details, "category": category, "reason": reason}
