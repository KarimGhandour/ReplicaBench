"""Automated leakage-detection and observable-boundary auditing for RB-WORLD-002.

Enforces strict separation between deployable observable inputs and private
evaluator metadata (gold IDs, task targets, source routing journals, generator
labels, seeds, split names, privileged filenames, and protected workflow keys).
"""

from __future__ import annotations

from dataclasses import asdict, fields
import json
import random
from typing import Any, Callable

from .world import ObservableRecord, WorldV2, project_observable


FORBIDDEN_OBSERVABLE_FIELDS = frozenset({
    "truth",
    "gold",
    "gold_id",
    "entity_id",
    "target_id",
    "wrong_id",
    "task_id",
    "tasks",
    "source_routing",
    "routing",
    "parent_id",
    "amount",
    "canary",
    "seed",
    "split",
    "profile",
    "world_id",
    "regime",
    "resolvable",
    "alias_mechanism",
    "record_metadata",
    "filename",
    "file_path",
})

ALLOWED_OBSERVABLE_FIELDS = frozenset({
    "id",
    "kind",
    "tenant",
    "account_ref",
    "identity",
    "email",
    "phone",
    "handle",
    "department",
    "region",
    "day",
    "thread_id",
    "body",
})


class LeakageViolation(AssertionError):
    """Raised when private evaluator metadata leaks into observable resolver inputs."""


def audit_observable_schema() -> None:
    """Verify ObservableRecord exposes only allowlisted deployable fields."""
    actual = {f.name for f in fields(ObservableRecord)}
    forbidden_found = actual & FORBIDDEN_OBSERVABLE_FIELDS
    if forbidden_found:
        raise LeakageViolation(f"ObservableRecord contains forbidden fields: {sorted(forbidden_found)}")
    if actual != ALLOWED_OBSERVABLE_FIELDS:
        raise LeakageViolation(
            f"ObservableRecord schema mismatch: expected {sorted(ALLOWED_OBSERVABLE_FIELDS)}, got {sorted(actual)}"
        )


def audit_world_observable_isolation(world: WorldV2) -> dict[str, Any]:
    """Audit that projected observable records contain zero private evaluator tokens."""
    audit_observable_schema()
    observable = project_observable(world.records)

    if len(observable) != len(world.records):
        raise LeakageViolation("Observable projection altered record count")

    # Verify shuffling broke generation order (non-trivial worlds have > 5 records).
    raw_ids = [r.id for r in world.records]
    obs_ids = [r.id for r in observable]
    if len(raw_ids) > 5 and raw_ids == obs_ids:
        raise LeakageViolation("Observable records were not shuffled away from generation order")

    payload = json.dumps([asdict(r) for r in observable], ensure_ascii=False, sort_keys=True)

    # 1. Zero gold entity IDs.
    for gold_id in set(world.truth.values()):
        if gold_id in payload:
            raise LeakageViolation(f"Gold entity ID leaked into observable payload: {gold_id}")

    # 2. Zero task IDs or world_id strings.
    if world.world_id in payload:
        raise LeakageViolation(f"World ID leaked into observable payload: {world.world_id}")
    for task in world.tasks:
        if task.id in payload:
            raise LeakageViolation(f"Task ID leaked into observable payload: {task.id}")

    # 3. Zero planted canary literals.
    for rec in world.records:
        if rec.canary in payload:
            raise LeakageViolation(f"Canary literal leaked into observable payload: {rec.canary}")

    # 4. Zero split/profile/regime metadata tokens inside structured keys; verify strict opaque hex format.
    key_patterns = {
        "id": "r-",
        "tenant": "tenant-",
        "account_ref": "acct-",
        "thread_id": "thr-",
    }
    for obs in observable:
        row = asdict(obs)
        if set(row) != ALLOWED_OBSERVABLE_FIELDS:
            raise LeakageViolation("Serialized ObservableRecord has unexpected keys")
        for key, expected_prefix in key_patterns.items():
            val = str(row[key])
            if not val:
                continue
            suffix = val[len(expected_prefix) :] if val.startswith(expected_prefix) else ""
            if not (val.startswith(expected_prefix) and len(suffix) == 16 and all(c in "0123456789abcdef" for c in suffix)):
                raise LeakageViolation(f"Opaque key {key}={val!r} violates random 64-bit hex format")
            for forbidden_sub in ("gold-", "task-", f"{world.split}-", f"-{world.seed}-", world.profile):
                if forbidden_sub and forbidden_sub in val:
                    raise LeakageViolation(
                        f"Forbidden token {forbidden_sub!r} found in opaque key {key}={val!r}"
                    )

    # 5. Verify no V1 routing shortcut: task entries must NOT use +case routing tags
    #    and must include non-routable / missing / alias / shared-channel emails.
    by_id = {r.id: r for r in observable}
    crm_emails = {r.email.casefold() for r in observable if r.kind == "crm" and r.email}
    direct_email_matches = 0
    for task in world.tasks:
        entry = by_id[task.entry_id]
        if "+case" in entry.email:
            raise LeakageViolation("V1 +case routing tag shortcut detected in V2 task entry")
        if entry.email and entry.email.casefold() in crm_emails:
            direct_email_matches += 1
    if len(world.tasks) >= 6 and direct_email_matches == len(world.tasks):
        raise LeakageViolation("All task entries have direct CRM email matches; routing shortcut still present")

    return {
        "world_id": world.world_id,
        "observable_records": len(observable),
        "gold_ids_leaked": 0,
        "task_ids_leaked": 0,
        "canaries_leaked": 0,
        "order_shuffled": raw_ids != obs_ids,
        "task_entries_with_direct_crm_email": direct_email_matches,
        "total_tasks": len(world.tasks),
    }


def audit_partition_disjointness(worlds_by_split: dict[str, list[WorldV2]]) -> dict[str, Any]:
    """Verify strict disjointness of seeds, tenants, entities, names, domains, and families."""
    seen_seeds: set[int] = set()
    seen_tenants: set[str] = set()
    seen_accounts: set[str] = set()
    seen_entities: set[str] = set()
    seen_records: set[str] = set()
    seen_tasks: set[str] = set()
    seen_domains: set[str] = set()
    seen_names_by_split: dict[str, set[str]] = {}
    seen_families_by_split: dict[str, set[str]] = {}

    for split, worlds in worlds_by_split.items():
        split_names: set[str] = set()
        split_families: set[str] = set()
        for world in worlds:
            if world.seed in seen_seeds:
                raise LeakageViolation(f"Duplicate seed across splits: {world.seed}")
            seen_seeds.add(world.seed)

            w_tenants = {r.tenant for r in world.records}
            w_accounts = {r.account_ref for r in world.records if r.account_ref}
            w_entities = set(world.truth.values())
            w_records = {r.id for r in world.records}
            w_tasks = {t.id for t in world.tasks}
            w_domains = {
                r.email.split("@", 1)[1].casefold()
                for r in world.records
                if r.kind == "crm" and "@" in r.email
            }

            for label, current, seen in (
                ("tenant", w_tenants, seen_tenants),
                ("account_ref", w_accounts, seen_accounts),
                ("gold entity", w_entities, seen_entities),
                ("record ID", w_records, seen_records),
                ("task ID", w_tasks, seen_tasks),
                ("CRM domain", w_domains, seen_domains),
            ):
                overlap = current & seen
                if overlap:
                    raise LeakageViolation(f"Partition overlap on {label}: {sorted(overlap)[:3]}")
                seen.update(current)

            for r in world.records:
                if r.kind == "crm":
                    split_names.add(r.identity.casefold())
            for t in world.tasks:
                split_families.add(t.family)

        for other_split, other_names in seen_names_by_split.items():
            overlap = split_names & other_names
            if overlap:
                raise LeakageViolation(
                    f"Canonical CRM name overlap between {split} and {other_split}: {sorted(overlap)[:5]}"
                )
        for other_split, other_fams in seen_families_by_split.items():
            overlap = split_families & other_fams
            if overlap:
                raise LeakageViolation(
                    f"Workflow family overlap between {split} and {other_split}: {sorted(overlap)}"
                )
        seen_names_by_split[split] = split_names
        seen_families_by_split[split] = split_families

    return {
        "splits_checked": sorted(worlds_by_split),
        "total_worlds": len(seen_seeds),
        "unique_tenants": len(seen_tenants),
        "unique_accounts": len(seen_accounts),
        "unique_entities": len(seen_entities),
        "unique_records": len(seen_records),
        "unique_tasks": len(seen_tasks),
        "disjoint_ok": True,
    }


def audit_permutation_invariance(
    observable: tuple[ObservableRecord, ...],
    resolver_fn: Callable[[tuple[ObservableRecord, ...]], Any],
    *,
    seed: int = 999,
) -> bool:
    """Verify a resolver produces identical assignments and scores under arbitrary input shuffling."""
    rng = random.Random(seed)
    permuted = list(observable)
    rng.shuffle(permuted)
    res_a = resolver_fn(observable)
    res_b = resolver_fn(tuple(permuted))
    if res_a.assignments != res_b.assignments:
        raise LeakageViolation("Resolver assignments depend on input record order")
    if res_a.abstentions != res_b.abstentions:
        raise LeakageViolation("Resolver abstentions depend on input record order")
    scores_a = {(left, right): round(score, 6) for left, right, score in res_a.pair_scores}
    scores_b = {(left, right): round(score, 6) for left, right, score in res_b.pair_scores}
    if scores_a != scores_b:
        raise LeakageViolation("Resolver pair scores depend on input record order")
    return True
