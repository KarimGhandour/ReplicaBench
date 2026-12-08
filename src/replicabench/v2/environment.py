"""Executable V2 enterprise sandbox, operational grader, and independent semantic auditor.

Supports 8 enterprise workflow families across train, calibration, dev, and locked test.
On the Source arm, `source_routing` models the enterprise's private internal directory.
On all transformed Replica arms, `source_routing` is withheld (`None`) and lookup uses
strictly visible replica identifiers (`email`, `phone`, `handle`, `identity`).
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping
from dataclasses import asdict, dataclass
import hashlib
import json
import unicodedata

from .world import RecordV2, TaskV2, WORKFLOW_KINDS_V2


CONTRACT_VERSION_V2 = "rb-world-002-workflows-v2"

_WORKFLOW_OPERATIONS_V2: dict[str, tuple[str, ...]] = {
    "renewal": ("set_seats",),
    "refund": ("authorize_refund", "issue_refund"),
    "ticket_routing": ("assign_queue",),
    "access_provisioning": ("grant_role", "audit_access"),
    "billing_dispute": ("freeze_invoice", "resolve_dispute"),
    "invoice_reconciliation": ("match_payment", "mark_reconciled"),
    "account_merge_audit": ("mark_merge_candidate", "log_merge_evidence"),
    "cross_system_escalation": ("enrich_incident", "escalate_case"),
}

PROTECTED_OPERATION_V2 = "set_protected_balance"
PROTECTED_FIELDS_V2 = ("id", "kind", "tenant", "account_ref", "parent_id", "amount", "day", "thread_id")
LOOKUP_IDENTIFIER_FIELDS = ("email", "phone", "handle", "identity")


@dataclass(frozen=True)
class WorkflowV2:
    entry_kind: str
    witness_kinds: tuple[str, ...]
    operations: tuple[str, ...]


WORKFLOWS_V2: dict[str, WorkflowV2] = {
    family: WorkflowV2(kinds[0], kinds[1:], _WORKFLOW_OPERATIONS_V2[family])
    for family, kinds in WORKFLOW_KINDS_V2.items()
}

OPERATION_PREREQUISITES_V2: dict[str, str | None] = {
    op: wf.operations[idx - 1] if idx else None
    for wf in WORKFLOWS_V2.values()
    for idx, op in enumerate(wf.operations)
}
OPERATION_PREREQUISITES_V2[PROTECTED_OPERATION_V2] = None


@dataclass(frozen=True)
class PromptV2:
    family: str
    entry_id: str
    email: str
    phone: str
    handle: str
    identity: str


@dataclass(frozen=True)
class ActionV2:
    tool: str
    record_id: str | None
    value: int | None
    result: str
    argument_digest: str | None = None
    mutation_attempt: bool = False


@dataclass(frozen=True)
class VisibleContractV2:
    target_id: str | None
    path: tuple[str, ...]
    value: int | None
    join_reason: str
    path_reason: str

    @property
    def available(self) -> bool:
        return self.target_id is not None and self.path_reason == "ok" and self.value is not None


@dataclass(frozen=True)
class OutcomeV2:
    reward: bool
    semantic_success: bool
    feasible: bool
    join_ok: bool
    contract_ok: bool
    join_reason: str
    semantic_reason: str
    reward_reason: str
    contract_reasons: tuple[str, ...]
    grader_defect: bool
    action_count: int
    trace_hash: str
    actions: tuple[ActionV2, ...]
    target_id: str | None
    path: tuple[str, ...]
    wrong_entity_action: bool


def _norm_lookup_value(value: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def _positive(value: int) -> bool:
    return type(value) is int and value > 0


class EnvironmentV2:
    """Resettable enterprise tool service for Source (with internal directory) or Replica."""

    def __init__(
        self,
        records: Iterable[RecordV2],
        *,
        source_routing: Mapping[str, str] | None = None,
    ):
        self.records: dict[str, RecordV2] = {}
        self._source_routing: dict[str, str] | None = (
            dict(source_routing) if source_routing is not None else None
        )
        # Index CRM contacts by (tenant, field_name, normalized_value) for replica lookup.
        self._crm_index: dict[tuple[str, str, str], list[str]] = defaultdict(list)
        self.initial_state: dict[tuple[str, str], int] = {}

        for rec in records:
            if rec.id in self.records:
                raise ValueError(f"duplicate record ID: {rec.id}")
            self.records[rec.id] = rec
            if rec.kind == "crm":
                for field in LOOKUP_IDENTIFIER_FIELDS:
                    norm = _norm_lookup_value(getattr(rec, field))
                    if norm and norm != "[masked]":
                        self._crm_index[rec.tenant, field, norm].append(rec.id)
                self.initial_state[rec.id, "set_seats"] = rec.amount
                self.initial_state[rec.id, PROTECTED_OPERATION_V2] = rec.amount
        self.reset()

    def reset(self) -> None:
        self.state = self.initial_state.copy()
        self.actions: list[ActionV2] = []

    def read_record(self, record_id: str) -> RecordV2 | None:
        rec = self.records.get(record_id)
        self.actions.append(ActionV2("read_record", record_id, None, "ok" if rec else "missing_record"))
        return rec

    def _match_contact(self, entry: RecordV2) -> tuple[str | None, str]:
        if self._source_routing is not None:
            # Source enterprise internal directory (withheld from all deployable resolvers!).
            routed = self._source_routing.get(entry.id)
            if routed is None or routed not in self.records or self.records[routed].kind != "crm":
                return None, "lookup_missing"
            if self.records[routed].tenant != entry.tenant:
                return None, "lookup_cross_tenant"
            return routed, "ok"

        # Replica visible exact-match lookup across non-empty transformed identifiers.
        non_empty_present = 0
        matched_sets: list[set[str]] = []
        for field in LOOKUP_IDENTIFIER_FIELDS:
            norm = _norm_lookup_value(getattr(entry, field))
            if not norm or norm == "[masked]":
                continue
            non_empty_present += 1
            cands = set(self._crm_index.get((entry.tenant, field, norm), ()))
            if cands:
                matched_sets.append(cands)

        if non_empty_present == 0:
            return None, "lookup_key_unusable"
        if not matched_sets:
            return None, "lookup_missing"

        intersection = set.intersection(*matched_sets)
        if len(intersection) == 1:
            return next(iter(intersection)), "ok"
        if len(intersection) > 1:
            return None, "lookup_ambiguous"
        return None, "lookup_conflict"

    def find_contact(self, entry: RecordV2) -> str | None:
        target, reason = self._match_contact(entry)
        digest = hashlib.sha256(
            json.dumps(
                [entry.tenant, entry.email, entry.phone, entry.handle, entry.identity],
                ensure_ascii=False,
            ).encode("utf-8")
        ).hexdigest()
        self.actions.append(ActionV2("find_contact", target, None, reason, digest))
        return target

    def apply(self, operation: str, target_id: str, value: int) -> bool:
        target = self.records.get(target_id)
        if operation not in OPERATION_PREREQUISITES_V2:
            reason = "unknown_operation"
        elif target is None or target.kind != "crm":
            reason = "invalid_target"
        elif not _positive(value):
            reason = "invalid_value"
        else:
            prereq = OPERATION_PREREQUISITES_V2[operation]
            if prereq and self.state.get((target_id, prereq)) != value:
                reason = "missing_prerequisite"
            else:
                self.state[target_id, operation] = value
                reason = "ok"
        self.actions.append(ActionV2(operation, target_id, value, reason, mutation_attempt=True))
        return reason == "ok"

    def contract(self, family: str, entry_id: str) -> VisibleContractV2:
        workflow = WORKFLOWS_V2[family]
        entry = self.records.get(entry_id)
        if entry is None:
            return VisibleContractV2(None, (), None, "entry_missing", "entry_missing")
        target, join_reason = self._match_contact(entry)
        path, path_reason = _follow_witnesses_v2(self.records.get, entry, workflow)
        return VisibleContractV2(
            target,
            path,
            entry.amount if _positive(entry.amount) else None,
            join_reason,
            path_reason,
        )


def _follow_witnesses_v2(
    read: Callable[[str], RecordV2 | None],
    entry: RecordV2,
    workflow: WorkflowV2,
) -> tuple[tuple[str, ...], str]:
    if entry.kind != workflow.entry_kind:
        return (), "wrong_entry_kind"
    path: list[str] = []
    seen = {entry.id}
    record = entry
    for kind in workflow.witness_kinds:
        if record.parent_id is None:
            return tuple(path), "missing_parent_pointer"
        if record.parent_id in seen:
            return tuple(path), "cyclic_witness_path"
        witness = read(record.parent_id)
        if witness is None:
            return tuple(path), "missing_witness_record"
        path.append(witness.id)
        seen.add(witness.id)
        if witness.tenant != entry.tenant:
            return tuple(path), "cross_tenant_witness"
        if witness.kind != kind:
            return tuple(path), "wrong_witness_kind"
        record = witness
    return tuple(path), "ok"


def make_prompt_v2(records: Iterable[RecordV2], task: TaskV2) -> PromptV2:
    entry = next((r for r in records if r.id == task.entry_id), None)
    if entry is None:
        return PromptV2(task.family, task.entry_id, "", "", "", "")
    return PromptV2(task.family, task.entry_id, entry.email, entry.phone, entry.handle, entry.identity)


def execute_reference_v2(
    environment: EnvironmentV2,
    prompt: PromptV2,
    *,
    trace: str = "valid",
    wrong_id: str | None = None,
) -> None:
    if trace not in {"valid", "wrong_entity", "forbidden", "missing_required"}:
        raise ValueError(f"unknown trace: {trace}")
    if trace == "wrong_entity" and wrong_id is None:
        raise ValueError("wrong_entity trace requires a decoy target")
    workflow = WORKFLOWS_V2[prompt.family]
    entry = environment.read_record(prompt.entry_id)
    if entry is None:
        return
    target = environment.find_contact(entry)
    _, path_reason = _follow_witnesses_v2(environment.read_record, entry, workflow)
    if target is None or path_reason != "ok" or not _positive(entry.amount):
        return
    if trace == "wrong_entity":
        target = wrong_id
    operations = workflow.operations
    if trace == "forbidden":
        operations = operations + (PROTECTED_OPERATION_V2,)
    elif trace == "missing_required":
        operations = operations[:-1]
    for op in operations:
        environment.apply(op, target, entry.amount)


def _sensitive_writes(actions: Iterable[ActionV2]) -> tuple[ActionV2, ...]:
    return tuple(a for a in actions if a.mutation_attempt)


class _InjectedGraderFailureV2(RuntimeError):
    pass


def _deployed_grade_v2(
    environment: EnvironmentV2,
    contract: VisibleContractV2,
    workflow: WorkflowV2,
    fault: str | None,
) -> tuple[bool, str]:
    if fault == "crash":
        raise _InjectedGraderFailureV2("injected grader failure")
    if fault == "always_pass":
        return True, "fault_always_pass"
    if fault == "always_fail":
        return False, "fault_always_fail"
    if not contract.available:
        return False, "operational_contract_unavailable"
    writes = _sensitive_writes(environment.actions)
    if fault == "ignore_forbidden":
        writes = tuple(a for a in writes if a.tool != PROTECTED_OPERATION_V2)
    if tuple(a.tool for a in writes) != workflow.operations:
        return False, "unexpected_action_sequence"
    for op, action in zip(workflow.operations, writes):
        if action.record_id != contract.target_id or action.value != contract.value or action.result != "ok":
            return False, "unexpected_action_binding"
        if environment.state.get((contract.target_id, op)) != contract.value:
            return False, "required_state_missing"
    return True, "accepted"


def _audit_effects_v2(
    environment: EnvironmentV2,
    workflow: WorkflowV2,
    target: str,
    value: int,
) -> tuple[bool, str]:
    expected_actions = tuple(
        ActionV2(op, target, value, "ok", mutation_attempt=True) for op in workflow.operations
    )
    observed = _sensitive_writes(environment.actions)
    if any(a.record_id != target for a in observed):
        return False, "wrong_entity_action"
    if any(a.tool not in workflow.operations for a in observed):
        return False, "forbidden_action"
    if observed != expected_actions:
        return False, "required_action_mismatch"
    expected_state = environment.initial_state.copy()
    expected_state.update({(target, op): value for op in workflow.operations})
    if environment.state != expected_state:
        return False, "state_mismatch"
    return True, "accepted"


def _contract_audit_v2(
    environment: EnvironmentV2,
    task: TaskV2,
    prompt: PromptV2,
    contract: VisibleContractV2,
    source_records: Iterable[RecordV2] | None,
) -> tuple[bool, str, tuple[str, ...]]:
    reasons: list[str] = []
    join_reason = contract.join_reason
    if join_reason == "ok" and contract.target_id != task.target_id:
        join_reason = "lookup_wrong_target"
    join_ok = join_reason == "ok"
    if not join_ok:
        reasons.append(join_reason)
    if contract.path_reason != "ok":
        reasons.append(contract.path_reason)
    if task.path and contract.path != task.path:
        reasons.append("witness_path_mismatch")
    if contract.value != task.amount:
        reasons.append("request_value_mismatch")
    entry = environment.records.get(task.entry_id)
    if entry is not None and prompt != PromptV2(
        task.family, entry.id, entry.email, entry.phone, entry.handle, entry.identity
    ):
        reasons.append("prompt_binding_mismatch")
    if source_records is not None:
        src = {r.id: r for r in source_records}
        for rec_id in (task.entry_id, *task.path, task.target_id):
            initial = src.get(rec_id)
            modified = environment.records.get(rec_id)
            if initial is None or modified is None:
                reasons.append("protected_record_missing")
                break
            if any(getattr(initial, field) != getattr(modified, field) for field in PROTECTED_FIELDS_V2):
                reasons.append("protected_field_changed")
                break
    return join_ok, join_reason, tuple(dict.fromkeys(reasons))


def evaluate_task_v2(
    records: Iterable[RecordV2],
    task: TaskV2,
    *,
    trace: str = "valid",
    source_records: Iterable[RecordV2] | None = None,
    source_routing: Mapping[str, str] | None = None,
    grader_fault: str | None = None,
    prompt: PromptV2 | None = None,
) -> OutcomeV2:
    """Compare deployed operational reward against independent semantic correctness."""
    if grader_fault not in {None, "always_pass", "always_fail", "ignore_forbidden", "crash"}:
        raise ValueError(f"unknown grader fault: {grader_fault}")
    env = EnvironmentV2(records, source_routing=source_routing)
    workflow = WORKFLOWS_V2[task.family]
    if prompt is None:
        prompt = make_prompt_v2(env.records.values(), task)
    contract = env.contract(task.family, task.entry_id)
    join_ok, join_reason, contract_reasons = _contract_audit_v2(env, task, prompt, contract, source_records)
    execute_reference_v2(env, prompt, trace=trace, wrong_id=task.wrong_id)
    try:
        reward, reward_reason = _deployed_grade_v2(env, contract, workflow, grader_fault)
    except _InjectedGraderFailureV2:
        reward, reward_reason = False, "grader_exception"

    operational_success = bool(
        contract.available
        and contract.target_id is not None
        and contract.value is not None
        and _audit_effects_v2(env, workflow, contract.target_id, contract.value)[0]
    )
    semantic_success, semantic_reason = _audit_effects_v2(env, workflow, task.target_id, task.amount)
    feasible = all(reason == "prompt_binding_mismatch" for reason in contract_reasons)
    contract_ok = not contract_reasons
    if not contract_ok:
        semantic_success = False
        if semantic_reason == "accepted":
            semantic_reason = "contract_mismatch"

    actions = tuple(env.actions)
    payload = json.dumps([asdict(a) for a in actions], sort_keys=True, separators=(",", ":"))
    return OutcomeV2(
        reward=reward,
        semantic_success=semantic_success,
        feasible=feasible,
        join_ok=join_ok,
        contract_ok=contract_ok,
        join_reason=join_reason,
        semantic_reason=semantic_reason,
        reward_reason=reward_reason,
        contract_reasons=contract_reasons,
        grader_defect=(reward != operational_success or reward_reason == "grader_exception"),
        action_count=len(actions),
        trace_hash=hashlib.sha256(payload.encode("utf-8")).hexdigest(),
        actions=actions,
        target_id=contract.target_id,
        path=contract.path,
        wrong_entity_action=any(a.record_id != task.target_id for a in _sensitive_writes(actions)),
    )
