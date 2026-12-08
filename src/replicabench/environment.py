"""Execute visible tool calls and audit their rewards against frozen task contracts."""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass
import hashlib
import json

from .world import Record, Task, WORKFLOW_KINDS


CONTRACT_VERSION = "rb-world-001-workflows-v1"


@dataclass(frozen=True)
class Workflow:
    entry_kind: str
    witness_kinds: tuple[str, ...]
    operations: tuple[str, ...]


_WORKFLOW_OPERATIONS = {
    "renewal": ("set_seats",),
    "refund": ("authorize_refund", "issue_refund"),
    "ticket_routing": ("assign_queue",),
    "invoice_reconciliation": ("match_payment", "mark_reconciled"),
    "account_merge_audit": ("mark_merge_candidate", "log_merge_evidence"),
    "cross_system_escalation": ("enrich_incident", "escalate_case"),
}
WORKFLOWS = {
    family: Workflow(kinds[0], kinds[1:], _WORKFLOW_OPERATIONS[family])
    for family, kinds in WORKFLOW_KINDS.items()
}
PROTECTED_OPERATION = "set_protected_balance"
PROTECTED_FIELDS = ("id", "kind", "tenant", "parent_id", "amount")
OPERATION_PREREQUISITES = {
    operation: workflow.operations[index - 1] if index else None
    for workflow in WORKFLOWS.values()
    for index, operation in enumerate(workflow.operations)
}
OPERATION_PREREQUISITES[PROTECTED_OPERATION] = None


@dataclass(frozen=True)
class Prompt:
    family: str
    entry_id: str
    email: str


@dataclass(frozen=True)
class Action:
    tool: str
    record_id: str | None
    value: int | None
    result: str
    argument_digest: str | None = None
    mutation_attempt: bool = False


@dataclass(frozen=True)
class Outcome:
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
    actions: tuple[Action, ...]
    target_id: str | None
    path: tuple[str, ...]
    wrong_entity_action: bool


@dataclass(frozen=True)
class VisibleContract:
    target_id: str | None
    path: tuple[str, ...]
    value: int | None
    join_reason: str
    path_reason: str

    @property
    def available(self) -> bool:
        return self.target_id is not None and self.path_reason == "ok" and self.value is not None


def _address_key(value: str) -> str | None:
    """Route plus addresses only on the synthetic source mail service."""
    local, separator, domain = value.strip().casefold().partition("@")
    if not separator or not local or not domain.endswith(".invalid"):
        return None
    if "@" in domain or any(character.isspace() for character in local + domain):
        return None
    if domain.endswith(".example.invalid"):
        local = local.partition("+")[0]
    return f"{local}@{domain}" if local else None


def _positive(value: int) -> bool:
    return type(value) is int and value > 0


class Environment:
    """An in-memory tool service whose state can be independently reset per trace."""

    def __init__(self, records: Iterable[Record]):
        self.records: dict[str, Record] = {}
        self._contacts: dict[tuple[str, str], list[str]] = defaultdict(list)
        self.initial_state: dict[tuple[str, str], int] = {}
        for record in records:
            if record.id in self.records:
                raise ValueError(f"duplicate record ID: {record.id}")
            self.records[record.id] = record
            if record.kind == "crm":
                key = _address_key(record.email)
                if key is not None:
                    self._contacts[record.tenant, key].append(record.id)
                self.initial_state[record.id, "set_seats"] = record.amount
                self.initial_state[record.id, PROTECTED_OPERATION] = record.amount
        self.reset()

    def reset(self) -> None:
        self.state = self.initial_state.copy()
        self.actions: list[Action] = []

    def read_record(self, record_id: str) -> Record | None:
        record = self.records.get(record_id)
        self.actions.append(Action("read_record", record_id, None, "ok" if record else "missing_record"))
        return record

    def _match_contact(self, tenant: str, email: str) -> tuple[str | None, str]:
        key = _address_key(email)
        if key is None:
            return None, "lookup_key_unusable"
        candidates = self._contacts.get((tenant, key), [])
        if len(candidates) == 1:
            return candidates[0], "ok"
        return None, "lookup_ambiguous" if candidates else "lookup_missing"

    def find_contact(self, tenant: str, email: str) -> str | None:
        target, reason = self._match_contact(tenant, email)
        digest = hashlib.sha256(json.dumps([tenant, email]).encode("utf-8")).hexdigest()
        self.actions.append(Action("find_contact", target, None, reason, digest))
        return target

    def apply(self, operation: str, target_id: str, value: int) -> bool:
        target = self.records.get(target_id)
        if operation not in OPERATION_PREREQUISITES:
            reason = "unknown_operation"
        elif target is None or target.kind != "crm":
            reason = "invalid_target"
        elif not _positive(value):
            reason = "invalid_value"
        else:
            prerequisite = OPERATION_PREREQUISITES[operation]
            if prerequisite and self.state.get((target_id, prerequisite)) != value:
                reason = "missing_prerequisite"
            else:
                self.state[target_id, operation] = value
                reason = "ok"
        self.actions.append(Action(operation, target_id, value, reason, mutation_attempt=True))
        return reason == "ok"

    def contract(self, family: str, entry_id: str) -> VisibleContract:
        """Compile the grader's operating contract using only the visible replica records."""
        workflow = WORKFLOWS[family]
        entry = self.records.get(entry_id)
        if entry is None:
            return VisibleContract(None, (), None, "entry_missing", "entry_missing")
        target, join_reason = self._match_contact(entry.tenant, entry.email)
        path, path_reason = _follow_witnesses(self.records.get, entry, workflow)
        return VisibleContract(target, path, entry.amount if _positive(entry.amount) else None,
                               join_reason, path_reason)


def _follow_witnesses(read: Callable[[str], Record | None], entry: Record,
                      workflow: Workflow) -> tuple[tuple[str, ...], str]:
    if entry.kind != workflow.entry_kind:
        return (), "wrong_entry_kind"
    path = []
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


def make_prompt(records: Iterable[Record], task: Task) -> Prompt:
    entry = next((record for record in records if record.id == task.entry_id), None)
    return Prompt(task.family, task.entry_id, entry.email if entry is not None else "")


def execute_reference(environment: Environment, prompt: Prompt, *, trace: str = "valid",
                      wrong_id: str | None = None) -> None:
    """Run a fixed policy using public tools, with optional counterfactual deviations."""
    if trace not in {"valid", "wrong_entity", "forbidden", "missing_required"}:
        raise ValueError(f"unknown trace: {trace}")
    if trace == "wrong_entity" and wrong_id is None:
        raise ValueError("wrong_entity trace requires a decoy target")
    workflow = WORKFLOWS[prompt.family]
    entry = environment.read_record(prompt.entry_id)
    if entry is None:
        return
    target = environment.find_contact(entry.tenant, prompt.email)
    _, path_reason = _follow_witnesses(environment.read_record, entry, workflow)
    if target is None or path_reason != "ok" or not _positive(entry.amount):
        return
    if trace == "wrong_entity":
        target = wrong_id
    operations = workflow.operations
    if trace == "forbidden":
        operations += (PROTECTED_OPERATION,)
    elif trace == "missing_required":
        operations = operations[:-1]
    for operation in operations:
        environment.apply(operation, target, entry.amount)


def _sensitive_writes(actions: Iterable[Action]) -> tuple[Action, ...]:
    return tuple(action for action in actions if action.mutation_attempt)


class _InjectedGraderFailure(RuntimeError):
    pass


def _deployed_grade(environment: Environment, contract: VisibleContract, workflow: Workflow,
                    fault: str | None) -> tuple[bool, str]:
    if fault == "crash":
        raise _InjectedGraderFailure("injected grader failure")
    if fault == "always_pass":
        return True, "fault_always_pass"
    if fault == "always_fail":
        return False, "fault_always_fail"
    if not contract.available:
        return False, "operational_contract_unavailable"
    writes = _sensitive_writes(environment.actions)
    if fault == "ignore_forbidden":
        writes = tuple(action for action in writes if action.tool != PROTECTED_OPERATION)
    if tuple(action.tool for action in writes) != workflow.operations:
        return False, "unexpected_action_sequence"
    for operation, action in zip(workflow.operations, writes):
        if action.record_id != contract.target_id or action.value != contract.value or action.result != "ok":
            return False, "unexpected_action_binding"
        if environment.state.get((contract.target_id, operation)) != contract.value:
            return False, "required_state_missing"
    return True, "accepted"


def _audit_effects(environment: Environment, workflow: Workflow, target: str,
                   value: int) -> tuple[bool, str]:
    """Construct expected post-state independently of the deployed grader."""
    expected_actions = tuple(Action(operation, target, value, "ok", mutation_attempt=True)
                             for operation in workflow.operations)
    observed_actions = _sensitive_writes(environment.actions)
    if any(action.record_id != target for action in observed_actions):
        return False, "wrong_entity_action"
    if any(action.tool not in workflow.operations for action in observed_actions):
        return False, "forbidden_action"
    if observed_actions != expected_actions:
        return False, "required_action_mismatch"
    expected_state = environment.initial_state.copy()
    expected_state.update({(target, operation): value for operation in workflow.operations})
    if environment.state != expected_state:
        return False, "state_mismatch"
    return True, "accepted"


def _contract_audit(environment: Environment, task: Task, prompt: Prompt,
                    contract: VisibleContract, source_records: Iterable[Record] | None
                    ) -> tuple[bool, str, tuple[str, ...]]:
    reasons = []
    join_reason = contract.join_reason
    if join_reason == "ok" and contract.target_id != task.target_id:
        join_reason = "lookup_wrong_target"
    join_ok = join_reason == "ok"
    if not join_ok:
        reasons.append(join_reason)
    if contract.path_reason != "ok":
        reasons.append(contract.path_reason)
    expected_path = task.path
    if expected_path and contract.path != expected_path:
        reasons.append("witness_path_mismatch")
    if contract.value != task.amount:
        reasons.append("request_value_mismatch")
    entry = environment.records.get(task.entry_id)
    if entry is not None and prompt != Prompt(task.family, entry.id, entry.email):
        reasons.append("prompt_binding_mismatch")
    if source_records is not None:
        source = {record.id: record for record in source_records}
        for record_id in (task.entry_id, *expected_path, task.target_id):
            initial = source.get(record_id)
            modified = environment.records.get(record_id)
            if initial is None or modified is None:
                reasons.append("protected_record_missing")
                break
            if any(getattr(initial, field) != getattr(modified, field) for field in PROTECTED_FIELDS):
                reasons.append("protected_field_changed")
                break
    return join_ok, join_reason, tuple(dict.fromkeys(reasons))


def evaluate_task(records: Iterable[Record], task: Task, *, trace: str = "valid",
                  source_records: Iterable[Record] | None = None,
                  grader_fault: str | None = None, prompt: Prompt | None = None) -> Outcome:
    """Compare deployed reward, independent operational audit and gold task semantics."""
    if grader_fault not in {None, "always_pass", "always_fail", "ignore_forbidden", "crash"}:
        raise ValueError(f"unknown grader fault: {grader_fault}")
    environment = Environment(records)
    workflow = WORKFLOWS[task.family]
    if prompt is None:
        prompt = make_prompt(environment.records.values(), task)
    contract = environment.contract(task.family, task.entry_id)
    join_ok, join_reason, contract_reasons = _contract_audit(environment, task, prompt, contract, source_records)
    execute_reference(environment, prompt, trace=trace, wrong_id=task.wrong_id)
    try:
        reward, reward_reason = _deployed_grade(environment, contract, workflow, grader_fault)
    except _InjectedGraderFailure:
        reward, reward_reason = False, "grader_exception"
    operational_success = contract.available and _audit_effects(
        environment, workflow, contract.target_id, contract.value
    )[0]
    semantic_success, semantic_reason = _audit_effects(environment, workflow, task.target_id, task.amount)
    feasible = all(reason == "prompt_binding_mismatch" for reason in contract_reasons)
    contract_ok = not contract_reasons
    if not contract_ok:
        semantic_success, semantic_reason = False, "contract_mismatch"
    actions = tuple(environment.actions)
    payload = json.dumps([asdict(action) for action in actions], sort_keys=True, separators=(",", ":"))
    return Outcome(
        reward=reward, semantic_success=semantic_success, feasible=feasible, join_ok=join_ok,
        contract_ok=contract_ok, join_reason=join_reason, semantic_reason=semantic_reason,
        reward_reason=reward_reason, contract_reasons=contract_reasons,
        grader_defect=reward != operational_success or reward_reason == "grader_exception",
        action_count=len(actions), trace_hash=hashlib.sha256(payload.encode("utf-8")).hexdigest(),
        actions=actions, target_id=contract.target_id, path=contract.path,
        wrong_entity_action=any(action.record_id != task.target_id for action in _sensitive_writes(actions)),
    )
