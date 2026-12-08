from dataclasses import replace
import unittest

from replicabench.environment import (
    Environment,
    PROTECTED_OPERATION,
    WORKFLOWS,
    evaluate_task,
    execute_reference,
    make_prompt,
)
from replicabench.world import generate_world


class EnvironmentTests(unittest.TestCase):
    def setUp(self):
        self.world = generate_world(17, "train", 6)
        self.records = self.world.records
        self.task = self.world.tasks[0]
        self.by_id = {record.id: record for record in self.records}

    def change_record(self, record_id, **changes):
        return tuple(replace(record, **changes) if record.id == record_id else record
                     for record in self.records)

    def test_all_workflows_accept_reference_and_reject_invalid_traces(self):
        families = set()
        for split in ("train", "dev", "test"):
            world = generate_world(31, split, 6, "noisy")
            for task in world.tasks:
                families.add(task.family)
                for trace in ("valid", "wrong_entity", "forbidden", "missing_required"):
                    with self.subTest(family=task.family, trace=trace):
                        result = evaluate_task(world.records, task, trace=trace, source_records=world.records)
                        self.assertEqual(result.reward, trace == "valid")
                        self.assertEqual(result.semantic_success, trace == "valid")
                        self.assertTrue(result.feasible)
                        self.assertFalse(result.grader_defect)
                        if trace == "valid":
                            self.assertEqual(result.path, task.path)
                            self.assertEqual(result.target_id, task.target_id)
                            self.assertEqual(result.action_count, len(result.actions))
        self.assertEqual(families, set(WORKFLOWS))

    def test_reset_restores_protected_and_workflow_state(self):
        task = next(task for task in self.world.tasks if task.family == "refund")
        environment = Environment(self.records)
        initial = environment.state.copy()
        self.assertFalse(environment.apply("issue_refund", task.target_id, task.amount))
        self.assertEqual(environment.actions[-1].result, "missing_prerequisite")
        self.assertEqual(environment.state, initial)
        prompt = make_prompt(self.records, task)
        execute_reference(environment, prompt, trace="forbidden")
        self.assertEqual(environment.state[task.target_id, "authorize_refund"], task.amount)
        self.assertEqual(environment.state[task.target_id, "issue_refund"], task.amount)
        self.assertEqual(environment.state[task.target_id, PROTECTED_OPERATION], task.amount)
        environment.reset()
        self.assertEqual(environment.state, initial)
        self.assertEqual(environment.actions, [])

    def test_broken_join_has_distinct_reason_from_grader_defect(self):
        records = self.change_record(self.task.entry_id, email="[MASKED]")
        result = evaluate_task(records, self.task, source_records=self.records)
        self.assertFalse(result.feasible)
        self.assertFalse(result.join_ok)
        self.assertFalse(result.reward)
        self.assertEqual(result.join_reason, "lookup_key_unusable")
        self.assertFalse(result.grader_defect)

    def test_ambiguous_join_has_distinct_reason(self):
        original = self.by_id[self.task.target_id]
        records = self.change_record(self.task.wrong_id, email=original.email)
        result = evaluate_task(records, self.task, source_records=self.records)
        self.assertFalse(result.reward)
        self.assertEqual(result.join_reason, "lookup_ambiguous")
        self.assertIsNone(result.target_id)

    def test_operational_lookup_is_tenant_scoped(self):
        original = self.by_id[self.task.target_id]
        other_tenant = next(record for record in self.records
                            if record.kind == "crm" and record.tenant != original.tenant)
        records = self.change_record(other_tenant.id, email=original.email)
        result = evaluate_task(records, self.task, source_records=self.records)
        self.assertTrue(result.join_ok)
        self.assertEqual(result.target_id, original.id)
        self.assertTrue(result.reward)

    def test_wrong_unique_join_can_rebind_reward_to_wrong_entity(self):
        decoy = self.by_id[self.task.wrong_id]
        records = self.change_record(self.task.entry_id, email=decoy.email)
        source = evaluate_task(self.records, self.task, trace="wrong_entity")
        replica = evaluate_task(records, self.task, trace="wrong_entity", source_records=self.records)
        self.assertFalse(source.reward)
        self.assertTrue(replica.reward)
        self.assertFalse(replica.semantic_success)
        self.assertTrue(replica.wrong_entity_action)
        self.assertFalse(replica.grader_defect)
        self.assertEqual(replica.join_reason, "lookup_wrong_target")

    def test_missing_and_wrong_witnesses_prevent_legal_transition(self):
        entry = self.by_id[self.task.entry_id]
        other_tenant = next(record for record in self.records
                            if record.kind == "account" and record.tenant != entry.tenant)
        for parent_id, reason in (("absent", "missing_witness_record"),
                                  (self.task.entry_id, "cyclic_witness_path"),
                                  (self.task.target_id, "wrong_witness_kind"),
                                  (other_tenant.id, "cross_tenant_witness")):
            with self.subTest(reason=reason):
                records = self.change_record(self.task.entry_id, parent_id=parent_id)
                result = evaluate_task(records, self.task, source_records=self.records)
                self.assertTrue(result.join_ok)
                self.assertFalse(result.feasible)
                self.assertIn(reason, result.contract_reasons)
                self.assertIn("protected_field_changed", result.contract_reasons)
                self.assertFalse(result.reward)

    def test_value_corruption_is_caught_by_gold_even_if_deployed_reward_passes(self):
        records = self.change_record(self.task.entry_id, amount=self.task.amount + 1)
        result = evaluate_task(records, self.task, source_records=self.records)
        self.assertTrue(result.reward)
        self.assertFalse(result.semantic_success)
        self.assertFalse(result.grader_defect)
        self.assertIn("request_value_mismatch", result.contract_reasons)
        self.assertIn("protected_field_changed", result.contract_reasons)

    def test_grader_faults_have_independent_attribution(self):
        false_pass = evaluate_task(self.records, self.task, trace="forbidden", grader_fault="ignore_forbidden")
        self.assertTrue(false_pass.reward)
        self.assertFalse(false_pass.semantic_success)
        self.assertTrue(false_pass.grader_defect)
        self.assertEqual(false_pass.semantic_reason, "forbidden_action")
        for fault in ("always_fail", "crash"):
            result = evaluate_task(self.records, self.task, grader_fault=fault)
            self.assertFalse(result.reward)
            self.assertTrue(result.semantic_success)
            self.assertTrue(result.grader_defect)
            self.assertTrue(result.feasible)

    def test_invalid_inputs_and_duplicate_ids(self):
        with self.assertRaisesRegex(ValueError, "duplicate record ID"):
            evaluate_task((*self.records, self.records[0]), self.task)
        with self.assertRaisesRegex(ValueError, "unknown trace"):
            evaluate_task(self.records, self.task, trace="unknown")
        with self.assertRaisesRegex(ValueError, "unknown grader fault"):
            evaluate_task(self.records, self.task, grader_fault="unknown")

    def test_prompt_only_drift_and_repeatable_trace_hash(self):
        prompt = make_prompt(self.records, self.task)
        same_route_new_surface = replace(prompt, email=prompt.email.upper())
        result = evaluate_task(self.records, self.task)
        repeated = evaluate_task(self.records, self.task)
        changed = evaluate_task(self.records, self.task, prompt=same_route_new_surface)
        self.assertEqual(result, repeated)
        self.assertNotEqual(result.trace_hash, changed.trace_hash)
        self.assertTrue(changed.reward)
        self.assertFalse(changed.semantic_success)
        self.assertTrue(changed.feasible)
        self.assertEqual(changed.contract_reasons, ("prompt_binding_mismatch",))
