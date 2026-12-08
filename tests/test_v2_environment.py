"""Unit tests for the RB-WORLD-002 executable environment and semantic audit."""

from __future__ import annotations

from dataclasses import replace
import unittest

from replicabench.v2.environment import evaluate_task_v2
from replicabench.v2.world import FAMILIES_V2, generate_world_v2


class V2EnvironmentTests(unittest.TestCase):
    def test_source_execution_with_routing_journal_passes_valid_and_rejects_deviations(self):
        for split, seed in (("train", 1009), ("calibration", 2003), ("dev", 3001), ("test", 4001)):
            world = generate_world_v2(seed, split, task_count=12)
            for task in world.tasks:
                valid = evaluate_task_v2(
                    world.records,
                    task,
                    trace="valid",
                    source_records=world.records,
                    source_routing=world.source_routing,
                )
                wrong = evaluate_task_v2(
                    world.records,
                    task,
                    trace="wrong_entity",
                    source_records=world.records,
                    source_routing=world.source_routing,
                )
                forb = evaluate_task_v2(
                    world.records,
                    task,
                    trace="forbidden",
                    source_records=world.records,
                    source_routing=world.source_routing,
                )
                self.assertTrue(valid.reward)
                self.assertTrue(valid.semantic_success)
                self.assertFalse(valid.wrong_entity_action)
                self.assertFalse(valid.grader_defect)

                self.assertFalse(wrong.reward)
                self.assertFalse(wrong.semantic_success)
                self.assertTrue(wrong.wrong_entity_action)

                self.assertFalse(forb.reward)
                self.assertFalse(forb.semantic_success)
                self.assertEqual(forb.semantic_reason, "forbidden_action")

    def test_false_entity_merge_causes_semantic_false_reward_pass(self):
        world = generate_world_v2(4001, "test", task_count=12)
        task = world.tasks[0]
        by_id = {r.id: r for r in world.records}
        wrong_crm = by_id[task.wrong_id]

        # Simulate a corrupted replica where the resolver falsely merged task.entry_id into wrong_crm!
        corrupted = []
        for r in world.records:
            if r.id == task.entry_id:
                corrupted.append(
                    replace(
                        r,
                        identity=f"Contact {wrong_crm.id}",
                        email=f"contact-{wrong_crm.id}@replica.invalid",
                        phone="",
                        handle="",
                    )
                )
            elif r.kind == "crm":
                corrupted.append(
                    replace(
                        r,
                        identity=f"Contact {r.id}",
                        email=f"contact-{r.id}@replica.invalid",
                        phone=f"+1-555-{r.id[-4:]}",
                        handle=f"@{r.id[-6:]}",
                    )
                )
            else:
                corrupted.append(r)

        outcome = evaluate_task_v2(
            tuple(corrupted),
            task,
            trace="valid",
            source_records=world.records,
            source_routing=None,
        )
        # Operational grader rewards the corrupted replica contract!
        self.assertTrue(outcome.reward)
        # Independent semantic evaluator catches wrong-entity mutation!
        self.assertFalse(outcome.semantic_success)
        self.assertTrue(outcome.wrong_entity_action)
        self.assertFalse(outcome.grader_defect)
        self.assertEqual(outcome.join_reason, "lookup_wrong_target")

    def test_abstained_entry_fails_safely_without_wrong_entity_mutation(self):
        world = generate_world_v2(3001, "dev", task_count=12)
        task = world.tasks[10]  # unresolvable task
        abstained = []
        for r in world.records:
            if r.id == task.entry_id:
                abstained.append(
                    replace(
                        r,
                        identity="Contact abstain-unique",
                        email="abstain-unique@replica.invalid",
                        phone="",
                        handle="",
                    )
                )
            elif r.kind == "crm":
                abstained.append(
                    replace(
                        r,
                        identity=f"Contact {r.id}",
                        email=f"contact-{r.id}@replica.invalid",
                        phone=f"+1-555-{r.id[-4:]}",
                        handle=f"@{r.id[-6:]}",
                    )
                )
            else:
                abstained.append(r)

        outcome = evaluate_task_v2(
            tuple(abstained),
            task,
            trace="valid",
            source_records=world.records,
            source_routing=None,
        )
        self.assertFalse(outcome.reward)
        self.assertFalse(outcome.semantic_success)
        self.assertFalse(outcome.wrong_entity_action)
        self.assertEqual(outcome.join_reason, "lookup_missing")

    def test_all_eight_families_registered(self):
        all_families = {f for fams in FAMILIES_V2.values() for f in fams}
        self.assertEqual(len(all_families), 8)


if __name__ == "__main__":
    unittest.main()
