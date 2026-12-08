import copy
from dataclasses import replace
import json
import unittest

from replicabench.environment import CONTRACT_VERSION
from replicabench.evaluation import (
    _calibration,
    _identifier_survival,
    _linkage,
    evaluate_world,
    iter_errors,
    prepare_source,
    summarize,
)
from replicabench.world import generate_world


class EvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.world = generate_world(17, "train", task_count=6)
        cls.source = prepare_source(cls.world)

    def event(self, arm, **options):
        return evaluate_world(self.world, arm, source=self.source, **options)

    def test_mask_breaks_routing_without_breaking_witness_paths(self):
        event = self.event("mask")
        self.assertEqual(event["contract_version"], CONTRACT_VERSION)
        self.assertEqual(event["relations"]["identity_join_correct"]["count"], 0)
        self.assertEqual(event["relations"]["path_agreement"]["rate"], 1)
        self.assertEqual(event["relations"]["foreign_key_preserved"]["rate"], 1)
        self.assertEqual(event["canaries"]["canary"]["count"], 0)
        ledger = json.dumps(event)
        for record in self.world.records:
            self.assertNotIn(record.canary, ledger)
        for identity in set(self.world.truth.values()):
            self.assertNotIn(identity, ledger)

    def test_clean_oracle_preserves_all_reward_classes(self):
        event = self.event("oracle_consistent")
        arm = summarize([event], repetitions=20)["variants"]["controlled"]["arms"]["oracle_consistent"]
        tasks = len(self.world.tasks)
        self.assertEqual(arm["transitions"], {"00": 2 * tasks, "01": 0, "10": 0, "11": tasks})
        self.assertEqual(arm["metrics"]["false_pass"]["total"], 2 * tasks)
        self.assertEqual(arm["metrics"]["false_fail"]["total"], tasks)
        self.assertEqual(arm["metrics"]["reward_disagreement"]["ci95"], [0, 0])
        self.assertEqual(arm["coverage"]["release_blocked"]["count"], 0)

    def test_grader_fault_is_independent_of_structural_damage(self):
        faulty = self.event("oracle_consistent", grader_fault="always_pass")
        errors = list(iter_errors([faulty]))
        tasks = len(self.world.tasks)
        self.assertEqual(sum(row["category"] == "false_reward_pass" for row in errors), 2 * tasks)
        self.assertEqual(sum(row["category"] == "grader_defect" for row in errors), 2 * tasks)
        self.assertFalse(any(row["category"] in {"broken_relationship", "unsolvable_task"} for row in errors))
        self.assertEqual(faulty["relations"]["identity_join_correct"]["rate"], 1)

    def test_injected_merge_can_keep_reward_while_breaking_gold_task(self):
        faulty = self.event("oracle_consistent", options={"fault": "merge", "fault_rate": 1})
        categories = {row["category"] for row in iter_errors([faulty])}
        self.assertGreater(faulty["linkage"]["fp"], 0)
        self.assertEqual(faulty["coverage"]["fault_injected_records"]["rate"], 1)
        self.assertIn("false_entity_merge", categories)
        self.assertIn("semantic_false_reward_pass", categories)
        self.assertNotIn("grader_defect", categories)
        self.assertTrue(any(
            trace["source"]["reward"] and trace["replica"]["reward"] and not trace["replica"]["semantic_success"]
            for task in faulty["tasks"] for trace in (task["traces"]["valid"],)
        ))

    def test_end_to_end_name_errors_do_not_affect_controlled_denominator(self):
        event = self.event("oracle_consistent", detector="end_to_end")
        controlled = self.event("oracle_consistent")
        actual, expected = event["detection"]["identity"], controlled["detection"]["identity"]
        self.assertGreater(actual["fp"], 0)
        self.assertGreater(actual["fn"], 0)
        self.assertEqual(actual["tp"] + actual["fn"], expected["tp"])
        self.assertGreater(event["canaries"]["identity"]["count"], 0)
        self.assertEqual(event["canaries"]["canary"]["count"], 0)

    def test_paired_world_bootstrap_detects_malformed_panels(self):
        main = []
        for seed, task_count in ((17, 3), (31, 6)):
            world = generate_world(seed, "train", task_count=task_count)
            source = prepare_source(world)
            main.extend(evaluate_world(world, arm, source=source) for arm in ("entity_aware", "per_file"))
        summary = summarize(main, seed=701, repetitions=100)
        self.assertEqual(summary, summarize(reversed(main), seed=701, repetitions=100))
        pair = summary["variants"]["controlled"]["paired"]["entity_aware-minus-per_file"]
        self.assertEqual(pair["worlds"], 2)
        self.assertEqual(pair["tasks"], 9)
        self.assertEqual(pair["left"]["total"], 27)
        self.assertAlmostEqual(pair["estimate"], -1 / 3)
        self.assertEqual(pair["ci95"], [pair["estimate"], pair["estimate"]])
        with self.assertRaisesRegex(ValueError, "same worlds"):
            summarize(main[:-1], repetitions=1)
        corrupted = copy.deepcopy(main)
        corrupted[0]["tasks"][0]["traces"]["valid"]["source"]["reward"] = False
        with self.assertRaisesRegex(ValueError, "source traces differ"):
            summarize(corrupted, repetitions=1)
        with self.assertRaisesRegex(ValueError, "duplicate evaluation event"):
            summarize(main + main[:1], repetitions=1)

    def test_linkage_pair_counts_and_bcubed_denominators(self):
        records = self.world.records[:4]
        gold = dict(zip((record.id for record in records), ("a", "a", "b", "b")))
        predicted = dict(zip((record.id for record in records), ("x", "x", "x", "y")))
        metrics = _linkage(records, gold, predicted)
        self.assertEqual((metrics["tp"], metrics["fp"], metrics["fn"], metrics["tn"]), (1, 2, 1, 2))
        self.assertEqual(metrics["pairs"], 6)
        self.assertAlmostEqual(metrics["b_cubed_precision_sum"] / metrics["records"], 2 / 3)
        self.assertAlmostEqual(metrics["b_cubed_recall_sum"] / metrics["records"], 3 / 4)

    def test_email_leak_survives_as_sentence_final_token(self):
        record = replace(self.world.records[0], email="known@example.invalid", body="")
        leaked = replace(record, email="", body="Write to KNOWN@example.invalid.")
        substring = replace(record, email="", body="Try known@example.invalid.example")
        self.assertEqual(_identifier_survival((record,), (leaked,))["email"]["count"], 1)
        self.assertEqual(_identifier_survival((record,), (substring,))["email"]["count"], 0)

    def test_calibration_is_candidate_conditioned_and_handles_empty_bins(self):
        metrics = _calibration([{"calibration": [(0.2, 0), (0.8, 1), (1.0, 1)]}])
        self.assertEqual(metrics["count"], 3)
        self.assertAlmostEqual(metrics["brier"], 0.08 / 3)
        self.assertAlmostEqual(metrics["ece"], 0.4 / 3)
        self.assertIsNone(metrics["bins"][0]["empirical_rate"])
        self.assertIsNone(_calibration([{"calibration": []}])["brier"])


if __name__ == "__main__":
    unittest.main()
