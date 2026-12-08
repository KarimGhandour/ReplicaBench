from dataclasses import replace
import unittest

from replicabench.transform import ARMS, detect_spans, known_spans, transform
from replicabench.world import Record


def record(record_id, kind, name, email, context="support", evidence="east"):
    canary = f"rbid-{ord(record_id[0]):012x}"
    return Record(
        id=record_id, kind=kind, identity=name, email=email, canary=canary,
        tenant="tenant-1", context=context, parent_id=None, amount=3,
        body=f"Contact: {name}; Sender: {email}; token: {canary}.", evidence=evidence,
    )


class TransformationTests(unittest.TestCase):
    def setUp(self):
        self.crm = record("a", "crm", "Ruby Example", "ruby@one.example.invalid")
        self.homonym = record("b", "crm", "Ruby Example", "other@one.example.invalid", "sales", "west")
        self.exact = record("c", "ticket", "Ruby Example", "ruby@one.example.invalid")
        self.alias = record("d", "email", "R. Example", "ruby+support@one.example.invalid")
        self.by_context = record("e", "chat", "R. Example", "")
        self.unknown = record("f", "chat", "Ruby Example", "", "", "")
        self.records = (self.crm, self.homonym, self.exact, self.alias, self.by_context, self.unknown)
        self.truth = {item.id: "ruby" for item in self.records} | {"b": "other"}

    def test_functional_join_keys_distinguish_baselines(self):
        out = {}
        for arm in ARMS:
            truth = self.truth if arm == "oracle_consistent" else None
            result = transform(self.records, arm, truth=truth)
            out[arm] = {item.id: item.email for item in result.records}
        self.assertEqual(out["source"]["d"], "ruby+support@one.example.invalid")
        self.assertEqual(out["mask"]["a"], "[MASKED]")
        self.assertNotEqual(out["per_file"]["a"], out["per_file"]["c"])
        self.assertEqual(out["exact_global"]["a"], out["exact_global"]["c"])
        self.assertNotEqual(out["exact_global"]["a"], out["exact_global"]["d"])
        for arm in ("entity_aware", "oracle_consistent"):
            self.assertEqual(out[arm]["a"], out[arm]["d"])
            self.assertNotEqual(out[arm]["a"], out[arm]["b"])

    def test_constrained_graph_links_aliases_abstains_on_homonym(self):
        result = transform(self.records, "entity_aware")
        self.assertEqual(result.assignments["a"], result.assignments["e"])
        self.assertNotEqual(result.assignments["a"], result.assignments["f"])
        self.assertEqual(result.abstentions, ("f",))
        self.assertIn(("d", "a", 0.94), result.pair_scores)
        self.assertEqual(result, transform(self.records, "entity_aware"))
        reversed_result = transform(tuple(reversed(self.records)), "entity_aware")
        self.assertEqual(result.assignments, reversed_result.assignments)
        self.assertEqual(result.pair_scores, reversed_result.pair_scores)

    def test_fuzzy_and_constraint_ablations(self):
        competing = replace(self.alias, identity="Ruby Example", context="sales", evidence="west")
        records = (self.crm, self.homonym, competing)
        fuzzy = transform(records, "entity_aware")
        exact = transform(records, "entity_aware", fuzzy=False)
        unguarded = transform(records, "entity_aware", fuzzy=False, constraints=False)
        self.assertEqual(fuzzy.assignments["a"], fuzzy.assignments["d"])
        self.assertEqual(exact.abstentions, ("d",))
        self.assertEqual(unguarded.assignments["b"], unguarded.assignments["d"])

    def test_disabling_abstention_forces_a_candidate_when_available(self):
        result = transform(self.records, "entity_aware", abstain=False)
        self.assertEqual(result.abstentions, ())
        self.assertEqual(result.assignments["a"], result.assignments["f"])

    def test_artifact_detection_scores_annotated_and_unannotated_text(self):
        original = replace(
            self.crm,
            body=f"By {self.crm.identity}; Contact: Finance Operations; From: {self.crm.email}; {self.crm.canary}",
        )
        truth = set(known_spans((original,)))
        predicted = set(detect_spans((original,)))
        self.assertEqual({span.label for span in truth - predicted}, {"identity"})
        self.assertEqual({span.label for span in predicted - truth}, {"identity"})
        controlled = transform((original,), "exact_global").records[0]
        end_to_end = transform((original,), "exact_global", detector="end_to_end").records[0]
        self.assertNotIn(original.identity, controlled.body)
        self.assertIn("Finance Operations", controlled.body)
        self.assertIn(original.identity, end_to_end.body)
        self.assertNotIn("Finance Operations", end_to_end.body)
        for replica in (controlled, end_to_end):
            self.assertNotIn(original.canary, replica.body)
            self.assertNotEqual(original.canary, replica.canary)

    def test_injected_merge_and_split_change_cluster_not_spans_or_protected_fields(self):
        clean = transform(self.records, "oracle_consistent", truth=self.truth)
        for fault in ("split", "merge"):
            damaged = transform(self.records, "oracle_consistent", truth=self.truth, fault=fault, fault_rate=1)
            self.assertEqual(clean.spans, damaged.spans)
            self.assertEqual(damaged.injected_records, ("c", "d", "e", "f"))
            self.assertEqual(damaged.fault_eligible_records, 4)
            self.assertNotEqual(damaged.assignments["a"], damaged.assignments["d"])
            if fault == "merge":
                self.assertEqual(damaged.assignments["b"], damaged.assignments["d"])
            for source, replica in zip(self.records, damaged.records):
                self.assertEqual(
                    (source.id, source.kind, source.tenant, source.parent_id, source.amount, source.evidence),
                    (replica.id, replica.kind, replica.tenant, replica.parent_id, replica.amount, replica.evidence),
                )

    def test_gold_is_rejected_at_the_deployable_api(self):
        with self.assertRaisesRegex(ValueError, "only the oracle"):
            transform(self.records, "entity_aware", truth=self.truth)
        with self.assertRaisesRegex(ValueError, "complete gold"):
            transform(self.records, "oracle_consistent", truth={"a": "ruby"})
        with self.assertRaisesRegex(ValueError, "unique"):
            transform((self.crm, self.crm), "source")

    def test_linker_ignores_protected_relationships_and_blocks_cross_tenant_matches(self):
        altered = replace(self.by_context, parent_id=self.homonym.id, canary=self.homonym.canary)
        another_tenant = replace(self.crm, id="z", tenant="tenant-2")
        result = transform((self.crm, self.homonym, altered, another_tenant), "entity_aware")
        self.assertEqual(result.assignments["a"], result.assignments["e"])
        self.assertNotEqual(result.assignments["a"], result.assignments["z"])
        self.assertNotIn("z", {anchor_id for _, anchor_id, _ in result.pair_scores})


if __name__ == "__main__":
    unittest.main()
