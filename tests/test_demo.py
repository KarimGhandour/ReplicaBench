import unittest
from replicabench.demo import SOURCE, evaluate, transform


class FixtureTests(unittest.TestCase):
    def test_source_reference(self):
        self.assertEqual(evaluate("source")["reference_policy_success"], 1)

    def test_inconsistent_replacement_breaks_lookup(self):
        r = evaluate("per_file")
        self.assertEqual(r["reference_policy_success"], 0)
        self.assertFalse(r["source_canary_present"])

    def test_consistent_replacement_preserves_lookup(self):
        r = evaluate("oracle_consistent")
        self.assertEqual(r["reference_policy_success"], 1)
        self.assertFalse(r["source_canary_present"])

    def test_invariants(self):
        for arm in ("source", "per_file", "oracle_consistent"):
            w = transform(SOURCE, arm)
            self.assertEqual((w.account_id, w.requested_seats, w.initial_seats),
                             (SOURCE.account_id, SOURCE.requested_seats, SOURCE.initial_seats))

    def test_unknown_arm(self):
        with self.assertRaises(ValueError):
            transform(SOURCE, "unknown")


if __name__ == "__main__":
    unittest.main()
