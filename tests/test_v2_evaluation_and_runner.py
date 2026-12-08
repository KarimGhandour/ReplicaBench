"""End-to-end smoke, sealing, tampering, PAIEC ledger, and replay tests for RB-WORLD-002."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from replicabench.v2.report import generate_report_v2
from replicabench.v2.runner import (
    load_configuration_v2,
    run_dev_calibration_study,
    run_experiment_v2,
    verify_run_v2,
    write_json,
)

CONFIG_V2 = Path(__file__).resolve().parents[1] / "configs" / "rb-world-002.json"


class V2EvaluationAndRunnerTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        cfg = json.loads(CONFIG_V2.read_text(encoding="utf-8"))
        # Compact smoke configuration exercising every split, 3 seeds, Splink, PyTorch, calibration, and PAIEC ledger.
        cfg["splits"] = {
            "train": cfg["splits"]["train"][:4],
            "calibration": cfg["splits"]["calibration"][:2],
            "dev": cfg["splits"]["dev"][:2],
            "test": cfg["splits"]["test"][:2],
        }
        cfg["bootstrap_repetitions"] = 50
        cfg["training"]["epochs"] = 5
        cfg["training"]["patience"] = 4
        cfg["training"]["batch_size"] = 128
        self.config_path = self.root / "smoke_v2.json"
        write_json(self.config_path, cfg)

    def test_config_validation_rejects_overlapping_seeds(self):
        cfg = load_configuration_v2(self.config_path)
        cfg["splits"]["test"] = cfg["splits"]["dev"]
        bad = self.root / "bad.json"
        write_json(bad, cfg)
        with self.assertRaisesRegex(ValueError, "unique across all splits"):
            load_configuration_v2(bad)

    def test_dev_calibration_study_excludes_locked_test(self):
        out = self.root / "dev_study"
        res = run_dev_calibration_study(self.config_path, out)
        self.assertNotIn("test", res["leakage_audit"]["partition_disjointness"]["splits_checked"])
        self.assertEqual(res["leakage_audit"]["total_gold_ids_leaked"], 0)
        self.assertIn("l5_justified_for_locked_test", res["dev_gate_report"])

    def test_full_v2_run_seal_tampering_replay_and_report(self):
        run1 = self.root / "run1"
        run2 = self.root / "run2"
        manifest1 = run_experiment_v2(self.config_path, run1)
        self.assertEqual(manifest1, verify_run_v2(run1))
        self.assertEqual(manifest1["locked_test_worlds"], 2)
        self.assertEqual(manifest1["locked_test_tasks"], 24)
        self.assertGreater(manifest1["paiec_ledger_rows"], 0)

        # Deterministic replay comparison must match semantic events, PAIEC ledger, and errors!
        run_experiment_v2(self.config_path, run2)
        verify_run_v2(run2, compare=run1)

        # Report generation must read sealed evidence and write dashboard + error atlas outside run1.
        review = self.root / "review"
        dash, atlas = generate_report_v2(run1, review)
        self.assertTrue(dash.is_file())
        self.assertTrue(atlas.is_file())
        html = dash.read_text(encoding="utf-8")
        self.assertIn("Adversarial Relational Intelligence", html)
        self.assertIn("L5 Relational Neural", html)
        self.assertIn("L3 Splink 4", html)
        self.assertIn("Operational Reward Parity", html)
        atlas_md = atlas.read_text(encoding="utf-8")
        self.assertIn("Reward Parity vs. Semantic Correctness Gap", atlas_md)

        # Tampering detection: modifying summary or adding unsealed file fails verification.
        extra = run1 / "rogue.txt"
        extra.write_text("tamper", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "sealed inventory"):
            verify_run_v2(run1)
        extra.unlink()
        write_json(run1 / "summary.json", {})
        with self.assertRaisesRegex(ValueError, "artifact digest mismatch: summary.json"):
            verify_run_v2(run1)


if __name__ == "__main__":
    unittest.main()
