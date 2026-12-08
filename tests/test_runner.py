import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from replicabench.runner import (
    build_split_manifest, load_configuration, run_experiment, verify_run, write_json,
)

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "rb-world-001.json"


class RunnerTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.config_file = self.directory / "smoke.json"
        self.config = json.loads(CONFIG.read_text())
        self.config["splits"] = {split: seeds[:1] for split, seeds in self.config["splits"].items()}
        self.config["variants"] = ["controlled"]
        self.config["bootstrap_repetitions"] = 20
        self.config["task_count"] = 3
        write_json(self.config_file, self.config)

    def test_split_manifest_is_independent_of_config_key_order(self):
        config = load_configuration(CONFIG)
        first, worlds = build_split_manifest(config)
        write_json(self.config_file, config)
        second, _ = build_split_manifest(load_configuration(self.config_file))
        self.assertEqual(first, second)
        self.assertEqual(30, len(worlds))
        self.assertEqual(300, sum(len(world.tasks) for world in worlds))

    def test_rejects_overlapping_worlds(self):
        self.config["splits"]["test"] = self.config["splits"]["dev"]
        write_json(self.config_file, self.config)
        with self.assertRaisesRegex(ValueError, "unique across splits"):
            load_configuration(self.config_file)

    def test_rejects_malformed_configuration_types(self):
        for field, value in (("splits", None), ("profiles", [["standard"]]), ("variants", [{}])):
            with self.subTest(field=field):
                write_json(self.config_file, {**self.config, field: value})
                with self.assertRaises(ValueError):
                    load_configuration(self.config_file)

    def test_publish_replay_and_detect_tampering(self):
        run = self.directory / "first"
        second = self.directory / "second"
        manifest = run_experiment(self.config_file, run)
        self.assertEqual(manifest, verify_run(run))
        self.assertEqual(18, manifest["world_arm_events"])
        self.assertEqual(9, manifest["task_count"])
        run_experiment(run / "configuration.json", second)
        verify_run(second, compare=run)

        with self.assertRaises(FileExistsError):
            run_experiment(self.config_file, run)
        extra = run / "unsealed.txt"
        extra.write_text("not in the inventory")
        with self.assertRaisesRegex(ValueError, "sealed inventory"):
            verify_run(run)
        extra.unlink()
        write_json(run / "summary.json", {})
        with self.assertRaisesRegex(ValueError, "artifact digest mismatch: summary.json"):
            verify_run(run)

    def test_failed_run_is_recorded_without_published_evidence(self):
        run = self.directory / "interrupted"
        with patch("replicabench.runner.evaluate_world", side_effect=RuntimeError("injected")):
            with self.assertRaisesRegex(RuntimeError, "injected"):
                run_experiment(self.config_file, run)
        self.assertFalse(run.exists())
        self.assertEqual([], list(self.directory.glob(".interrupted-*")))
        [failure] = self.directory.glob("interrupted.failed-*.json")
        self.assertEqual("RuntimeError", json.loads(failure.read_text())["error_type"])


if __name__ == "__main__":
    unittest.main()
