import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from replicabench.report import generate_report


def _run_fixture(directory):
    directory.mkdir()
    count = {"count": 1, "total": 2, "rate": 0.5}
    manifest = {
        "experiment_id": "RB-WORLD-001 <fixture>",
        "run_id": "test-run",
        "runtime": {"cpu_seconds": 0.23},
        "files": {"errors.jsonl": "abc"},
    }
    arms = {
        "entity_aware": {
            "worlds": 1,
            "tasks": 2,
            "metrics": {
                "reward_disagreement": count,
                "false_pass": {"count": 0, "total": 0, "rate": 0},
            },
            "families": {
                "renewal": {"split": "train", "tasks": 2, "metrics": {"valid_success": count}},
            },
            "transitions": {"00": 2, "10": 1, "11": 1},
            "linkage": {"records": 3, "pairs": 3, "precision": 0.5},
            "relations": {"identity_join": count},
            "macro": {"valid_success": 0.5},
            "coverage": {"release_blocked": count},
            "detection": {"email": {"tp": 1, "precision": 1.0}},
            "canaries": {"email": count},
            "calibration": {
                "count": 2,
                "brier": 0.04,
                "ece": 0.2,
                "bins": [
                    {"lower": 0.6, "upper": 0.9, "count": 2, "mean_score": 0.8, "empirical_rate": 1.0},
                    {"lower": 0.9, "upper": 1.0, "count": 0, "mean_score": None, "empirical_rate": None},
                ],
            },
        },
    }
    summaries = {
        "variants": {
            "controlled": {
                "arms": arms,
                "paired": {
                    "entity_aware-minus-per_file": {
                        "metric": "reward_disagreement", "estimate": -0.25, "ci95": [-0.4, -0.1],
                        "worlds": 1, "tasks": 2,
                    },
                },
            },
            "end_to_end": {"arms": arms},
        },
    }
    errors = [
        {
            "variant": "controlled", "arm": "entity_aware", "world_id": "w1", "task_id": "t1",
            "trace": "valid", "category": "false_reward_failure", "family": "renewal",
            "reason": "<script>alert(1)</script>|fixture", "trace_hash": "trace-a",
            "source_reward": 1, "replica_reward": 0, "count": 1,
        },
        {
            "variant": "controlled", "arm": "entity_aware", "world_id": "w1", "count": 3,
            "category": "broken_relationship",
        },
    ]
    for file, data in (("manifest.json", manifest), ("summary.json", summaries)):
        (directory / file).write_text(json.dumps(data), encoding="utf-8")
    (directory / "errors.jsonl").write_text(
        "".join(json.dumps(event) + "\n" for event in errors),
        encoding="utf-8",
    )


class ReportTests(unittest.TestCase):
    def test_dashboard_uses_observations_and_provenance(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            _run_fixture(root / "run")
            dashboard, atlas = generate_report(root / "run", root / "report")
            html = dashboard.read_text(encoding="utf-8")
            for bit in (
                "50.00%<small>1 / 2</small>", "—<small>0 / 0</small>",
                "-25.00 pp [-40.00 pp, -10.00 pp]", "0.23",
                "End-to-end detection", "Observed match rate", "80.00%",
                "RB-WORLD-001 &lt;fixture&gt;", "Renewal · train · 2 tasks per arm",
            ):
                with self.subTest(bit=bit):
                    self.assertIn(bit, html)
            self.assertNotIn("https://", html)
            self.assertNotIn("<script>", html)
            markdown = atlas.read_text(encoding="utf-8")
            self.assertIn("| Broken relationship | 1 | 3 |", markdown)
            self.assertIn("| False entity merge | 0 | 0 |", markdown)
            self.assertIn("trace-a", markdown)
            self.assertIn("Renewal | False reward failure | 1", markdown)
            self.assertIn(r"&lt;script&gt;alert(1)&lt;/script&gt;\|fixture", markdown)

    def test_writes_identical_reports_without_modifying_evidence(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            run = root / "run"
            _run_fixture(run)
            before = {path.name: path.read_bytes() for path in run.iterdir()}
            first = generate_report(run, root / "first")
            second = generate_report(run, root / "second")
            self.assertEqual([p.read_bytes() for p in first], [p.read_bytes() for p in second])
            self.assertEqual(before, {path.name: path.read_bytes() for path in run.iterdir()})
            with self.assertRaisesRegex(ValueError, "outside the sealed run"):
                generate_report(run, run / "report")
