"""Unit and automated leakage-detection tests for RB-WORLD-002 world generation."""

from __future__ import annotations

import csv
from dataclasses import replace
from email import policy
from email.parser import BytesParser
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest

from replicabench.v2.leakage import (
    LeakageViolation,
    audit_observable_schema,
    audit_partition_disjointness,
    audit_world_observable_isolation,
)
from replicabench.v2.world import (
    FAMILIES_V2,
    HELD_OUT_ALIAS_MECHANISMS,
    PROFILES_V2,
    WORKFLOW_KINDS_V2,
    export_world_v2,
    generate_world_v2,
    project_observable,
)

CONFIG_V2 = Path(__file__).resolve().parents[1] / "configs" / "rb-world-002.json"


class V2WorldAndLeakageTests(unittest.TestCase):
    def test_deterministic_reproducibility_and_all_splits_and_profiles(self):
        for split in FAMILIES_V2:
            for profile in PROFILES_V2:
                with self.subTest(split=split, profile=profile):
                    w1 = generate_world_v2(1009, split, task_count=12, profile=profile)
                    w2 = generate_world_v2(1009, split, task_count=12, profile=profile)
                    self.assertEqual(w1, w2)
                    self.assertEqual(len(w1.tasks), 12)
                    self.assertEqual(sum(t.resolvable for t in w1.tasks), 10)
                    self.assertEqual(sum(not t.resolvable for t in w1.tasks), 2)
                    by_id = {r.id: r for r in w1.records}
                    self.assertEqual(set(by_id), set(w1.truth))
                    for task in w1.tasks:
                        self.assertIn(task.family, FAMILIES_V2[split])
                        entry = by_id[task.entry_id]
                        crm = by_id[task.target_id]
                        wrong = by_id[task.wrong_id]
                        chain = [entry, *(by_id[pid] for pid in task.path)]
                        self.assertEqual(tuple(r.kind for r in chain), WORKFLOW_KINDS_V2[task.family])
                        self.assertEqual([r.parent_id for r in chain], [*task.path, None])
                        self.assertEqual(w1.truth[entry.id], w1.truth[crm.id])
                        self.assertEqual(w1.source_routing[entry.id], crm.id)
                        self.assertEqual(wrong.tenant, crm.tenant)
                        self.assertNotEqual(w1.truth[wrong.id], w1.truth[crm.id])

    def test_observable_isolation_and_no_v1_routing_shortcut(self):
        audit_observable_schema()
        for split, seed in (("train", 1009), ("calibration", 2003), ("dev", 3001), ("test", 4001)):
            world = generate_world_v2(seed, split, task_count=12, profile="noisy")
            report = audit_world_observable_isolation(world)
            self.assertEqual(report["gold_ids_leaked"], 0)
            self.assertEqual(report["task_ids_leaked"], 0)
            self.assertEqual(report["canaries_leaked"], 0)
            self.assertTrue(report["order_shuffled"])
            self.assertLess(report["task_entries_with_direct_crm_email"], report["total_tasks"])

    def test_leakage_detector_catches_injected_gold_id_and_shortcut(self):
        world = generate_world_v2(1009, "train", task_count=12)
        first = world.records[0]
        gold = next(iter(world.truth.values()))
        tainted_body = replace(first, body=f"{first.body} leaked={gold}")
        tainted_world = replace(world, records=(tainted_body, *world.records[1:]))
        with self.assertRaisesRegex(LeakageViolation, "Gold entity ID leaked"):
            audit_world_observable_isolation(tainted_world)

        entry_id = world.tasks[0].entry_id
        tainted_recs = tuple(
            replace(r, email="alice+case1@org.example.invalid") if r.id == entry_id else r
            for r in world.records
        )
        with self.assertRaisesRegex(LeakageViolation, "routing tag shortcut"):
            audit_world_observable_isolation(replace(world, records=tainted_recs))

    def test_frozen_v2_config_partitions_are_strictly_disjoint(self):
        config = json.loads(CONFIG_V2.read_text(encoding="utf-8"))
        worlds_by_split = {}
        for split, seeds in config["splits"].items():
            # Check a representative slice of 4 worlds per split quickly (and all seeds uniqueness)
            worlds_by_split[split] = [
                generate_world_v2(
                    seed,
                    split,
                    task_count=config["task_count"],
                    profile=config["profiles"][idx % len(config["profiles"])],
                )
                for idx, seed in enumerate(seeds[:4])
            ]
        all_seeds = [s for seeds in config["splits"].values() for s in seeds]
        self.assertEqual(len(all_seeds), len(set(all_seeds)))
        self.assertEqual(len(all_seeds), 96)
        report = audit_partition_disjointness(worlds_by_split)
        self.assertTrue(report["disjoint_ok"])

    def test_held_out_alias_mechanisms_do_not_appear_in_train(self):
        train_mechs = set()
        for seed in (1009, 1013, 1019, 1021):
            w = generate_world_v2(seed, "train", task_count=12, profile="standard")
            train_mechs.update(m["alias_mechanism"] for m in w.record_metadata.values())
        for split in ("calibration", "dev", "test"):
            for held_out in HELD_OUT_ALIAS_MECHANISMS[split]:
                self.assertNotIn(held_out, train_mechs)

        test_mechs = set()
        for seed in (4001, 4003, 4007, 4013):
            w = generate_world_v2(seed, "test", task_count=12, profile="standard")
            test_mechs.update(m["alias_mechanism"] for m in w.record_metadata.values())
        for held_out in HELD_OUT_ALIAS_MECHANISMS["test"]:
            self.assertIn(held_out, test_mechs)

    def test_all_adversarial_phenomena_exist_in_generated_world(self):
        world = generate_world_v2(4001, "test", task_count=12, profile="standard")
        crms = [r for r in world.records if r.kind == "crm"]
        # Same-name collisions within same tenant
        tenant_names = [(r.tenant, r.identity) for r in crms]
        self.assertLess(len(set(tenant_names)), len(tenant_names))
        # Shared phone across multiple CRM contacts
        tenant_phones = [(r.tenant, r.phone) for r in crms if r.phone]
        self.assertLess(len(set(tenant_phones)), len(tenant_phones))
        # Multiple contacts per customer account
        acct_counts = {}
        for r in crms:
            acct_counts[r.account_ref] = acct_counts.get(r.account_ref, 0) + 1
        self.assertTrue(all(cnt >= 3 for cnt in acct_counts.values()))
        # Non-empty cross-document threads
        threads = [r.thread_id for r in world.records if r.thread_id]
        self.assertGreater(len(threads), 0)
        self.assertLess(len(set(threads)), len(threads))
        # Symmetric U1 unresolvable task is genuinely tied on observable attributes
        u1 = next(t for t in world.tasks if t.regime == "unresolvable_symmetric_tie")
        obs = {r.id: r for r in project_observable(world.records)}
        u1_entry = obs[u1.entry_id]
        matching_crms = [
            r for r in obs.values()
            if r.kind == "crm"
            and r.tenant == u1_entry.tenant
            and r.account_ref == u1_entry.account_ref
            and r.identity == u1_entry.identity
            and r.department == u1_entry.department
            and r.region == u1_entry.region
        ]
        self.assertGreaterEqual(len(matching_crms), 2)
        self.assertEqual(u1_entry.email, "")
        self.assertEqual(u1_entry.handle, "")
        self.assertEqual(u1_entry.thread_id, "")

    def test_export_v2_covers_all_modalities_without_private_truth(self):
        world = generate_world_v2(4001, "test", task_count=12, profile="standard")
        with TemporaryDirectory() as tmp:
            out = export_world_v2(world.records, Path(tmp) / "export_v2")
            exported_ids = set()
            for csv_path in out.glob("*.csv"):
                with csv_path.open(newline="", encoding="utf-8") as fh:
                    for row in csv.DictReader(fh):
                        exported_ids.add(row["id"])
                        self.assertNotIn("truth", row)
            for jsonl_path in out.glob("*.jsonl"):
                for line in jsonl_path.read_text(encoding="utf-8").splitlines():
                    row = json.loads(line)
                    exported_ids.add(row["id"])
                    self.assertNotIn("truth", row)
            for eml_path in (out / "emails").glob("*.eml"):
                msg = BytesParser(policy=policy.default).parsebytes(eml_path.read_bytes())
                exported_ids.add(str(msg["X-ReplicaBench-id"]))
            self.assertEqual(exported_ids, set(world.truth))

            conn = sqlite3.connect(out / "world.sqlite")
            try:
                self.assertEqual(conn.execute("PRAGMA foreign_key_check").fetchall(), [])
                count = conn.execute("SELECT COUNT(*) FROM records").fetchone()[0]
                self.assertEqual(count, len(world.records))
            finally:
                conn.close()

            gold_sample = next(iter(world.truth.values())).encode()
            for path in out.rglob("*"):
                if path.is_file():
                    self.assertNotIn(gold_sample, path.read_bytes())


if __name__ == "__main__":
    unittest.main()
