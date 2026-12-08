import csv
from dataclasses import replace
from email import policy
from email.parser import BytesParser
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from replicabench.world import FAMILIES, PROFILES, WORKFLOW_KINDS, export_world, generate_world


class WorldTests(unittest.TestCase):
    def test_generation_has_reproducible_but_split_disjoint_worlds(self):
        worlds = [generate_world(17, split) for split in FAMILIES]
        names = set()
        families = set()
        identifiers = set()
        for world in worlds:
            self.assertEqual(world, generate_world(17, world.split))
            self.assertEqual(len(world.tasks), 10)
            self.assertEqual({task.family for task in world.tasks}, set(FAMILIES[world.split]))
            self.assertFalse(families & set(FAMILIES[world.split]))
            families.update(FAMILIES[world.split])
            anchors = [record for record in world.records if record.kind == "crm"]
            current_names = {record.identity for record in anchors}
            self.assertFalse(names & current_names)
            names.update(current_names)
            current_ids = set(world.truth) | set(world.truth.values()) | {record.tenant for record in anchors}
            self.assertFalse(identifiers & current_ids)
            identifiers.update(current_ids)
            self.assertEqual(len({record.tenant for record in anchors}), 2)
            self.assertLess(len({(r.tenant, r.identity) for r in anchors}), len(anchors))
            self.assertEqual(len({record.canary for record in world.records}), len(world.records))

    def test_profiles_keep_entry_aliases_and_workflow_paths_valid(self):
        for split in FAMILIES:
            for profile in PROFILES:
                with self.subTest(split=split, profile=profile):
                    world = generate_world(31, split, profile=profile)
                    by_id = {record.id: record for record in world.records}
                    self.assertEqual(set(by_id), set(world.truth))
                    aliases_by_family = {family: set() for family in FAMILIES[split]}
                    for task in world.tasks:
                        entry, crm, wrong = (by_id[key] for key in (task.entry_id, task.target_id, task.wrong_id))
                        path = [by_id[key] for key in task.path]
                        chain = [entry, *path]
                        self.assertEqual(tuple(record.kind for record in chain), WORKFLOW_KINDS[task.family])
                        self.assertEqual([record.parent_id for record in chain], [*task.path, None])
                        self.assertEqual(path[-1].id, crm.parent_id)
                        self.assertTrue(all(world.truth[record.id] == world.truth[crm.id] for record in chain))
                        self.assertEqual(wrong.tenant, crm.tenant)
                        self.assertNotEqual(world.truth[wrong.id], world.truth[crm.id])
                        self.assertEqual(entry.amount, task.amount)
                        self.assertNotEqual(crm.amount, task.amount)
                        local, domain = entry.email.split("@")
                        self.assertTrue(domain.endswith(".example.invalid"))
                        self.assertEqual(f"{local.split('+', 1)[0]}@{domain}", crm.email)
                        aliases_by_family[task.family].add("+" in local)
                    self.assertTrue(all(mix == {False, True} for mix in aliases_by_family.values()))

    def test_input_validation(self):
        for args in ((17, "holdout"), (17, "dev", 0), (17, "dev", 1, "unknown")):
            with self.subTest(args=args), self.assertRaises(ValueError):
                generate_world(*args)
        with self.assertRaises(TypeError):
            generate_world("17", "dev")


class ExportTests(unittest.TestCase):
    def setUp(self):
        self.world = generate_world(53, "test")

    def test_all_formats_cover_records_without_gold(self):
        with TemporaryDirectory() as directory:
            output = export_world(self.world.records, Path(directory) / "export")
            exported_ids = set()
            for path in output.glob("*.csv"):
                with path.open(newline="", encoding="utf-8") as handle:
                    for row in csv.DictReader(handle):
                        exported_ids.add(row["id"])
                        self.assertNotIn("truth", row)
            for path in output.glob("*.jsonl"):
                for line in path.read_text(encoding="utf-8").splitlines():
                    row = json.loads(line)
                    exported_ids.add(row["id"])
                    self.assertNotIn("truth", row)
            emails = {r.id: r for r in self.world.records if r.kind == "email"}
            for path in (output / "emails").glob("*.eml"):
                message = BytesParser(policy=policy.default).parsebytes(path.read_bytes())
                record = emails[path.stem]
                exported_ids.add(str(message["X-ReplicaBench-id"]))
                self.assertEqual(str(message["X-ReplicaBench-email"]), record.email)
                self.assertIn(record.body, message.get_content())
            self.assertEqual(exported_ids, set(self.world.truth))

            connection = sqlite3.connect(output / "world.sqlite")
            try:
                self.assertEqual(connection.execute("PRAGMA foreign_key_check").fetchall(), [])
                tables = connection.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
                self.assertEqual(tables, [("records",)])
                rows = connection.execute("SELECT id, parent_id, amount FROM records").fetchall()
                self.assertEqual(set(rows), {(r.id, r.parent_id, r.amount) for r in self.world.records})
            finally:
                connection.close()

            gold = next(iter(self.world.truth.values())).encode()
            for path in output.rglob("*"):
                if path.is_file():
                    self.assertNotIn(gold, path.read_bytes())
            with self.assertRaises(FileExistsError):
                export_world(self.world.records, output)

    def test_bad_foreign_key_and_unsafe_record_id_leave_no_export(self):
        first, *rest = self.world.records
        with TemporaryDirectory() as directory:
            output = Path(directory) / "export"
            with self.assertRaisesRegex(ValueError, "parent"):
                export_world((replace(first, parent_id="missing"), *rest), output)
            self.assertFalse(output.exists())
            with self.assertRaisesRegex(ValueError, "safe row keys"):
                export_world((replace(first, id="../bad"), *rest), output)
            self.assertFalse(output.exists())

    def test_interrupted_export_can_retry(self):
        with TemporaryDirectory() as directory:
            output = Path(directory) / "export"
            output.mkdir()
            with patch("replicabench.world.sqlite3.connect", side_effect=OSError("injected write failure")):
                with self.assertRaisesRegex(OSError, "injected"):
                    export_world(self.world.records, output)
            self.assertFalse(list(output.iterdir()))
            self.assertEqual(list(Path(directory).iterdir()), [output])
            self.assertEqual(export_world(self.world.records, output), output)
            self.assertTrue((output / "world.sqlite").is_file())

    def test_non_address_email_is_preserved_as_metadata_only(self):
        email = next(record for record in self.world.records if record.kind == "email")
        records = tuple(replace(record, email="[MASKED]") if record == email else record
                        for record in self.world.records)
        with TemporaryDirectory() as directory:
            output = export_world(records, Path(directory) / "export")
            data = (output / "emails" / f"{email.id}.eml").read_bytes()
            message = BytesParser(policy=policy.default).parsebytes(data)
            self.assertEqual(str(message["From"]), "withheld@example.invalid")
            self.assertEqual(str(message["X-ReplicaBench-email"]), "[MASKED]")


if __name__ == "__main__":
    unittest.main()
