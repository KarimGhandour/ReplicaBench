"""Unit and integration tests for RB-DETECT-002 contextual detection modules."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import tempfile
import unittest

from replicabench.detection.adapter import (
    ReleaseGatePolicy,
    detected_to_transform_spans,
    evaluate_world_with_detector,
    transform_with_detector,
)
from replicabench.detection.baselines import ImprovedRuleDetector, LegacyReplicaBenchDetector
from replicabench.detection.benchmark import (
    build_challenge_suite,
    generate_contextual_world,
    rb_world_001_documents,
)
from replicabench.detection.metrics import (
    apply_temperature,
    compute_calibration,
    evaluate_predictions,
    f_beta,
    fit_temperature,
    matched_operating_point,
    risk_coverage_curve,
)
from replicabench.detection.schema import (
    AnnotatedDocument,
    DetectedSpan,
    GoldSpan,
    resolve_overlaps,
)
from replicabench.environment import PROTECTED_FIELDS
from replicabench.world import generate_world
from scripts.run_rb_detect_002 import _meets_maximum, run_stage_evaluate_and_seal

HAS_TORCH = importlib.util.find_spec("torch") is not None


class DetectionCoreTests(unittest.TestCase):
    def test_existing_evidence_is_rejected_before_evaluation(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            seal = output / "SEAL.sha256"
            seal.write_text("original", encoding="ascii")
            with self.assertRaisesRegex(FileExistsError, "existing detector result path"):
                run_stage_evaluate_and_seal({}, {}, output / "work", output)
            self.assertEqual(seal.read_text(encoding="ascii"), "original")

    def test_promotion_maximum_distinguishes_zero_from_missing(self):
        self.assertTrue(_meets_maximum(0.0, 0.015))
        self.assertTrue(_meets_maximum(0.05, 0.05))
        self.assertFalse(_meets_maximum(None, 0.015))
        self.assertFalse(_meets_maximum(0.0501, 0.05))

    def test_overlap_resolution_prefers_typed_identifiers_and_higher_score(self):
        spans = [
            DetectedSpan(0, 19, "PERSON", 0.70, "a@b.example.invalid", "t"),
            DetectedSpan(0, 19, "EMAIL", 0.65, "a@b.example.invalid", "t"),
            DetectedSpan(20, 30, "PERSON", 0.60, "John Smith", "t"),
            DetectedSpan(20, 30, "PERSON", 0.90, "John Smith", "t"),
        ]
        resolved = resolve_overlaps(spans)
        self.assertEqual(len(resolved), 2)
        self.assertEqual(resolved[0].label, "EMAIL")
        self.assertAlmostEqual(resolved[1].score, 0.90)

    def test_contextual_worlds_are_disjoint_and_span_aligned(self):
        split_formats: dict[str, set[str]] = {}
        split_names: dict[str, set[str]] = {}
        for split, seed in (("train", 1009), ("dev", 1301), ("test", 1409)):
            world, docs = generate_contextual_world(seed, split, task_count=6, profile="standard")
            self.assertEqual(len(world.records), len(docs))
            split_formats[split] = {d.format_kind for d in docs}
            split_names[split] = {r.identity.casefold() for r in world.records}
            for doc in docs:
                for sp in doc.spans:
                    self.assertEqual(doc.text[sp.start : sp.end], sp.text)
                for ds, de, _ in doc.distractors:
                    self.assertLess(ds, de)
                    self.assertLessEqual(de, len(doc.text))
        self.assertTrue(split_formats["train"].isdisjoint(split_formats["test"]))
        self.assertTrue(split_formats["dev"].isdisjoint(split_formats["test"]))
        self.assertTrue(split_names["train"].isdisjoint(split_names["test"]))
        self.assertTrue(split_names["dev"].isdisjoint(split_names["test"]))

    def test_challenge_suite_is_exhaustive_and_covers_all_categories(self):
        docs = build_challenge_suite()
        self.assertEqual(len(docs), 120)
        categories = set()
        zero_pii_docs = 0
        for doc in docs:
            if not doc.spans:
                zero_pii_docs += 1
            for sp in doc.spans:
                self.assertEqual(doc.text[sp.start : sp.end], sp.text)
                categories.add(sp.category)
        self.assertEqual(zero_pii_docs, 12)
        for expected in (
            "full_name",
            "initials",
            "short_name",
            "alias_inverted",
            "honorific_name",
            "ambiguous_word_name",
            "multilingual_name",
            "email_address",
            "username_handle",
            "canary_token",
        ):
            self.assertIn(expected, categories)

    def test_incomplete_annotations_are_treated_as_unknown_not_fp(self):
        doc_complete = AnnotatedDocument(
            doc_id="d1",
            text="Hi Alice and Bob",
            spans=(GoldSpan(3, 8, "PERSON", "short_name", "Alice"),),
            split="test",
            domain="unit",
            format_kind="chat",
            incomplete_annotations=False,
        )
        doc_incomplete = AnnotatedDocument(
            doc_id="d2",
            text="Hi Alice and Bob",
            spans=(GoldSpan(3, 8, "PERSON", "short_name", "Alice"),),
            split="test",
            domain="unit",
            format_kind="chat",
            incomplete_annotations=True,
        )
        preds = {
            "d1": (
                DetectedSpan(3, 8, "PERSON", 0.9, "Alice"),
                DetectedSpan(13, 16, "PERSON", 0.8, "Bob"),
            ),
            "d2": (
                DetectedSpan(3, 8, "PERSON", 0.9, "Alice"),
                DetectedSpan(13, 16, "PERSON", 0.8, "Bob"),
            ),
        }
        m_comp = evaluate_predictions([doc_complete], preds, bootstrap_reps=10)
        m_inc = evaluate_predictions([doc_incomplete], preds, bootstrap_reps=10)
        self.assertEqual(m_comp["per_label_exact"]["PERSON"]["fp"], 1)
        self.assertEqual(m_comp["per_label_exact"]["PERSON"]["unknown_unannotated"], 0)
        self.assertEqual(m_inc["per_label_exact"]["PERSON"]["fp"], 0)
        self.assertEqual(m_inc["per_label_exact"]["PERSON"]["unknown_unannotated"], 1)
        self.assertAlmostEqual(m_inc["per_label_exact"]["PERSON"]["recall"], 1.0)

    def test_span_recall_and_distinct_value_survival_are_distinct_estimands(self):
        # Entity "Alice Roe" appears twice in world: once caught, once missed -> 50% span recall, 100% distinct survival!
        d1 = AnnotatedDocument(
            doc_id="w1:1",
            text="Contact: Alice Roe.",
            spans=(GoldSpan(9, 18, "PERSON", "full_name", "Alice Roe"),),
            split="test",
            domain="unit",
            format_kind="email",
            world_id="w1",
        )
        d2 = AnnotatedDocument(
            doc_id="w1:2",
            text="Memo from Alice Roe.",
            spans=(GoldSpan(10, 19, "PERSON", "full_name", "Alice Roe"),),
            split="test",
            domain="unit",
            format_kind="memo",
            world_id="w1",
        )
        preds = {
            "w1:1": (DetectedSpan(9, 18, "PERSON", 0.95, "Alice Roe"),),
            "w1:2": (),
        }
        res = evaluate_predictions([d1, d2], preds, bootstrap_reps=10)
        self.assertAlmostEqual(res["per_label_exact"]["PERSON"]["recall"], 0.5)
        self.assertAlmostEqual(res["distinct_value_survival"]["PERSON"]["rate"], 1.0)
        self.assertAlmostEqual(res["document_leakage"]["person"]["rate"], 0.5)
        self.assertAlmostEqual(f_beta(1.0, 0.5, 5.0), (26 * 0.5) / (25 * 1.0 + 0.5))

    def test_temperature_scaling_improves_overconfident_nll(self):
        # Deliberately overconfident observations: p=0.99 with 70% empirical positives
        obs = [(0.99, 1)] * 70 + [(0.99, 0)] * 30 + [(0.05, 0)] * 90 + [(0.05, 1)] * 10
        cal_before = compute_calibration(obs)
        fit = fit_temperature(obs)
        self.assertGreater(fit["temperature"], 1.0)
        self.assertLess(fit["nll_after"], fit["nll_before"])
        scaled = [(apply_temperature(p, fit["temperature"]), y) for p, y in obs]
        cal_after = compute_calibration(scaled)
        self.assertLess(cal_after["nll"], cal_before["nll"])

    def test_risk_coverage_and_matched_operating_point(self):
        doc = AnnotatedDocument(
            doc_id="d1",
            text="Hi Alice and Finance Operations",
            spans=(GoldSpan(3, 8, "PERSON", "short_name", "Alice"),),
            split="dev",
            domain="unit",
            format_kind="chat",
            distractors=((13, 31, "department"),),
        )
        preds = {
            "d1": (
                DetectedSpan(3, 8, "PERSON", 0.85, "Alice"),
                DetectedSpan(13, 31, "PERSON", 0.35, "Finance Operations"),
            )
        }
        curve = risk_coverage_curve([doc], preds, thresholds=(0.2, 0.5, 0.9))
        self.assertEqual(len(curve), 3)
        self.assertAlmostEqual(curve[0]["person_precision"], 0.5)
        self.assertAlmostEqual(curve[1]["person_precision"], 1.0)
        self.assertAlmostEqual(curve[1]["person_recall"], 1.0)
        matched = matched_operating_point(curve, target_metric="person_precision", target_value=1.0)
        self.assertIsNotNone(matched)
        self.assertAlmostEqual(matched["threshold"], 0.5)

    def test_adapter_preserves_protected_fields_and_workflow_integrity(self):
        world = generate_world(17, "train", task_count=6)
        d0 = LegacyReplicaBenchDetector()
        d1 = ImprovedRuleDetector()

        ev0 = evaluate_world_with_detector(world, d0)
        ev1 = evaluate_world_with_detector(world, d1)
        self.assertEqual(ev0["workflow"]["valid_success"], 6)
        self.assertEqual(ev0["workflow"]["reward_disagreement"], 0)
        self.assertEqual(ev1["workflow"]["valid_success"], 6)
        self.assertEqual(ev1["workflow"]["reward_disagreement"], 0)
        # D1 substantially reduces name leakage vs D0 on RB-WORLD-001
        self.assertLess(ev1["canaries"]["identity"]["count"], ev0["canaries"]["identity"]["count"])
        self.assertEqual(ev1["detection_rb_known"]["identity"]["fp"], 0)

        # Verify protected fields remain untouched under adapter transformation
        docs = rb_world_001_documents([world])
        body_preds = {d.record_id: d1.predict_text(d.text) for d in docs}
        tr, _ = transform_with_detector(world.records, body_preds, arm="entity_aware")
        for src, rep in zip(world.records, tr.records):
            for field in PROTECTED_FIELDS:
                self.assertEqual(getattr(src, field), getattr(rep, field))

        # Verify uncertain-span abstention policy triggers explicit release reason
        borderline_preds = {
            world.records[0].id: (DetectedSpan(0, 5, "PERSON", 0.42, "hello", "test"),)
        }
        _, uncertain = detected_to_transform_spans(
            world.records, borderline_preds, confidence_threshold=0.50
        )
        self.assertIn(world.records[0].id, uncertain)
        ev_strict = evaluate_world_with_detector(
            world,
            precomputed_body_preds=borderline_preds,
            policy=ReleaseGatePolicy(confidence_threshold=0.50, block_on_uncertain_spans=True),
        )
        self.assertIn("uncertain_detector_spans", ev_strict["coverage"]["release_reasons"])


@unittest.skipUnless(HAS_TORCH, "PyTorch optional ML tests require torch")
class DetectionMLTests(unittest.TestCase):
    def test_curriculum_leakage_guard_and_scoring(self):
        from replicabench.detection.ml.curriculum import build_disagreement_curriculum

        doc = AnnotatedDocument(
            doc_id="train-1",
            text="Hi April, please check Finance Operations.",
            spans=(GoldSpan(3, 8, "PERSON", "ambiguous_word_name", "April"),),
            split="train",
            domain="unit",
            format_kind="chat",
            distractors=((23, 41, "department"),),
        )
        with self.assertRaisesRegex(ValueError, "CURRICULUM LEAKAGE GUARD"):
            build_disagreement_curriculum(
                [doc],
                detector_predictions={"d1": {}},
                forbidden_doc_ids={"train-1"},
            )
        weights, audit = build_disagreement_curriculum(
            [doc],
            detector_predictions={
                "d_a": {"train-1": ()},
                "d_b": {"train-1": (DetectedSpan(3, 8, "PERSON", 0.9, "April"),)},
            },
            student_entropies={"train-1": 1.2},
            forbidden_doc_ids={"test-99"},
        )
        self.assertGreater(weights["train-1"], 1.5)
        self.assertFalse(audit["is_exact_mdkd"])
        self.assertIn("detector_disagreement", audit["reason_counts"])

    def test_focal_weighted_ce_loss_handles_ignore_index_and_weights(self):
        import torch
        from replicabench.detection.ml.alignment import IGNORE_INDEX
        from replicabench.detection.ml.trainer import token_focal_ce_loss

        logits = torch.randn(2, 5, 9, requires_grad=True)
        labels = torch.tensor([[IGNORE_INDEX, 1, 2, 0, IGNORE_INDEX], [0, 0, 1, 0, IGNORE_INDEX]])
        class_w = torch.ones(9)
        sample_w = torch.tensor([1.0, 2.0])
        loss = token_focal_ce_loss(logits, labels, class_w, sample_weights=sample_w, focal_gamma=1.0)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertIsNotNone(logits.grad)

    def test_alignment_and_decoding_preserve_all_subwords_and_incomplete_mask(self):
        from replicabench.detection.ml.alignment import (
            IGNORE_INDEX,
            align_document_to_windows,
            decode_window_spans,
        )

        class MockTokenizer:
            def __call__(self, text, **_kwargs):
                tokens = [(0, 0)]
                pos = 0
                for part in text.split(" "):
                    end = pos + len(part)
                    tokens.append((pos, end))
                    pos = end + 1
                tokens.append((0, 0))
                n = len(tokens)
                return {
                    "input_ids": [list(range(n))],
                    "attention_mask": [[1] * n],
                    "offset_mapping": [tokens],
                }

        doc = AnnotatedDocument(
            doc_id="m1",
            text="Hi Alice Roe today",
            spans=(GoldSpan(3, 12, "PERSON", "full_name", "Alice Roe"),),
            split="train",
            domain="unit",
            format_kind="chat",
            incomplete_annotations=True,
        )
        wins = align_document_to_windows(doc, MockTokenizer())
        self.assertEqual(len(wins), 1)
        # Tokens: [CLS], Hi, Alice, Roe, today, [SEP]
        # Under incomplete_annotations=True, non-gold tokens are IGNORE_INDEX (-100)
        self.assertEqual(wins[0].labels, (IGNORE_INDEX, IGNORE_INDEX, 1, 2, IGNORE_INDEX, IGNORE_INDEX))

        # Decode synthetic probabilities
        probs = [
            [1.0] + [0.0] * 8,
            [0.98] + [0.0025] * 8,
            [0.05, 0.90, 0.05] + [0.0] * 6,
            [0.05, 0.05, 0.90] + [0.0] * 6,
            [0.99] + [0.00125] * 8,
            [1.0] + [0.0] * 8,
        ]
        decoded = decode_window_spans(doc.text, wins[0].offsets, probs, min_score=0.1)
        self.assertEqual(len(decoded), 1)
        self.assertEqual(decoded[0].text, "Alice Roe")
        self.assertEqual(decoded[0].label, "PERSON")


if __name__ == "__main__":
    unittest.main()
