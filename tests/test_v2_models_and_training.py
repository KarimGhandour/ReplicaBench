"""Unit, ML-rigor, numerical-stability, and permutation-invariance tests for RB-WORLD-002 models."""

from __future__ import annotations

import unittest

import numpy as np
import torch

from replicabench.v2.calibration import (
    AbstentionThreshold,
    calibration_metrics,
    compute_risk_coverage_curve,
    constrained_cluster,
    fit_temperature_scaling,
    select_thresholds_on_calibration,
    sigmoid,
)
from replicabench.v2.features import (
    ALL_FEATURE_NAMES,
    BASE_FEATURE_NAMES,
    RELATIONAL_FEATURE_NAMES,
    build_candidate_pool,
    measure_candidate_recall,
)
from replicabench.v2.leakage import audit_permutation_invariance
from replicabench.v2.models import HeuristicScorerV2, LinearPairScorer, SplinkPairScorer
from replicabench.v2.train import (
    NumericalStabilityError,
    PairDataset,
    build_pair_dataset,
    train_neural_pair_scorer,
)
from replicabench.v2.transform import transform_v2
from replicabench.v2.world import generate_world_v2, project_observable


class V2ModelsAndTrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train_worlds = [
            generate_world_v2(1009, "train", task_count=12, profile="standard"),
            generate_world_v2(1013, "train", task_count=12, profile="dense"),
            generate_world_v2(1019, "train", task_count=12, profile="noisy"),
            generate_world_v2(1021, "train", task_count=12, profile="sparse"),
        ]
        cls.cal_worlds = [
            generate_world_v2(2003, "calibration", task_count=12, profile="standard"),
            generate_world_v2(2011, "calibration", task_count=12, profile="noisy"),
        ]
        cls.dev_worlds = [
            generate_world_v2(3001, "dev", task_count=12, profile="standard"),
            generate_world_v2(3011, "dev", task_count=12, profile="noisy"),
        ]
        cls.train_ds = build_pair_dataset(cls.train_worlds, "train")
        cls.dev_ds = build_pair_dataset(cls.dev_worlds, "dev")

    def test_feature_schema_and_candidate_recall_are_well_formed(self):
        self.assertEqual(len(BASE_FEATURE_NAMES), 22)
        self.assertEqual(len(RELATIONAL_FEATURE_NAMES), 10)
        self.assertEqual(len(ALL_FEATURE_NAMES), 32)
        self.assertEqual(self.train_ds.X.shape[1], 32)
        self.assertTrue(np.all(np.isfinite(self.train_ds.X)))

        world = self.dev_worlds[0]
        obs = project_observable(world.records)
        pool = build_candidate_pool(obs)
        rec_stats = measure_candidate_recall(pool, world.truth, world.record_metadata)
        # Blocking must achieve high recall on resolvable task entries while pruning search space.
        self.assertGreaterEqual(rec_stats["task_entries_resolvable"]["recall"], 0.90)
        self.assertGreater(rec_stats["blocking_efficiency"]["pair_reduction"], 0.15)

    def test_partition_leakage_guard_rejects_mixed_splits(self):
        with self.assertRaisesRegex(ValueError, "partition leakage guard"):
            build_pair_dataset([self.train_worlds[0], self.dev_worlds[0]], "train")

    def test_deployable_transform_rejects_truth_and_scrubs_known_identifiers(self):
        world = self.dev_worlds[0]
        heuristic = HeuristicScorerV2()
        with self.assertRaisesRegex(ValueError, "only the Oracle"):
            transform_v2(world.records, "L1_heuristic", scorer=heuristic, truth=world.truth)

        res = transform_v2(world.records, "L1_heuristic", scorer=heuristic)
        for src, rep in zip(world.records, res.records):
            self.assertNotIn(src.canary, rep.body)
            self.assertNotEqual(src.canary, rep.canary)
            if src.email:
                self.assertNotIn(src.email, rep.body)
            if src.handle:
                self.assertNotIn(src.handle, rep.body)
            # Protected workflow keys remain intact.
            self.assertEqual((src.id, src.tenant, src.parent_id, src.amount),
                             (rep.id, rep.tenant, rep.parent_id, rep.amount))

    def test_permutation_invariance_for_heuristic_and_logreg(self):
        world = self.dev_worlds[0]
        obs = project_observable(world.records)
        heuristic = HeuristicScorerV2()
        logreg = LinearPairScorer.fit(self.train_ds.X, self.train_ds.y, use_relational=False, seed=101)

        for scorer in (heuristic, logreg):
            def run_resolver(records_obs, sc=scorer):
                pool = build_candidate_pool(records_obs)
                logits = sc.score_pool_logits(records_obs, pool)
                probs = tuple((rid, cid, sigmoid(z)) for (rid, cid), z in zip(pool.pairs, logits))
                assignments, abstentions, _ = constrained_cluster(records_obs, probs)
                return type("R", (), {
                    "assignments": assignments,
                    "abstentions": abstentions,
                    "pair_scores": probs,
                })()

            self.assertTrue(audit_permutation_invariance(obs, run_resolver, seed=42))

    def test_splink_fits_deterministically_and_scores_shared_candidates(self):
        train_obs = [project_observable(w.records) for w in self.train_worlds]
        splink_a = SplinkPairScorer.fit(train_obs, seed=101)
        splink_b = SplinkPairScorer.fit(train_obs, seed=101)
        self.assertEqual(splink_a.checkpoint_sha256, splink_b.checkpoint_sha256)

        dev_obs = project_observable(self.dev_worlds[0].records)
        pool = build_candidate_pool(dev_obs)
        logits = splink_a.score_pool_logits(dev_obs, pool)
        self.assertEqual(len(logits), len(pool.pairs))
        self.assertTrue(all(np.isfinite(logits)))

    def test_custom_pytorch_training_loop_reproducibility_and_stability_checks(self):
        cfg = {
            "epochs": 6,
            "batch_size": 128,
            "learning_rate": 0.003,
            "weight_decay": 0.001,
            "grad_clip_norm": 2.0,
            "hard_negative_start_epoch": 2,
            "hard_negative_fraction": 0.35,
            "patience": 5,
            "mlp_hidden_dims": [32, 16],
            "relational_hidden_dim": 24,
            "dropout": 0.10,
        }
        m4_a = train_neural_pair_scorer(self.train_ds, self.dev_ds, use_relational=False, seed=101, config=cfg)
        m4_b = train_neural_pair_scorer(self.train_ds, self.dev_ds, use_relational=False, seed=101, config=cfg)
        self.assertEqual(m4_a.checkpoint_sha256, m4_b.checkpoint_sha256)
        self.assertEqual(m4_a.training_summary["nonfinite_events"], 0)
        self.assertTrue(m4_a.training_summary["hard_negative_mining_train_only"])
        self.assertGreater(m4_a.training_summary["history"][-1]["hard_negatives_mined"], 0)

        m5 = train_neural_pair_scorer(self.train_ds, self.dev_ds, use_relational=True, seed=101, config=cfg)
        self.assertEqual(m5.architecture, "RelationalContextNet")
        self.assertGreater(m5.training_summary["best_dev_pr_auc"], 0.65)

        # Verify numerical-stability guard catches injected NaN feature values immediately.
        bad_X = self.train_ds.X.copy()
        bad_X[0, 0] = np.nan
        bad_ds = PairDataset("train", self.train_ds.world_ids, bad_X, self.train_ds.y, self.train_ds.pairs)
        with self.assertRaises(NumericalStabilityError):
            train_neural_pair_scorer(bad_ds, self.dev_ds, use_relational=False, seed=101, config=cfg)

        # Verify cross-split guard refuses training if train/dev share a world ID.
        dup_dev = PairDataset("dev", (self.train_ds.world_ids[0],), self.dev_ds.X, self.dev_ds.y, self.dev_ds.pairs)
        with self.assertRaisesRegex(ValueError, "strictly disjoint"):
            train_neural_pair_scorer(self.train_ds, dup_dev, use_relational=False, seed=101, config=cfg)

    def test_calibration_risk_coverage_and_cannot_link_constraints(self):
        # Synthetic overconfident logits -> temperature scaling must reduce NLL & Brier.
        rng = np.random.default_rng(7)
        true_p = rng.uniform(0.05, 0.95, size=500)
        labels = (rng.uniform(0.0, 1.0, size=500) < true_p).astype(int).tolist()
        overconf_logits = [float(4.0 * np.log(p / (1.0 - p))) for p in true_p]
        cal = fit_temperature_scaling(overconf_logits, labels)
        self.assertGreater(cal.temperature, 1.5)
        self.assertLess(cal.post_nll, cal.pre_nll)
        self.assertLess(cal.post_brier, cal.pre_brier)
        m = calibration_metrics([cal.calibrate_logit(z) for z in overconf_logits], labels)
        self.assertEqual(m["count"], 500)

        preds = [(0.95, 0.80, True)] * 60 + [(0.65, 0.20, True)] * 20 + [(0.52, 0.02, False)] * 20
        rc = compute_risk_coverage_curve(preds)
        self.assertLess(rc["aurc"], 0.05)
        thresholds = select_thresholds_on_calibration(preds, target_risk=0.02, matched_coverages=(0.75, 0.85))
        self.assertLessEqual(thresholds["risk_guarded"].calibration_risk, 0.02)
        self.assertGreaterEqual(thresholds["risk_guarded"].calibration_coverage, 0.75)

        # Verify constrained_cluster enforces cross-tenant cannot-link and distinct-CRM cannot-link.
        world = self.dev_worlds[0]
        obs = project_observable(world.records)
        crms = [r for r in obs if r.kind == "crm"]
        t0_crms = [r for r in crms if r.tenant == crms[0].tenant]
        t1_crms = [r for r in crms if r.tenant != crms[0].tenant]
        rec_t0 = next(r for r in obs if r.kind != "crm" and r.tenant == t0_crms[0].tenant)
        # Attempt illegal cross-tenant link and CRM-to-CRM merge.
        illegal_pairs = [
            (rec_t0.id, t1_crms[0].id, 0.99),
            (t0_crms[0].id, t0_crms[1].id, 0.99),
        ]
        assignments, abstentions, _ = constrained_cluster(
            obs,
            illegal_pairs,
            threshold=AbstentionThreshold(0.5, 0.05, "test"),
            abstain=True,
            enforce_constraints=True,
        )
        self.assertIn(rec_t0.id, abstentions)
        self.assertNotEqual(assignments[t0_crms[0].id], assignments[t0_crms[1].id])
        self.assertTrue(torch.isfinite(torch.tensor(cal.temperature)))


if __name__ == "__main__":
    unittest.main()
