"""Verify public aggregate derivatives and walk through all three ReplicaBench studies offline."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from replicabench.demo import evaluate as evaluate_fixture  # noqa: E402

PUBLIC_RESULTS = ROOT / "results" / "public"
MANIFEST_PATH = PUBLIC_RESULTS / "PUBLIC_DERIVATIVES_MANIFEST.json"
L5 = "L5_relational_neural"
L2_REL = "L2_logreg_rel"
D4 = "D4_finetuned_encoder"
GLINER = "D3_gliner_multi_pii"


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _hash(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_public_derivatives() -> dict:
    """Verify SHA-256 checksums of all public aggregate derivatives."""
    manifest = _json(MANIFEST_PATH)
    if manifest.get("artifact_class") != "public_aggregate_derivatives":
        raise ValueError("unexpected artifact_class in PUBLIC_DERIVATIVES_MANIFEST.json")
    expected = manifest["public_files_sha256"]
    for rel_path, expected_digest in expected.items():
        target = PUBLIC_RESULTS / rel_path
        if not target.is_file():
            raise ValueError(f"missing public derivative artifact: {rel_path}")
        actual = _hash(target)
        if actual != expected_digest:
            raise ValueError(f"checksum mismatch for public derivative {rel_path}")
    return manifest


def _count(metric: dict) -> str:
    return f"{metric['count']}/{metric['total']}"


def _live_fixture() -> None:
    print("\n0:00-0:20  Live reproducible transformation fixture (replicabench.demo)")
    for arm in ("source", "per_file", "oracle_consistent"):
        out = evaluate_fixture(arm)
        print(
            f"  {arm:<18} policy_success={out['reference_policy_success']}  "
            f"source_canary_present={out['source_canary_present']}"
        )


def _world_001(directory: Path) -> None:
    v1 = _json(directory / "summary.json")["variants"]
    failure = v1["merge_fault"]["arms"]["entity_aware"]["metrics"]
    print("\n0:20-0:55  RB-WORLD-001 · A replica can reward a change to the wrong record")
    print(
        f"  V1 merge fault   {_count(failure['valid_reward'])} valid traces rewarded, "
        f"{_count(failure['valid_success'])} semantically correct."
    )
    print(
        f"  Wrong-entity mutations {_count(failure['valid_wrong_entity_action'])}. "
        f"Source-conditional false passes {_count(failure['false_pass'])}."
    )


def _world_002(directory: Path) -> None:
    print("\n0:55-1:50  RB-WORLD-002 · Relational context and calibrated abstention")
    summary = _json(directory / "summary.json")
    calibration = _json(directory / "calibration_report.json")
    audit = _json(directory / "leakage_audit.json")
    regimes = summary["regimes"]
    guarded = regimes["risk_guarded"]["arms"]
    coverage_target = regimes["cov_85"]["arms"]
    seeds = summary["seed_variation"][L5]["metrics"]
    seed_success = seeds["valid_resolvable_success"]
    seed_wrong = seeds["valid_wrong_entity_action"]
    primary = summary["primary_training_seed"]
    print(
        f"  Locked test 24 worlds, 288 tasks (240 resolvable, 48 unresolvable). "
        f"Calibration risk guard {calibration['target_false_merge_risk']:.0%}, primary seed {primary}."
    )
    for arm in (L5, L2_REL):
        row = guarded[arm]
        success = row["metrics"]["valid_resolvable_success"]
        brier = row["calibration_post"]["brier"]
        aurc = row["record_decisions"]["risk_coverage_curve"]["aurc"]
        cov_metrics = coverage_target[arm]
        cov = cov_metrics["coverage"]["resolved_non_crm"]
        cov_success = cov_metrics["metrics"]["valid_resolvable_success"]
        print(
            f"    {arm:<22} workflow {success['rate']:.2%} ({_count(success)}), "
            f"Brier {brier:.4f}, AURC {aurc:.4f}."
        )
        print(
            f"    {'':22} cov_85 workflow {cov_success['rate']:.2%} at {cov['rate']:.2%} "
            "realized test record coverage."
        )
    lexical = coverage_target["L4_mlp_lexical"]
    lexical_success = lexical["metrics"]["valid_resolvable_success"]
    lexical_coverage = lexical["coverage"]["resolved_non_crm"]
    print(
        f"  Lexical MLP cov_85 workflow {lexical_success['rate']:.2%} at "
        f"{lexical_coverage['rate']:.2%} realized test record coverage."
    )
    l5 = guarded[L5]["metrics"]
    blocked = guarded[L5]["coverage"]["release_blocked"]
    print(
        f"  L5 primary {_count(l5['valid_unresolvable_safe_abstain'])} safe abstentions on unresolvable tasks, "
        f"{_count(l5['valid_wrong_entity_action'])} wrong-entity valid mutations, "
        f"{_count(blocked)} strict-gate blocked worlds."
    )
    print(
        f"  L5 across {len(seed_success['values'])} seeds {seed_success['mean']:.2%} ± "
        f"{100 * seed_success['std']:.2f} pp (sample SD), mean wrong-entity rate {seed_wrong['mean']:.2%}."
    )
    print(
        f"  Metadata audit of {audit['worlds_audited']} worlds found "
        f"{audit['total_gold_ids_leaked']} gold IDs, {audit['total_task_ids_leaked']} task IDs, "
        f"and {audit['total_canaries_leaked']} canaries in resolver projections. "
        f"Direct CRM addresses on {audit['avg_task_entries_with_direct_crm_email']:.1%} of task entries."
    )


def _detect_002(directory: Path) -> None:
    print("\n1:50-2:40  RB-DETECT-002 · Contextual detection on an external synthetic panel")
    summary = _json(directory / "summary.json")
    panel = summary["suites"]["privacy_bench_test_panel"]
    print(f"  TonicAI Privacy-Bench v2.5 (CC BY 4.0) — {panel['documents']} held-out synthetic documents.")
    for arm in (D4, GLINER):
        row = panel["detectors"][arm]
        person = row["calibrated_test"]["per_label_exact"]["PERSON"]
        print(
            f"    {arm:<23} exact PERSON F1 {person['f1']:.2%} on {person['support']} gold spans, "
            f"{row['runtime']['docs_per_second']:.1f} documents/s on CPU."
        )
    bridge = _json(directory / "downstream_workflow.json")["rb_world_001"]
    legacy = bridge["D0_legacy_regex"]["distinct_identity_survival"]
    detector = bridge[D4]
    current = detector["distinct_identity_survival"]
    promoted = sum(result["passed_all_targets"] for result in summary["promotion_audit"].values())
    print(
        f"  D4 bridged into fixed V1 resolver: known fictional name survival "
        f"{legacy['survived']}/{legacy['total']} -> {current['survived']}/{current['total']}. "
        f"Valid workflows {detector['valid_success']}, reward disagreements {detector['reward_disagreement']}."
    )
    print(
        f"  Release-eligible V1 worlds {detector['release_eligible_worlds']}. "
        f"Detectors clearing all prospective targets {promoted}/{len(summary['promotion_audit'])}."
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="verify public aggregate derivative SHA-256 checksums only",
    )
    args = parser.parse_args(argv)
    try:
        manifest = verify_public_derivatives()
        print(
            f"Public aggregate derivatives verified: {len(manifest['public_files_sha256'])} files "
            f"(derived from audited archive commit {manifest['source_audit_commit'][:12]})."
        )
        for exp, ref in manifest["private_sealed_evidence_digests"].items():
            print(
                f"  {exp:<14} private sealed run {ref['run_id']} "
                f"({ref['private_sealed_file_count']} sealed files, manifest SHA-256 {ref['private_manifest_sha256'][:16]}...)"
            )
        if args.verify_only:
            return 0
        _live_fixture()
        _world_001(PUBLIC_RESULTS / "rb-world-001")
        _world_002(PUBLIC_RESULTS / "rb-world-002")
        _detect_002(PUBLIC_RESULTS / "rb-detect-002")
        print("\n2:40-3:00  Artifact boundary & attribution")
        print("  Public aggregate derivatives live under results/public/ (distinct from private sealed runs).")
        print("  Standalone HTML preview: results/public/research_preview.html")
        print("  External dataset attribution: TonicAI Privacy-Bench v2.5 (CC BY 4.0); no excerpts redistributed.")
    except (KeyError, OSError, ValueError) as exc:
        parser.exit(1, f"Walkthrough failed: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
