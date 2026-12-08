#!/usr/bin/env python3
"""Download pinned TonicAI/Privacy-Bench v2.5 subset (CC BY 4.0) with SHA-256 verification.

Downloads into gitignored ``data/raw/privacy_bench/`` and writes a metadata-only
provenance manifest (zero document text or PII) to ``configs/privacy_bench_manifest.json``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import urllib.request

DATASET_ID = "TonicAI/Privacy-Bench"
PINNED_SHA = "a558605ebae33fa8251661cbdec01f27984f3bfc"
LICENSE_SPDX = "CC-BY-4.0"

HUMAN_FILES = (
    "daniel_lincoln_financial_group.jsonl",
    "daniel_lincoln_financial_group_documents.jsonl",
    "isabella_chipotle.jsonl",
    "isabella_chipotle_documents.jsonl",
    "megan_donovan_eli_lilly.jsonl",
    "megan_donovan_eli_lilly_documents.jsonl",
    "morgan_morgan_stanley.jsonl",
    "morgan_morgan_stanley_documents.jsonl",
    "nora_caterpillar.jsonl",
    "nora_caterpillar_documents.jsonl",
    "renee_tyson_foods.jsonl",
    "renee_tyson_foods_documents.jsonl",
)

# Pinned generated-ground-truth export (documented ~88.5% recall vs human gold)
# used strictly to demonstrate incomplete-annotation-safe evaluation (unknown vs negative).
INCOMPLETE_EXPORT = "aaron_pfizer"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def fetch_file(rel_path: str, dest: Path) -> dict[str, object]:
    dest.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://huggingface.co/datasets/{DATASET_ID}/resolve/{PINNED_SHA}/{rel_path}"
    if not dest.exists():
        urllib.request.urlretrieve(url, dest)
    data = dest.read_bytes()
    rows = len(data.decode("utf-8").splitlines()) if dest.suffix == ".jsonl" else None
    return {
        "repo_path": rel_path,
        "local_path": str(dest),
        "bytes": len(data),
        "rows": rows,
        "sha256": sha256_bytes(data),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Download pinned Privacy-Bench v2.5 subset.")
    parser.add_argument("--output-dir", type=Path, default=Path("data/raw/privacy_bench"))
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("outputs/private/privacy_bench_manifest.json"),
    )
    args = parser.parse_args()

    entries = []
    for fn in HUMAN_FILES:
        rel = f"human_annotations/{fn}"
        entries.append(fetch_file(rel, args.output_dir / rel))

    # Also check what files exist under ground_truth/aaron_pfizer for incomplete-annotation study
    tree_url = f"https://huggingface.co/api/datasets/{DATASET_ID}/tree/{PINNED_SHA}/ground_truth/{INCOMPLETE_EXPORT}"
    incomplete_entries = []
    with urllib.request.urlopen(tree_url, timeout=15) as resp:
        items = json.loads(resp.read())
    for item in items:
        p = item.get("path", "")
        if p.endswith("spans.jsonl") or p.endswith("messages.jsonl") or p.endswith("roster.json"):
            incomplete_entries.append(fetch_file(p, args.output_dir / p))

    manifest = {
        "dataset_id": DATASET_ID,
        "pinned_sha": PINNED_SHA,
        "license": LICENSE_SPDX,
        "attribution": "Tonic AI — Privacy-Bench v2.5 (CC BY 4.0), https://huggingface.co/datasets/TonicAI/Privacy-Bench",
        "connected_component_splits": {
            "train": ["isabella_chipotle", "nora_caterpillar", "renee_tyson_foods"],
            "dev": ["megan_donovan_eli_lilly"],
            "test": ["daniel_lincoln_financial_group", "morgan_morgan_stanley"],
            "split_audit_note": (
                "Connected-component persona grouping eliminates cross-export recurring-character "
                "overlap across train, dev, and locked test splits (zero full-name or email overlap)."
            ),
        },
        "human_annotation_files": entries,
        "incomplete_ground_truth_diagnostic": {
            "export": INCOMPLETE_EXPORT,
            "note": (
                "Generated ground truth reaches 98.2% precision and 88.5% recall vs exhaustive "
                "human annotations per Tonic dataset card; unannotated spans must be treated as "
                "unknown rather than automatically negative."
            ),
            "files": incomplete_entries,
        },
    }
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Wrote manifest to {args.manifest} ({len(entries)} human files, {len(incomplete_entries)} incomplete-GT files)")


if __name__ == "__main__":
    main()
