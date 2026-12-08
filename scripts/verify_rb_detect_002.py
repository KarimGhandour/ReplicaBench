#!/usr/bin/env python3
"""Verify the SHA-256 seal and artifact inventory of an RB-DETECT-002 run directory."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys


def file_hash(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_detect_run(directory: Path) -> dict[str, object]:
    seal_path = directory / "SEAL.sha256"
    manifest_path = directory / "manifest.json"
    if not seal_path.is_file() or not manifest_path.is_file():
        raise ValueError(f"missing SEAL.sha256 or manifest.json in {directory}")
    expected_seal = seal_path.read_text(encoding="ascii").strip()
    actual_seal = file_hash(manifest_path)
    if actual_seal != expected_seal:
        raise ValueError(f"manifest seal mismatch: expected {expected_seal}, got {actual_seal}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("experiment_id") != "RB-DETECT-002":
        raise ValueError("manifest experiment_id is not RB-DETECT-002")
    expected_files = set(manifest["files"]) | {"manifest.json", "SEAL.sha256"}
    actual_files = {p.name for p in directory.iterdir()}
    if actual_files != expected_files:
        raise ValueError(
            f"run inventory mismatch: missing={expected_files - actual_files}, extra={actual_files - expected_files}"
        )
    for name, expected_digest in manifest["files"].items():
        artifact = directory / name
        if artifact.is_symlink() or not artifact.is_file():
            raise ValueError(f"artifact must be a regular file: {name}")
        actual_digest = file_hash(artifact)
        if actual_digest != expected_digest:
            raise ValueError(f"artifact SHA-256 mismatch for {name}")
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify sealed RB-DETECT-002 evidence directory.")
    parser.add_argument("--run", type=Path, default=Path("results/rb-detect-002"))
    args = parser.parse_args(argv)
    try:
        manifest = verify_detect_run(args.run)
    except (OSError, ValueError, KeyError) as exc:
        print(f"VERIFICATION FAILED: {exc}", file=sys.stderr)
        return 1
    print(json.dumps({"verified": True, "run_dir": str(args.run), "run_id": manifest["run_id"], "files": len(manifest["files"])}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
