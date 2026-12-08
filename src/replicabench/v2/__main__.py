"""Command-line entry point for RB-WORLD-002 experiments, verification, and reporting."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from .report import generate_report_v2
from .runner import run_dev_calibration_study, run_experiment_v2, verify_run_v2
from .world import FAMILIES_V2, PROFILES_V2, export_world_v2, generate_world_v2


def build_parser() -> argparse.ArgumentParser:
    cli = argparse.ArgumentParser(prog="python -m replicabench.v2")
    sub = cli.add_subparsers(dest="command", required=True)

    gen = sub.add_parser("generate", help="generate and export a V2 adversarial enterprise world")
    gen.add_argument("--seed", type=int, required=True)
    gen.add_argument("--split", choices=tuple(FAMILIES_V2), default="train")
    gen.add_argument("--profile", choices=tuple(PROFILES_V2), default="standard")
    gen.add_argument("--tasks", type=int, default=12)
    gen.add_argument("--output", type=Path, required=True)

    dev = sub.add_parser("dev-study", help="run train/dev/calibration study without touching locked test")
    dev.add_argument("--config", type=Path, default=Path("configs/rb-world-002.json"))
    dev.add_argument("--output", type=Path, required=True)

    run = sub.add_parser("run", help="execute complete RB-WORLD-002 tournament and seal results")
    run.add_argument("--config", type=Path, default=Path("configs/rb-world-002.json"))
    run.add_argument("--output", type=Path, required=True)

    ver = sub.add_parser("verify", help="verify SHA-256 seal and optionally compare replay")
    ver.add_argument("--run", type=Path, required=True)
    ver.add_argument("--compare", type=Path)

    rep = sub.add_parser("report", help="render HTML dashboard and Markdown error atlas from sealed run")
    rep.add_argument("--run", type=Path, required=True)
    rep.add_argument("--output", type=Path, required=True)
    return cli


def main(argv: list[str] | None = None) -> int:
    cli = build_parser()
    args = cli.parse_args(argv)
    try:
        if args.command == "generate":
            world = generate_world_v2(args.seed, args.split, args.tasks, args.profile)
            export_world_v2(world.records, args.output)
            result = {"output": str(args.output), "world_id": world.world_id, "records": len(world.records)}
        elif args.command == "dev-study":
            result = run_dev_calibration_study(args.config, args.output)
        elif args.command == "run":
            result = run_experiment_v2(args.config, args.output)
        elif args.command == "verify":
            result = verify_run_v2(args.run, compare=args.compare)
        else:
            verify_run_v2(args.run)
            dash, atlas = generate_report_v2(args.run, args.output)
            result = {"dashboard": str(dash), "error_atlas": str(atlas)}
    except (KeyError, OSError, ValueError) as exc:
        cli.exit(1, f"{exc}\n")
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
