"""Command-line entry point for CPU experiments and review artifacts."""

import argparse
import json
from pathlib import Path
import sys

from replicabench.report import generate_report
from replicabench.runner import ARMS, run_experiment, verify_run
from replicabench.transform import transform
from replicabench.world import FAMILIES, PROFILES, export_world, generate_world


def parser():
    cli = argparse.ArgumentParser(prog="python -m replicabench")
    commands = cli.add_subparsers(dest="command", required=True)
    for name in ("generate", "transform"):
        action = commands.add_parser(name, help=f"{name} a fictional world and export its records")
        action.add_argument("--seed", type=int, required=True)
        action.add_argument("--split", choices=tuple(FAMILIES), default="train")
        action.add_argument("--profile", choices=PROFILES, default="standard")
        action.add_argument("--tasks", type=int, default=10)
        action.add_argument("--output", type=Path, required=True)
        if name == "transform":
            action.add_argument("--arm", choices=ARMS, required=True)
    run = commands.add_parser("run", aliases=["evaluate"], help="execute and seal an experiment")
    run.add_argument("--config", type=Path, default=Path("configs/rb-world-001.json"))
    run.add_argument("--output", type=Path, required=True)
    verify = commands.add_parser("verify", aliases=["validate"], help="check the run seal and hashes")
    verify.add_argument("--run", type=Path, required=True)
    verify.add_argument("--compare", type=Path, help="compare deterministic evidence against another run")
    report = commands.add_parser("report", help="render the HTML dashboard and Markdown error atlas")
    report.add_argument("--run", type=Path, required=True)
    report.add_argument("--output", type=Path, required=True)
    return cli


def main(argv=None):
    cli = parser()
    args = cli.parse_args(argv)
    try:
        if args.command in {"generate", "transform"}:
            world = generate_world(args.seed, args.split, args.tasks, args.profile)
            records = world.records
            if args.command == "transform":
                observations = {"truth": world.truth} if args.arm == "oracle_consistent" else {}
                records = transform(records, args.arm, **observations).records
            export_world(records, args.output)
            result = {"output": str(args.output), "world_id": world.world_id, "records": len(records)}
        elif args.command in {"run", "evaluate"}:
            result = run_experiment(args.config, args.output)
        elif args.command in {"verify", "validate"}:
            result = verify_run(args.run, compare=args.compare)
        else:
            verify_run(args.run)
            dashboard, atlas = generate_report(args.run, args.output)
            result = {"dashboard": str(dashboard), "error_atlas": str(atlas)}
    except (KeyError, OSError, ValueError) as error:
        cli.exit(1, f"{error}\n")
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
