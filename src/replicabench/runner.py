"""Execute a frozen CPU experiment and publish a sealed run directory."""

from dataclasses import asdict
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import shutil
import sqlite3
import subprocess
import sys
import tempfile
from time import perf_counter, process_time
from uuid import uuid4

from replicabench.evaluation import evaluate_world, iter_errors, prepare_source, summarize
from replicabench.transform import ARMS
from replicabench.world import FAMILIES, PROFILES, generate_world

VARIANTS = (
    "controlled", "end_to_end", "no_fuzzy", "no_constraints", "no_abstention",
    "split_fault", "merge_fault",
)
FILES = {
    "configuration.json", "split_manifest.json", "world_events.jsonl",
    "errors.jsonl", "summary.json", "ledger.jsonl",
}


def json_bytes(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def write_json(path, data):
    path.write_bytes(json_bytes(data) + b"\n")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def file_hash(path):
    with path.open("rb") as stream:
        digest = sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
        return digest.hexdigest()


def timestamp():
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def load_configuration(path):
    config = read_json(path)
    required = {
        "schema_version", "experiment_id", "task_count", "bootstrap_seed",
        "bootstrap_repetitions", "fault_rate", "splits", "families", "profiles", "variants",
    }
    if not isinstance(config, dict) or set(config) != required or config["schema_version"] != 1:
        raise ValueError("expected the complete version 1 experiment configuration")
    if not isinstance(config["experiment_id"], str) or not config["experiment_id"]:
        raise ValueError("experiment ID must be a nonempty string")
    for key in ("task_count", "bootstrap_repetitions", "bootstrap_seed"):
        if type(config[key]) is not int or config[key] <= 0:
            raise ValueError(f"{key} must be a positive integer")
    rate = config["fault_rate"]
    if type(rate) not in (int, float) or not 0 < rate <= 1:
        raise ValueError("fault_rate must be in (0, 1]")
    expected_families = {split: list(families) for split, families in FAMILIES.items()}
    if (not isinstance(config["splits"], dict) or set(config["splits"]) != set(FAMILIES)
            or config["families"] != expected_families):
        raise ValueError("the config must use the six frozen families in their assigned splits")
    seeds = []
    for split in FAMILIES:
        partition = config["splits"][split]
        if not isinstance(partition, list) or not partition:
            raise ValueError(f"{split} requires an explicit nonempty seed list")
        if any(type(seed) is not int or seed < 0 for seed in partition):
            raise ValueError("each world seed must be a nonnegative integer")
        seeds.extend(partition)
    if len(seeds) != len(set(seeds)):
        raise ValueError("world seeds must be unique across splits")
    for name, allowed in (("profiles", PROFILES), ("variants", VARIANTS)):
        values = config[name]
        if (not isinstance(values, list) or not values or
                any(not isinstance(value, str) or value not in allowed for value in values) or
                len(set(values)) != len(values)):
            raise ValueError(f"{name} must be an ordered list of distinct supported values")
    if "controlled" not in config["variants"]:
        raise ValueError("the controlled comparison is required")
    return config


def matrix(variant, fault_rate):
    if variant in {"controlled", "end_to_end"}:
        detector = "controlled" if variant == "controlled" else "end_to_end"
        return [(arm, detector, {}) for arm in ARMS]
    options = {
        "no_fuzzy": {"fuzzy": False},
        "no_constraints": {"constraints": False},
        "no_abstention": {"abstain": False},
        "split_fault": {"fault": "split", "fault_rate": fault_rate},
        "merge_fault": {"fault": "merge", "fault_rate": fault_rate},
    }
    return [("entity_aware", "controlled", options[variant])]


def source_provenance():
    files = sorted(Path(__file__).parent.glob("*.py"))
    digest = sha256(json_bytes({file.name: file_hash(file) for file in files})).hexdigest()
    parent = Path(__file__).resolve().parents[2]
    try:
        git_commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=parent, text=True, stderr=subprocess.DEVNULL,
        ).strip()
        tracked_changes = subprocess.check_output(
            ["git", "status", "--porcelain", "--", "src", "configs"], cwd=parent, text=True,
        )
    except (FileNotFoundError, subprocess.CalledProcessError):
        return digest, None, None
    return digest, git_commit, bool(tracked_changes)


def peak_rss_bytes():
    try:
        import resource
    except ImportError:
        return None
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == "darwin" else peak * 1024


def build_split_manifest(config):
    worlds = []
    partitions = {}
    record_ids = set()
    entity_ids = set()
    tenants = set()
    task_ids = set()
    for split, families in FAMILIES.items():
        entries = []
        for index, seed in enumerate(config["splits"][split]):
            profile = config["profiles"][index % len(config["profiles"])]
            world = generate_world(seed, split, config["task_count"], profile)
            world_tenants = {record.tenant for record in world.records}
            world_entities = set(world.truth.values())
            world_record_ids = {record.id for record in world.records}
            world_task_ids = {task.id for task in world.tasks}
            if (len(world_record_ids) != len(world.records) or
                    len(world_task_ids) != config["task_count"] or
                    len(world.tasks) != config["task_count"] or
                    set(world.truth) != world_record_ids):
                raise ValueError(f"incomplete or duplicate keys in {world.world_id}")
            if (world_tenants & tenants or world_entities & entity_ids or
                    world_record_ids & record_ids or world_task_ids & task_ids):
                raise ValueError(f"world or partition overlap at {world.world_id}")
            if any(task.family not in families for task in world.tasks):
                raise ValueError(f"task family violates partition at {world.world_id}")
            tenants.update(world_tenants)
            entity_ids.update(world_entities)
            record_ids.update(world_record_ids)
            task_ids.update(world_task_ids)
            entries.append({
                "seed": seed, "world_id": world.world_id, "profile": profile,
                "tenants": sorted(world_tenants), "records": len(world.records),
                "entities": len(world_entities), "tasks": len(world.tasks),
                "world_sha256": sha256(json_bytes(asdict(world))).hexdigest(),
            })
            worlds.append(world)
        partitions[split] = {"families": list(families), "worlds": entries}
    return {"schema_version": 1, "partitions": partitions}, worlds


def write_events(path, rows):
    with path.open("wb") as stream:
        for row in rows:
            stream.write(json_bytes(row) + b"\n")


def semantic_hash(path):
    digest = sha256()
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            event = json.loads(line)
            event.pop("resources", None)
            digest.update(json_bytes(event) + b"\n")
    return digest.hexdigest()


def failure_log(output, run_id, started, error):
    name = f"{output.name}.failed-{run_id}.json"
    with (output.parent / name).open("xb") as stream:
        stream.write(json_bytes({
            "run_id": run_id, "started_utc": started, "failed_utc": timestamp(),
            "status": "failed", "error_type": type(error).__name__,
        }) + b"\n")


def run_experiment(config_path, output):
    config = load_configuration(config_path)
    output = output.resolve()
    if output.exists():
        raise FileExistsError(f"experiment directory already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f".{output.name}-", dir=output.parent))
    started = timestamp()
    started_wall = perf_counter()
    started_cpu = process_time()
    run_id = uuid4().hex
    try:
        split_manifest, worlds = build_split_manifest(config)
        digest, commit, source_dirty = source_provenance()
        write_json(stage / "configuration.json", config)
        write_json(stage / "split_manifest.json", split_manifest)
        events = []
        for world in worlds:
            source = prepare_source(world)
            for variant in config["variants"]:
                for arm, detector, options in matrix(variant, config["fault_rate"]):
                    events.append(evaluate_world(
                        world, arm, detector=detector, options=options, variant=variant, source=source,
                    ))
        write_events(stage / "world_events.jsonl", events)
        write_events(stage / "errors.jsonl", iter_errors(events))
        summary = summarize(
            events, seed=config["bootstrap_seed"], repetitions=config["bootstrap_repetitions"],
        )
        write_json(stage / "summary.json", summary)
        runtime = {
            "python": platform.python_version(), "sqlite": sqlite3.sqlite_version,
            "platform": platform.platform(), "cpu_count": os.cpu_count(),
            "pid_peak_rss_bytes": peak_rss_bytes(),
            "elapsed_seconds": perf_counter() - started_wall,
            "cpu_seconds": process_time() - started_cpu,
            "dependencies": [], "gpu_jobs": 0, "paid_api_calls": 0,
        }
        finished = timestamp()
        write_events(stage / "ledger.jsonl", [
            {"event": "started", "run_id": run_id, "utc": started},
            {"event": "completed", "run_id": run_id, "utc": finished,
             "worlds": len(worlds), "world_arm_events": len(events)},
        ])
        manifest = {
            "schema_version": 1, "run_id": run_id, "experiment_id": config["experiment_id"],
            "started_utc": started, "finished_utc": finished, "runtime": runtime,
            "configuration_sha256": sha256(json_bytes(config)).hexdigest(),
            "split_manifest_sha256": file_hash(stage / "split_manifest.json"),
            "semantic_events_sha256": semantic_hash(stage / "world_events.jsonl"),
            "code_sha256": digest, "git_commit": commit, "source_dirty": source_dirty,
            "world_count": len(worlds), "task_count": sum(len(world.tasks) for world in worlds),
            "world_arm_events": len(events),
            "files": {name: file_hash(stage / name) for name in sorted(FILES)},
        }
        write_json(stage / "manifest.json", manifest)
        (stage / "SEAL.sha256").write_text(file_hash(stage / "manifest.json") + "\n", encoding="ascii")
        verify_run(stage)
        # Every completed target is a nonempty directory, which rename cannot replace.
        stage.rename(output)
        return manifest
    except (Exception, KeyboardInterrupt) as error:
        try:
            failure_log(output, run_id, started, error)
        except OSError:
            # A filesystem failure can also prevent recording the failure.
            pass
        raise
    finally:
        if stage.exists():
            shutil.rmtree(stage)


def verify_run(directory, *, compare=None):
    expected = FILES | {"manifest.json", "SEAL.sha256"}
    if {entry.name for entry in directory.iterdir()} != expected:
        raise ValueError("run directory differs from the sealed inventory")
    artifacts = (directory / name for name in expected)
    if any(artifact.is_symlink() or not artifact.is_file() for artifact in artifacts):
        raise ValueError("run artifacts must be regular files")
    seal = (directory / "SEAL.sha256").read_text(encoding="ascii").strip()
    if file_hash(directory / "manifest.json") != seal:
        raise ValueError("manifest seal mismatch")
    manifest = read_json(directory / "manifest.json")
    if manifest["schema_version"] != 1 or set(manifest["files"]) != FILES:
        raise ValueError("unsupported version or incomplete artifact inventory")
    for name, digest in manifest["files"].items():
        file = directory / name
        if file_hash(file) != digest:
            raise ValueError(f"artifact digest mismatch: {name}")
    config = load_configuration(directory / "configuration.json")
    if sha256(json_bytes(config)).hexdigest() != manifest["configuration_sha256"]:
        raise ValueError("configuration digest mismatch")
    if manifest["split_manifest_sha256"] != manifest["files"]["split_manifest.json"]:
        raise ValueError("split manifest digest mismatch")
    if semantic_hash(directory / "world_events.jsonl") != manifest["semantic_events_sha256"]:
        raise ValueError("semantic event digest mismatch")
    if compare is not None:
        previous = verify_run(compare)
        for key in ("configuration_sha256", "split_manifest_sha256", "semantic_events_sha256"):
            if previous[key] != manifest[key]:
                raise ValueError(f"replayed run differs on {key}")
        if previous["files"]["errors.jsonl"] != manifest["files"]["errors.jsonl"]:
            raise ValueError("replayed run differs on error cases")
    return manifest
