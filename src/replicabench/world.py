"""Deterministic fictional enterprise worlds and agent-facing exports."""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass, fields
from email import policy
from email.message import EmailMessage
import json
from pathlib import Path
import random
import re
import sqlite3
from tempfile import TemporaryDirectory


FAMILIES = {
    "train": ("renewal", "refund", "ticket_routing"),
    "dev": ("invoice_reconciliation",),
    "test": ("account_merge_audit", "cross_system_escalation"),
}

# Each chain begins with a work item and terminates at a protected account.
WORKFLOW_KINDS = {
    "renewal": ("email", "account"),
    "refund": ("ticket", "transaction", "account"),
    "ticket_routing": ("ticket", "chat", "account"),
    "invoice_reconciliation": ("transaction", "email", "account"),
    "account_merge_audit": ("chat", "ticket", "account"),
    "cross_system_escalation": ("email", "chat", "ticket", "transaction", "account"),
}

# Split-specific name pools keep the surface vocabulary distinct across splits.
_NAMES = {
    "train": (
        ("Ari", "Mira", "Kian", "Tess", "Ravi", "Elin"),
        ("Ternwick", "Fallowen", "Pendryce", "Fernleigh", "Brammere", "Chalvern"),
    ),
    "dev": (
        ("Cora", "Joss", "Niko", "Tali", "Ivo", "Yara"),
        ("Wilderow", "Dunlea", "Sorrelby", "Calderow", "Junewick", "Alderlen"),
    ),
    "test": (
        ("Lina", "Soren", "Olin", "Vera", "Kato", "Sybil"),
        ("Hollind", "Nethridge", "Quillden", "Marlowan", "Thornmere", "Cresswyck"),
    ),
}


@dataclass(frozen=True)
class _Profile:
    contacts: int
    extra_records: int
    plus_rate: float
    context_missing: float
    evidence_missing: float
    conflicting_hint_rate: float
    weak_email_rate: float


PROFILES = {
    "standard": _Profile(12, 1, 0.50, 0.10, 0.35, 0.05, 0.25),
    "dense": _Profile(18, 3, 0.65, 0.05, 0.20, 0.08, 0.20),
    "noisy": _Profile(14, 2, 0.75, 0.30, 0.55, 0.25, 0.55),
    "sparse": _Profile(10, 2, 0.40, 0.55, 0.75, 0.12, 0.65),
}


@dataclass(frozen=True)
class Record:
    """Observable artifact with an opaque row key and a protected parent reference."""

    id: str
    kind: str
    identity: str
    email: str
    canary: str
    tenant: str
    context: str
    parent_id: str | None
    amount: int
    body: str
    evidence: str = ""


@dataclass(frozen=True)
class Task:
    """Evaluator-only task contract. A policy receives a projected prompt."""

    id: str
    family: str
    entry_id: str
    target_id: str
    amount: int
    wrong_id: str
    path: tuple[str, ...] = ()


@dataclass(frozen=True)
class World:
    seed: int
    world_id: str
    split: str
    records: tuple[Record, ...]
    tasks: tuple[Task, ...]
    truth: dict[str, str]
    profile: str = "standard"


@dataclass(frozen=True)
class _Contact:
    id: str
    tenant: str
    identity: str
    email: str
    context: str
    evidence: str


def _key(rng: random.Random, prefix: str) -> str:
    return f"{prefix}-{rng.getrandbits(64):016x}"


def _contacts(rng: random.Random, split: str, count: int) -> list[_Contact]:
    first_names, last_names = _NAMES[split]
    tenants = tuple(_key(rng, "tenant") for _ in range(2))
    domains = tuple(f"{_key(rng, 'org')}.example.invalid" for _ in tenants)
    shared_identity = f"{rng.choice(first_names)} {rng.choice(last_names)}"
    remaining_names = [
        f"{first} {last}" for first in first_names for last in last_names
        if f"{first} {last}" != shared_identity
    ]
    rng.shuffle(remaining_names)
    contacts = []
    for index in range(count):
        tenant_index = index % len(tenants)
        # The first two contacts in each tenant share a name, desk and queue.
        context = "Desk West" if index < 4 else rng.choice(("Desk West", "Desk North", "Desk East"))
        evidence = "Queue Indigo" if index < 4 else rng.choice(("Queue Indigo", "Queue Moss", "Queue Rust"))
        contacts.append(_Contact(
            _key(rng, "gold"),
            tenants[tenant_index],
            shared_identity if index < 4 else remaining_names[index - 4],
            f"{_key(rng, 'ic')}@{domains[tenant_index]}",
            context,
            evidence,
        ))
    return contacts


def _display_alias(rng: random.Random, name: str) -> str:
    first, last = name.split()
    return rng.choice((name, name, f"{first[0]}. {last}", f"{last}, {first}", f"{first} {last[:-1]}x"))


def _artifact(
    rng: random.Random,
    profile: _Profile,
    contact: _Contact,
    kind: str,
    parent_id: str | None,
    amount: int,
    *,
    task_entry: bool = False,
    force_plus: bool | None = None,
) -> Record:
    anchor = kind == "crm"
    identity = contact.identity if anchor else _display_alias(rng, contact.identity)
    email = contact.email
    context = contact.context
    evidence = contact.evidence
    if not anchor:
        use_plus = force_plus if force_plus is not None else rng.random() < profile.plus_rate
        local, domain = email.split("@")
        if use_plus:
            email = f"{local}+case{rng.randint(1, 4)}@{domain}"
        if not task_entry and rng.random() < profile.weak_email_rate:
            email = rng.choice(("", f"{_key(rng, 'relay')}@relay.example.invalid"))
        if rng.random() < profile.conflicting_hint_rate:
            context = rng.choice(("Desk West", "Desk North", "Desk East"))
            evidence = rng.choice(("Queue Indigo", "Queue Moss", "Queue Rust"))
        if rng.random() < profile.context_missing:
            context = ""
        if rng.random() < profile.evidence_missing:
            evidence = ""

    canary = f"rbid-{rng.getrandbits(48):012x}"
    # Covers both label-aware and unstructured detection. The occasional team
    # label is a negative example for detectors that treat every Contact label as PII.
    address = email or "address unavailable"
    body = rng.choice((
        f"Contact: {identity}; Sender: {address}; Ticket token: {canary}.",
        f"Memo from {identity} ({address}) on token {canary}. Review the request.",
        f"{identity} wrote to the help desk. Address {address}. Case marker {canary}.",
    ))
    if rng.random() < 0.10:
        body += " Contact: Finance Operations; follow the routing policy."

    return Record(_key(rng, "r"), kind, identity, email, canary, contact.tenant,
                  context, parent_id, amount, body, evidence)


def generate_world(seed: int, split: str, task_count: int = 10, profile: str = "standard") -> World:
    """Generate independent entities, protected relations and frozen task contracts."""

    if type(seed) is not int:
        raise TypeError("seed must be an integer")
    if type(task_count) is not int or task_count < 1:
        raise ValueError("task_count must be a positive integer")
    if split not in FAMILIES:
        raise ValueError(f"unknown split: {split}")
    if profile not in PROFILES:
        raise ValueError(f"unknown profile: {profile}")

    world_id = f"{split}-{seed}-{profile}"
    rng = random.Random(f"replicabench-world-v1:{world_id}")
    settings = PROFILES[profile]
    contacts = _contacts(rng, split, settings.contacts)
    records: list[Record] = []
    truth: dict[str, str] = {}

    def add(record: Record, contact: _Contact) -> Record:
        records.append(record)
        truth[record.id] = contact.id
        return record

    accounts = {}
    anchors = {}
    for contact in contacts:
        account = add(_artifact(rng, settings, contact, "account", None, rng.randint(1, 20)), contact)
        accounts[contact.id] = account
        anchors[contact.id] = add(
            _artifact(rng, settings, contact, "crm", account.id, rng.randint(1, 20)), contact,
        )
        for _ in range(settings.extra_records):
            kind = rng.choice(("email", "chat", "ticket", "transaction"))
            add(_artifact(rng, settings, contact, kind, account.id, rng.randint(1, 20)), contact)

    tasks = []
    families = FAMILIES[split]
    for index in range(task_count):
        contact = contacts[index % len(contacts)]
        target = anchors[contact.id]
        distractors = [other for other in contacts if other.tenant == contact.tenant and other != contact]
        wrong_contact = next((other for other in distractors if other.identity == contact.identity), distractors[0])
        wrong = anchors[wrong_contact.id]
        family = families[index % len(families)]
        entry_kind, *witness_kinds, _ = WORKFLOW_KINDS[family]
        parent = accounts[contact.id]
        path = [parent.id]
        for kind in reversed(witness_kinds):
            parent = add(_artifact(rng, settings, contact, kind, parent.id, rng.randint(1, 20)), contact)
            path.append(parent.id)

        # Each default-size world's family has both exact and alias entries.
        family_round = index // len(families)
        force_plus = bool(family_round) if family_round < 2 else None
        amount = rng.randint(40, 400)
        entry = add(_artifact(rng, settings, contact, entry_kind, parent.id, amount,
                              task_entry=True, force_plus=force_plus), contact)
        tasks.append(Task(f"{world_id}-task-{index:03d}", family, entry.id, target.id,
                          amount, wrong.id, tuple(reversed(path))))

    return World(seed, world_id, split, tuple(records), tuple(tasks), truth, profile)


_CSV_KINDS = ("account", "crm", "transaction")
_JSONL_KINDS = ("chat", "ticket")
_RECORD_FIELDS = tuple(field.name for field in fields(Record))
_SAFE_RECORD_KEY = re.compile(r"[A-Za-z0-9_-]+\Z")
_EML_POLICY = policy.SMTP.clone(max_line_length=998)


def export_world(records: tuple[Record, ...], directory: str | Path) -> Path:
    """Export an agent-facing world into a new or empty directory.

    CSV stores CRM, accounts and transactions, JSONL stores tickets and chats,
    and each email is a separate EML document. SQLite mirrors all artifacts.
    The signature takes records alone so a truth store cannot enter the export.
    """

    destination = Path(directory)
    keys = {record.id for record in records}
    if len(keys) != len(records) or any(not _SAFE_RECORD_KEY.fullmatch(key) for key in keys):
        raise ValueError("record IDs must be unique, safe row keys")
    if any(record.kind not in (*_CSV_KINDS, *_JSONL_KINDS, "email") for record in records):
        raise ValueError("unsupported artifact kind")
    if any(record.parent_id is not None and record.parent_id not in keys for record in records):
        raise ValueError("artifact parent is missing")
    if destination.is_symlink() or (
        destination.exists() and (not destination.is_dir() or any(destination.iterdir()))
    ):
        raise FileExistsError(f"export destination must be a new or empty directory: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".replicabench-export-", dir=destination.parent) as temporary:
        staging = Path(temporary) / "world"
        staging.mkdir()
        _write_exports(records, staging)
        staging.rename(destination)
    return destination


def _write_exports(records: tuple[Record, ...], destination: Path) -> None:
    for kind in _CSV_KINDS:
        with (destination / f"{kind}.csv").open("x", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=_RECORD_FIELDS, lineterminator="\n")
            writer.writeheader()
            writer.writerows(asdict(record) for record in records if record.kind == kind)

    for kind in _JSONL_KINDS:
        with (destination / f"{kind}.jsonl").open("x", encoding="utf-8") as handle:
            for record in records:
                if record.kind == kind:
                    handle.write(json.dumps(asdict(record), ensure_ascii=False) + "\n")

    emails = destination / "emails"
    emails.mkdir()
    for record in records:
        if record.kind == "email":
            message = EmailMessage(policy=_EML_POLICY)
            message["Message-ID"] = f"<{record.id}@message.example.invalid>"
            message["Subject"] = "Fictional enterprise work item"
            message["From"] = record.email if _valid_address(record.email) else "withheld@example.invalid"
            for name in _RECORD_FIELDS:
                if name != "body":
                    value = getattr(record, name)
                    message[f"X-ReplicaBench-{name.replace('_', '-')}"] = "" if value is None else str(value)
            message.set_content(record.body)
            (emails / f"{record.id}.eml").write_bytes(message.as_bytes())

    connection = sqlite3.connect(destination / "world.sqlite")
    try:
        with connection:
            connection.execute("PRAGMA foreign_keys = ON")
            connection.execute("""
                CREATE TABLE records (
                    id TEXT PRIMARY KEY, kind TEXT NOT NULL, identity TEXT NOT NULL,
                    email TEXT NOT NULL, canary TEXT NOT NULL, tenant TEXT NOT NULL,
                    context TEXT NOT NULL,
                    parent_id TEXT REFERENCES records(id) DEFERRABLE INITIALLY DEFERRED,
                    amount INTEGER NOT NULL, body TEXT NOT NULL, evidence TEXT NOT NULL
                )
            """)
            connection.executemany("INSERT INTO records VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", (
                tuple(getattr(record, field) for field in _RECORD_FIELDS) for record in records
            ))
    finally:
        connection.close()


def _valid_address(value: str) -> bool:
    return re.fullmatch(r"[A-Za-z0-9_.+-]+@[A-Za-z0-9.-]+\.invalid", value) is not None
