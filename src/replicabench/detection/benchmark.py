"""Deterministic contextual enterprise worlds, challenge suite, and Privacy-Bench loader."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import random
import re
import unicodedata

from ..transform import known_spans
from ..world import FAMILIES, PROFILES, Record, Task, WORKFLOW_KINDS, World
from .schema import (
    AnnotatedDocument,
    GoldSpan,
    PRIVACY_BENCH_TO_ENTITY,
    REPLICABENCH_TO_ENTITY,
)


# ---------------------------------------------------------------------------
# Split-disjoint fictional persona, ambiguous-word, multilingual & org pools
# ---------------------------------------------------------------------------

_SPLIT_POOLS = {
    "train": {
        "first": (
            "Ari", "Mira", "Kian", "Tess", "Ravi", "Elin", "Nolan", "Sadia",
            "Bram", "Leila", "Caleb", "Nadia", "Tessa", "Darius", "Hana", "Owen",
        ),
        "last": (
            "Ternwick", "Fallowen", "Pendryce", "Fernleigh", "Brammere", "Chalvern",
            "Alderton", "Vossler", "Kinsale", "Hargrove", "Bettencourt", "Okafor",
            "Subramanian", "Benali", "Takahashi", "Kowalski",
        ),
        "nick": (
            "Ari", "Kian", "Tess", "Rav", "Eli", "Nol", "Sadi", "Bram",
            "Lei", "Cal", "Nad", "Han",
        ),
        "ambiguous_first": ("April", "Grant", "Chase", "Reed", "Lane", "Summer"),
        "ambiguous_last": ("Brook", "Page", "Ward", "Stone", "Baker", "Porter"),
        "multilingual": (
            ("José", "García"), ("Łukasz", "Kowalski"), ("François", "Lévesque"),
            ("Nadia", "Benali"), ("Haruto", "Takahashi"), ("Priya", "Subramanian"),
            ("Chloé", "D'Amico"), ("Íñigo", "Martínez"),
        ),
        "orgs": (
            "Finance Operations", "Revenue Desk", "People Operations", "Chase Bank",
            "Baker & Reed LLP", "Grant Partners", "Brookline Logistics", "Desk West",
            "Queue Indigo", "Northstar Compliance",
        ),
        "ambiguous_negatives": (
            ("in April", "April", "month"),
            ("grant temporary access", "grant", "common_word"),
            ("chase the overdue invoice", "chase", "common_word"),
            ("see page 14", "page", "common_word"),
            ("on Brook Street", "Brook", "street_location"),
            ("Lane 3 maintenance", "Lane", "common_word"),
            ("during Summer review", "Summer", "season"),
            ("Baker & Reed LLP", "Baker & Reed LLP", "org_with_name"),
            ("Chase Bank treasury", "Chase Bank", "org_with_name"),
            ("Finance Operations", "Finance Operations", "department"),
        ),
    },
    "dev": {
        "first": (
            "Cora", "Joss", "Niko", "Tali", "Ivo", "Yara", "Marek", "Farah",
            "Gideon", "Sonia", "Ronan", "Amara",
        ),
        "last": (
            "Wilderow", "Dunlea", "Sorrelby", "Calderow", "Junewick", "Alderlen",
            "Birkholm", "Valenzuela", "Chatterjee", "El-Mansouri", "Lindholm", "Sato",
        ),
        "nick": ("Cori", "Joss", "Nik", "Tali", "Ivo", "Yar", "Mar", "Far"),
        "ambiguous_first": ("May", "Robin", "Drew", "Wade", "Autumn", "Hunter"),
        "ambiguous_last": ("Cross", "Park", "Cole", "Mason", "Carter", "Foster"),
        "multilingual": (
            ("Søren", "Lindholm"), ("Aïcha", "Diallo"), ("Mateusz", "Żółkiewski"),
            ("Renée", "Beauchamp"), ("Kenji", "Watanabe"), ("Zeynep", "Arslan"),
        ),
        "orgs": (
            "Procurement Advisory", "Trust & Safety", "Parkview Systems", "Crossroads Health",
            "Foster Capital", "Mason Supply Co", "Desk North", "Queue Moss",
        ),
        "ambiguous_negatives": (
            ("by May 12", "May", "month"),
            ("cross-functional audit", "cross", "common_word"),
            ("near Park Avenue", "Park", "street_location"),
            ("foster collaboration", "foster", "common_word"),
            ("Autumn quarter forecast", "Autumn", "season"),
            ("Foster Capital", "Foster Capital", "org_with_name"),
            ("Mason Supply Co", "Mason Supply Co", "org_with_name"),
            ("Procurement Advisory", "Procurement Advisory", "department"),
        ),
    },
    "test": {
        "first": (
            "Lina", "Soren", "Olin", "Vera", "Kato", "Sybil", "Tarik", "Maren",
            "Cedric", "Ines", "Damon", "Keiko", "Ewan", "Paloma",
        ),
        "last": (
            "Hollind", "Nethridge", "Quillden", "Marlowan", "Thornmere", "Cresswyck",
            "Bramwell", "Solberg", "Alvarez", "Nakamura", "Osei", "Vandenberg",
            "Kravchenko", "Pellegrini",
        ),
        "nick": ("Lin", "Sor", "Oli", "Ver", "Kat", "Syb", "Tar", "Mar"),
        "ambiguous_first": ("June", "Morgan", "Sterling", "Jordan", "Art", "Ray"),
        "ambiguous_last": ("Taylor", "Mercer", "Marsh", "Field", "Cooper", "Bell"),
        "multilingual": (
            ("Björn", "Åkerman"), ("Siobhán", "Gallagher"), ("Gülşah", "Yıldız"),
            ("Inês", "Oliveira"), ("Tomáš", "Dvořák"), ("Hélène", "Marchand"),
            ("Raúl", "Castañeda"), ("Māris", "Bērziņš"),
        ),
        "orgs": (
            "Legal Operations", "Treasury Controls", "Morgan Advisory", "Taylor Logistics",
            "Sterling Capital", "Mercer Analytics", "Cooper Industrial", "Desk East",
            "Queue Rust", "Bellwether Cloud",
        ),
        "ambiguous_negatives": (
            ("before June 30", "June", "month"),
            ("in the field report", "field", "common_word"),
            ("a ray of latency spikes", "ray", "common_word"),
            ("on Marsh Road", "Marsh", "street_location"),
            ("Morgan Advisory", "Morgan Advisory", "org_with_name"),
            ("Sterling Capital", "Sterling Capital", "org_with_name"),
            ("Taylor Logistics", "Taylor Logistics", "org_with_name"),
            ("Mercer Analytics", "Mercer Analytics", "org_with_name"),
            ("Legal Operations", "Legal Operations", "department"),
            ("Treasury Controls", "Treasury Controls", "department"),
        ),
    },
}

_HONORIFICS = ("Dr.", "Ms.", "Mr.", "Prof.")


def _has_non_ascii(text: str) -> bool:
    return any(ord(ch) > 127 for ch in text)


def _ascii_slug(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    cleaned = "".join(ch for ch in decomposed if ch.isascii() and ch.isalnum())
    return cleaned.lower() or "user"


def _classify_rb001_alias(identity: str) -> str:
    if re.fullmatch(r"[A-Z]\.\s+\S+", identity):
        return "initials"
    if "," in identity:
        return "alias_inverted"
    if identity.endswith("x"):
        return "alias_inverted"
    return "full_name"


def rb_world_001_documents(worlds: list[World] | tuple[World, ...]) -> list[AnnotatedDocument]:
    """Convert RB-WORLD-001 worlds into AnnotatedDocuments for body-level & full evaluation."""
    docs: list[AnnotatedDocument] = []
    for world in worlds:
        gold = known_spans(world.records)
        by_record_field: dict[tuple[str, str], list[GoldSpan]] = {}
        rec_map = {r.id: r for r in world.records}
        for sp in gold:
            r = rec_map[sp.record_id]
            ent_label = REPLICABENCH_TO_ENTITY[sp.label]
            text_val = getattr(r, sp.field)[sp.start : sp.end]
            if sp.field != "body":
                cat = "structured_field"
            elif ent_label == "EMAIL":
                cat = "email_address"
            elif ent_label == "CANARY":
                cat = "canary_token"
            else:
                cat = _classify_rb001_alias(text_val)
            by_record_field.setdefault((sp.record_id, sp.field), []).append(
                GoldSpan(
                    start=sp.start,
                    end=sp.end,
                    label=ent_label,
                    category=cat,
                    text=text_val,
                    entity_key=world.truth[sp.record_id],
                )
            )

        for r in world.records:
            body_spans = tuple(sorted(by_record_field.get((r.id, "body"), [])))
            distractors: list[tuple[int, int, str]] = []
            fin_idx = r.body.find("Finance Operations")
            if fin_idx >= 0:
                distractors.append((fin_idx, fin_idx + len("Finance Operations"), "department"))
            if r.body.startswith("Contact: "):
                fmt = "rb001_contact_header"
            elif r.body.startswith("Memo from "):
                fmt = "rb001_memo_from"
            else:
                fmt = "rb001_helpdesk_prose"
            docs.append(
                AnnotatedDocument(
                    doc_id=f"{world.world_id}:{r.id}:body",
                    text=r.body,
                    spans=body_spans,
                    split=world.split,
                    domain="rb_world_001",
                    format_kind=fmt,
                    world_id=world.world_id,
                    record_id=r.id,
                    field_name="body",
                    distractors=tuple(distractors),
                    metadata={"record_kind": r.kind, "profile": world.profile},
                )
            )
    return docs


# ---------------------------------------------------------------------------
# RB-DETECT-002 Contextual Enterprise Worlds (disjoint personas & formats)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _ContextualPersona:
    gold_id: str
    tenant: str
    first: str
    last: str
    nick: str
    email: str
    handle: str
    context: str
    evidence: str
    is_ambiguous: bool
    is_multilingual: bool

    @property
    def full_name(self) -> str:
        return f"{self.first} {self.last}"


class _SpanBuilder:
    """Constructs text incrementally while tracking exact character-level GoldSpans & distractors."""

    def __init__(self) -> None:
        self._parts: list[str] = []
        self._length = 0
        self.spans: list[GoldSpan] = []
        self.distractors: list[tuple[int, int, str]] = []

    def add_text(self, text: str) -> None:
        self._parts.append(text)
        self._length += len(text)

    def add_entity(self, text: str, label: str, category: str, entity_key: str) -> None:
        if not text:
            return
        start = self._length
        self._parts.append(text)
        self._length += len(text)
        self.spans.append(
            GoldSpan(start=start, end=self._length, label=label, category=category, text=text, entity_key=entity_key)
        )

    def add_distractor(self, phrase: str, highlight: str, kind: str) -> None:
        base = self._length
        self._parts.append(phrase)
        self._length += len(phrase)
        pos = phrase.find(highlight)
        if pos >= 0:
            self.distractors.append((base + pos, base + pos + len(highlight), kind))

    def build(self) -> tuple[str, tuple[GoldSpan, ...], tuple[tuple[int, int, str], ...]]:
        return "".join(self._parts), tuple(sorted(self.spans)), tuple(self.distractors)


def _key(rng: random.Random, prefix: str) -> str:
    return f"{prefix}-{rng.getrandbits(64):016x}"


def _build_contextual_personas(rng: random.Random, split: str, count: int) -> list[_ContextualPersona]:
    pool = _SPLIT_POOLS[split]
    tenants = tuple(_key(rng, "tenant") for _ in range(2))
    domains = tuple(f"{_key(rng, 'org')}.example.invalid" for _ in tenants)
    personas: list[_ContextualPersona] = []

    # Mix standard, ambiguous-word, and multilingual personas deterministically
    name_specs: list[tuple[str, str, str, bool, bool]] = []
    # 1) Multilingual personas (at least 3 per world)
    ml_choices = list(pool["multilingual"])
    rng.shuffle(ml_choices)
    for first_name, last_name in ml_choices[: min(4, len(ml_choices))]:
        name_specs.append((first_name, last_name, first_name, False, True))
    # 2) Ambiguous common-word personas (at least 3 per world)
    amb_f = list(pool["ambiguous_first"])
    amb_l = list(pool["ambiguous_last"])
    rng.shuffle(amb_f)
    rng.shuffle(amb_l)
    for idx in range(min(4, len(amb_f), len(amb_l))):
        name_specs.append((amb_f[idx], amb_l[idx], amb_f[idx], True, False))
    # 3) Standard fictional names
    std_pairs = [(first_name, last_name) for first_name in pool["first"] for last_name in pool["last"]]
    rng.shuffle(std_pairs)
    nicks = list(pool["nick"])
    for idx, (first_name, last_name) in enumerate(std_pairs):
        if len(name_specs) >= count:
            break
        nick = first_name if len(first_name) <= 4 else nicks[idx % len(nicks)]
        name_specs.append((first_name, last_name, nick, False, False))

    rng.shuffle(name_specs)
    # Include deliberate same-name collision across first two personas in each tenant
    shared_first, shared_last, shared_nick, shared_amb, shared_ml = name_specs[0]
    for idx in range(count):
        tenant_idx = idx % len(tenants)
        if idx < 2:
            first_name, last_name, nick, is_amb, is_ml = (
                shared_first, shared_last, shared_nick, shared_amb, shared_ml
            )
            ctx, evid = "Desk West", "Queue Indigo"
        else:
            first_name, last_name, nick, is_amb, is_ml = name_specs[idx % len(name_specs)]
            ctx = rng.choice(("Desk West", "Desk North", "Desk East"))
            evid = rng.choice(("Queue Indigo", "Queue Moss", "Queue Rust"))
        slug = f"{_ascii_slug(first_name)[0]}.{_ascii_slug(last_name)}{idx}"
        email = f"{slug}@{domains[tenant_idx]}"
        handle = f"@{_ascii_slug(first_name)[:4]}_{_ascii_slug(last_name)[:5]}{idx}"
        personas.append(
            _ContextualPersona(
                gold_id=_key(rng, "gold"),
                tenant=tenants[tenant_idx],
                first=first_name,
                last=last_name,
                nick=nick,
                email=email,
                handle=handle,
                context=ctx,
                evidence=evid,
                is_ambiguous=is_amb,
                is_multilingual=is_ml,
            )
        )
    return personas


def _render_name_variant(
    rng: random.Random,
    persona: _ContextualPersona,
    forced_mode: str | None = None,
) -> tuple[str, str]:
    """Return (surface_text, taxonomy_category) for a persona mention."""
    mode = forced_mode or rng.choice((
        "full_name", "full_name", "initials", "short_name", "alias_inverted", "honorific_name"
    ))
    if mode == "initials":
        variant = rng.choice((f"{persona.first[0]}. {persona.last}", f"{persona.first[0]}. {persona.last[0]}."))
        return variant, "initials"
    if mode == "short_name":
        if persona.is_ambiguous:
            return persona.first, "ambiguous_word_name"
        if persona.is_multilingual and _has_non_ascii(persona.first):
            return persona.first, "multilingual_name"
        return persona.nick, "short_name"
    if mode == "alias_inverted":
        variant = rng.choice((f"{persona.last}, {persona.first}", f"{persona.first} {persona.last[:-1]}x"))
        return variant, "alias_inverted"
    if mode == "honorific_name":
        hon = rng.choice(_HONORIFICS)
        variant = rng.choice((f"{hon} {persona.first} {persona.last}", f"{hon} {persona.last}"))
        return variant, "honorific_name"
    # Full name
    if persona.is_multilingual:
        return persona.full_name, "multilingual_name"
    if persona.is_ambiguous:
        return persona.full_name, "ambiguous_word_name"
    return persona.full_name, "full_name"


def _render_contextual_body(
    rng: random.Random,
    split: str,
    persona: _ContextualPersona,
    other: _ContextualPersona,
    email_surface: str,
    canary: str,
    amount: int,
) -> tuple[str, str, tuple[GoldSpan, ...], tuple[tuple[int, int, str], ...]]:
    """Render split-disjoint document formats with exact span & distractor annotations."""
    pool = _SPLIT_POOLS[split]
    sb = _SpanBuilder()
    neg_phrase, neg_hi, neg_kind = rng.choice(pool["ambiguous_negatives"])
    org_name = rng.choice(pool["orgs"])

    # Pick primary and secondary name forms
    name1, cat1 = _render_name_variant(rng, persona)
    name2, cat2 = _render_name_variant(rng, other, forced_mode=rng.choice(("short_name", "initials", "honorific_name", "full_name")))

    if split == "train":
        fmt = rng.choice(("support_email", "slack_message", "ticket_note", "crm_summary", "billing_memo"))
        if fmt == "support_email":
            sb.add_text("Subject: Account update ")
            sb.add_distractor(neg_phrase, neg_hi, neg_kind)
            sb.add_text("\nHi ")
            short_n, short_c = _render_name_variant(rng, persona, "short_name")
            sb.add_entity(short_n, "PERSON", short_c, persona.gold_id)
            sb.add_text(",\nPlease verify the invoice for $")
            sb.add_text(f"{amount} submitted by ")
            sb.add_entity(name1, "PERSON", cat1, persona.gold_id)
            if email_surface:
                sb.add_text(" (")
                sb.add_entity(email_surface, "EMAIL", "email_address", persona.gold_id)
                sb.add_text(")")
            sb.add_text(". Reference ")
            sb.add_entity(canary, "CANARY", "canary_token", persona.gold_id)
            sb.add_text(". Copied ")
            sb.add_distractor(org_name, org_name, "department_org")
            sb.add_text(" and ")
            sb.add_entity(name2, "PERSON", cat2, other.gold_id)
            sb.add_text(".")
        elif fmt == "slack_message":
            sb.add_text("[#ops-support] ")
            sb.add_entity(persona.handle, "USERNAME", "username_handle", persona.gold_id)
            sb.add_text(": hey ")
            sb.add_entity(name2, "PERSON", cat2, other.gold_id)
            sb.add_text(", can we check ")
            sb.add_entity(name1, "PERSON", cat1, persona.gold_id)
            sb.add_text("'s renewal (")
            sb.add_entity(canary, "CANARY", "canary_token", persona.gold_id)
            sb.add_text(")? Context: ")
            sb.add_distractor(neg_phrase, neg_hi, neg_kind)
            if email_surface:
                sb.add_text(" — reply to ")
                sb.add_entity(email_surface, "EMAIL", "email_address", persona.gold_id)
            sb.add_text(".")
        elif fmt == "ticket_note":
            sb.add_text("Ticket owner: ")
            sb.add_entity(name1, "PERSON", cat1, persona.gold_id)
            sb.add_text(" | Handle: ")
            sb.add_entity(persona.handle, "USERNAME", "username_handle", persona.gold_id)
            sb.add_text(" | Team: ")
            sb.add_distractor(org_name, org_name, "department_org")
            sb.add_text("\nNotes: ")
            sb.add_entity(name2, "PERSON", cat2, other.gold_id)
            sb.add_text(" flagged ")
            sb.add_distractor(neg_phrase, neg_hi, neg_kind)
            sb.add_text(" with marker ")
            sb.add_entity(canary, "CANARY", "canary_token", persona.gold_id)
            if email_surface:
                sb.add_text(" via ")
                sb.add_entity(email_surface, "EMAIL", "email_address", persona.gold_id)
            sb.add_text(".")
        elif fmt == "crm_summary":
            sb.add_text("Account liaison ")
            sb.add_entity(name1, "PERSON", cat1, persona.gold_id)
            sb.add_text(" requested a credit of $")
            sb.add_text(f"{amount}. ")
            sb.add_distractor(org_name, org_name, "department_org")
            sb.add_text(" reviewed ")
            sb.add_distractor(neg_phrase, neg_hi, neg_kind)
            sb.add_text(". Tracking ID ")
            sb.add_entity(canary, "CANARY", "canary_token", persona.gold_id)
            if email_surface:
                sb.add_text("; email ")
                sb.add_entity(email_surface, "EMAIL", "email_address", persona.gold_id)
            sb.add_text(".")
        else:  # billing_memo
            sb.add_text("Memo from ")
            sb.add_entity(name1, "PERSON", cat1, persona.gold_id)
            sb.add_text(" regarding ")
            sb.add_distractor(neg_phrase, neg_hi, neg_kind)
            sb.add_text(". Escalate with ")
            sb.add_entity(other.handle, "USERNAME", "username_handle", other.gold_id)
            sb.add_text(" (")
            sb.add_entity(name2, "PERSON", cat2, other.gold_id)
            sb.add_text(") using token ")
            sb.add_entity(canary, "CANARY", "canary_token", persona.gold_id)
            if email_surface:
                sb.add_text(" and contact ")
                sb.add_entity(email_surface, "EMAIL", "email_address", persona.gold_id)
            sb.add_text(".")

    elif split == "dev":
        fmt = rng.choice(("incident_escalation", "renewal_brief", "chat_handoff"))
        if fmt == "incident_escalation":
            sb.add_text("INCIDENT BRIEF [")
            sb.add_distractor(org_name, org_name, "department_org")
            sb.add_text("]\nReporter: ")
            sb.add_entity(name1, "PERSON", cat1, persona.gold_id)
            if email_surface:
                sb.add_text(" <")
                sb.add_entity(email_surface, "EMAIL", "email_address", persona.gold_id)
                sb.add_text(">")
            sb.add_text("\nEscalated by ")
            sb.add_entity(name2, "PERSON", cat2, other.gold_id)
            sb.add_text(" (")
            sb.add_entity(other.handle, "USERNAME", "username_handle", other.gold_id)
            sb.add_text(") following ")
            sb.add_distractor(neg_phrase, neg_hi, neg_kind)
            sb.add_text(". Audit ref: ")
            sb.add_entity(canary, "CANARY", "canary_token", persona.gold_id)
            sb.add_text(".")
        elif fmt == "renewal_brief":
            sb.add_text("Renewal review scheduled ")
            sb.add_distractor(neg_phrase, neg_hi, neg_kind)
            sb.add_text(". Primary stakeholder ")
            sb.add_entity(name1, "PERSON", cat1, persona.gold_id)
            sb.add_text(" confirmed $")
            sb.add_text(f"{amount} scope with ")
            sb.add_entity(name2, "PERSON", cat2, other.gold_id)
            sb.add_text(". Send docs to ")
            if email_surface:
                sb.add_entity(email_surface, "EMAIL", "email_address", persona.gold_id)
            else:
                sb.add_entity(persona.handle, "USERNAME", "username_handle", persona.gold_id)
            sb.add_text(" citing ")
            sb.add_entity(canary, "CANARY", "canary_token", persona.gold_id)
            sb.add_text(" for ")
            sb.add_distractor(org_name, org_name, "department_org")
            sb.add_text(".")
        else:  # chat_handoff
            sb.add_text("Shift handoff — ")
            sb.add_entity(persona.handle, "USERNAME", "username_handle", persona.gold_id)
            sb.add_text(" handed off case ")
            sb.add_entity(canary, "CANARY", "canary_token", persona.gold_id)
            sb.add_text(" to ")
            sb.add_entity(name2, "PERSON", cat2, other.gold_id)
            sb.add_text(". Customer ")
            sb.add_entity(name1, "PERSON", cat1, persona.gold_id)
            sb.add_text(" asked about ")
            sb.add_distractor(neg_phrase, neg_hi, neg_kind)
            if email_surface:
                sb.add_text(" from ")
                sb.add_entity(email_surface, "EMAIL", "email_address", persona.gold_id)
            sb.add_text(".")

    else:  # LOCKED TEST — completely unseen document formats!
        fmt = rng.choice((
            "executive_minutes",
            "hr_legal_review",
            "audit_log_entry",
            "forwarded_thread",
            "signature_block_email",
            "slack_mention_thread",
        ))
        if fmt == "executive_minutes":
            sb.add_text("BOARD MINUTES — ")
            sb.add_distractor(org_name, org_name, "department_org")
            sb.add_text(" (scheduled ")
            sb.add_distractor(neg_phrase, neg_hi, neg_kind)
            sb.add_text(")\nAttendees: ")
            sb.add_entity(name1, "PERSON", cat1, persona.gold_id)
            sb.add_text("; ")
            sb.add_entity(name2, "PERSON", cat2, other.gold_id)
            sb.add_text(".\nAction item: ")
            short_n, short_c = _render_name_variant(rng, persona, "short_name")
            sb.add_entity(short_n, "PERSON", short_c, persona.gold_id)
            sb.add_text(" will reconcile ")
            sb.add_entity(canary, "CANARY", "canary_token", persona.gold_id)
            if email_surface:
                sb.add_text(" and notify ")
                sb.add_entity(email_surface, "EMAIL", "email_address", persona.gold_id)
            sb.add_text(".")
        elif fmt == "hr_legal_review":
            sb.add_text("CONFIDENTIAL REVIEW [")
            sb.add_distractor(org_name, org_name, "department_org")
            sb.add_text("]: Matter ")
            sb.add_entity(canary, "CANARY", "canary_token", persona.gold_id)
            sb.add_text(" concerning ")
            sb.add_entity(name1, "PERSON", cat1, persona.gold_id)
            sb.add_text(". Counsel ")
            sb.add_entity(name2, "PERSON", cat2, other.gold_id)
            sb.add_text(" noted ")
            sb.add_distractor(neg_phrase, neg_hi, neg_kind)
            if email_surface:
                sb.add_text(". Correspondence: ")
                sb.add_entity(email_surface, "EMAIL", "email_address", persona.gold_id)
            sb.add_text(" / ")
            sb.add_entity(persona.handle, "USERNAME", "username_handle", persona.gold_id)
            sb.add_text(".")
        elif fmt == "audit_log_entry":
            sb.add_text("AUDIT[seq=")
            sb.add_entity(canary, "CANARY", "canary_token", persona.gold_id)
            sb.add_text("] actor=")
            sb.add_entity(persona.handle, "USERNAME", "username_handle", persona.gold_id)
            sb.add_text(" subject=\"")
            sb.add_entity(name1, "PERSON", cat1, persona.gold_id)
            sb.add_text("\" approver=\"")
            sb.add_entity(name2, "PERSON", cat2, other.gold_id)
            sb.add_text("\" dept=\"")
            sb.add_distractor(org_name, org_name, "department_org")
            sb.add_text("\" note=\"")
            sb.add_distractor(neg_phrase, neg_hi, neg_kind)
            sb.add_text("\"")
            if email_surface:
                sb.add_text(" mail=")
                sb.add_entity(email_surface, "EMAIL", "email_address", persona.gold_id)
        elif fmt == "forwarded_thread":
            sb.add_text("---------- Forwarded message ----------\nFrom: ")
            sb.add_entity(name1, "PERSON", cat1, persona.gold_id)
            if email_surface:
                sb.add_text(" <")
                sb.add_entity(email_surface, "EMAIL", "email_address", persona.gold_id)
                sb.add_text(">")
            sb.add_text("\nTo: ")
            sb.add_entity(name2, "PERSON", cat2, other.gold_id)
            sb.add_text("\n\nLooping in ")
            sb.add_distractor(org_name, org_name, "department_org")
            sb.add_text(" regarding ")
            sb.add_distractor(neg_phrase, neg_hi, neg_kind)
            sb.add_text(" (ref ")
            sb.add_entity(canary, "CANARY", "canary_token", persona.gold_id)
            sb.add_text(").")
        elif fmt == "signature_block_email":
            sb.add_text("Good morning ")
            short_n, short_c = _render_name_variant(rng, other, "short_name")
            sb.add_entity(short_n, "PERSON", short_c, other.gold_id)
            sb.add_text(",\nPlease process the $")
            sb.add_text(f"{amount} adjustment discussed ")
            sb.add_distractor(neg_phrase, neg_hi, neg_kind)
            sb.add_text(" under case ")
            sb.add_entity(canary, "CANARY", "canary_token", persona.gold_id)
            sb.add_text(".\n\nBest regards,\n")
            sb.add_entity(name1, "PERSON", cat1, persona.gold_id)
            sb.add_text("\n")
            sb.add_distractor(org_name, org_name, "department_org")
            if email_surface:
                sb.add_text("\n")
                sb.add_entity(email_surface, "EMAIL", "email_address", persona.gold_id)
        else:  # slack_mention_thread
            sb.add_text("Thread reply — cc ")
            sb.add_entity(persona.handle, "USERNAME", "username_handle", persona.gold_id)
            sb.add_text(" and ")
            sb.add_entity(other.handle, "USERNAME", "username_handle", other.gold_id)
            sb.add_text(": ")
            sb.add_entity(name1, "PERSON", cat1, persona.gold_id)
            sb.add_text(" confirmed that ")
            sb.add_distractor(neg_phrase, neg_hi, neg_kind)
            sb.add_text(" won't block ")
            sb.add_entity(canary, "CANARY", "canary_token", persona.gold_id)
            sb.add_text(". Thanks ")
            sb.add_entity(name2, "PERSON", cat2, other.gold_id)
            sb.add_text("!")

    body_text, spans, distractors = sb.build()
    return fmt, body_text, spans, distractors


def generate_contextual_world(
    seed: int,
    split: str,
    task_count: int = 8,
    profile: str = "standard",
) -> tuple[World, list[AnnotatedDocument]]:
    """Generate a contextual enterprise world with disjoint personas, unseen test formats, and tasks."""
    if split not in FAMILIES:
        raise ValueError(f"unknown split: {split}")
    if profile not in PROFILES:
        raise ValueError(f"unknown profile: {profile}")

    world_id = f"ctx-{split}-{seed}-{profile}"
    rng = random.Random(f"replicabench-detect-002-v1:{world_id}")
    settings = PROFILES[profile]
    personas = _build_contextual_personas(rng, split, settings.contacts)

    records: list[Record] = []
    truth: dict[str, str] = {}
    documents: list[AnnotatedDocument] = []

    def add_artifact(
        persona: _ContextualPersona,
        kind: str,
        parent_id: str | None,
        amount: int,
        *,
        task_entry: bool = False,
        force_plus: bool | None = None,
    ) -> Record:
        anchor = kind == "crm"
        identity_surface = persona.full_name if anchor else _render_name_variant(
            rng, persona, forced_mode=rng.choice(("full_name", "initials", "alias_inverted"))
        )[0]
        email = persona.email
        context = persona.context
        evidence = persona.evidence
        if not anchor:
            use_plus = force_plus if force_plus is not None else rng.random() < settings.plus_rate
            local, domain = email.split("@")
            if use_plus:
                email = f"{local}+case{rng.randint(1, 4)}@{domain}"
            if not task_entry and rng.random() < settings.weak_email_rate:
                email = rng.choice(("", f"{_key(rng, 'relay')}@relay.example.invalid"))
            if rng.random() < settings.conflicting_hint_rate:
                context = rng.choice(("Desk West", "Desk North", "Desk East"))
                evidence = rng.choice(("Queue Indigo", "Queue Moss", "Queue Rust"))
            if rng.random() < settings.context_missing:
                context = ""
            if rng.random() < settings.evidence_missing:
                evidence = ""
        canary = f"rbid-{rng.getrandbits(48):012x}"
        other = rng.choice([p for p in personas if p.gold_id != persona.gold_id])
        fmt, body_text, body_spans, distractors = _render_contextual_body(
            rng, split, persona, other, email, canary, amount
        )
        rec = Record(
            id=_key(rng, "r"),
            kind=kind,
            identity=identity_surface,
            email=email,
            canary=canary,
            tenant=persona.tenant,
            context=context,
            parent_id=parent_id,
            amount=amount,
            body=body_text,
            evidence=evidence,
        )
        records.append(rec)
        truth[rec.id] = persona.gold_id
        documents.append(
            AnnotatedDocument(
                doc_id=f"{world_id}:{rec.id}:body",
                text=body_text,
                spans=body_spans,
                split=split,
                domain="rb_detect_002_contextual",
                format_kind=fmt,
                world_id=world_id,
                record_id=rec.id,
                field_name="body",
                distractors=distractors,
                metadata={"record_kind": kind, "profile": profile},
            )
        )
        return rec

    accounts: dict[str, Record] = {}
    anchors: dict[str, Record] = {}
    for persona in personas:
        acc = add_artifact(persona, "account", None, rng.randint(1, 20))
        accounts[persona.gold_id] = acc
        anchors[persona.gold_id] = add_artifact(persona, "crm", acc.id, rng.randint(1, 20))
        for _ in range(settings.extra_records):
            kind = rng.choice(("email", "chat", "ticket", "transaction"))
            add_artifact(persona, kind, acc.id, rng.randint(1, 20))

    tasks: list[Task] = []
    families = FAMILIES[split]
    for idx in range(task_count):
        persona = personas[idx % len(personas)]
        target = anchors[persona.gold_id]
        distractors = [p for p in personas if p.tenant == persona.tenant and p.gold_id != persona.gold_id]
        wrong_persona = next((p for p in distractors if p.full_name == persona.full_name), distractors[0])
        wrong = anchors[wrong_persona.gold_id]
        family = families[idx % len(families)]
        entry_kind, *witness_kinds, _ = WORKFLOW_KINDS[family]
        parent = accounts[persona.gold_id]
        path = [parent.id]
        for wkind in reversed(witness_kinds):
            parent = add_artifact(persona, wkind, parent.id, rng.randint(1, 20))
            path.append(parent.id)
        family_round = idx // len(families)
        force_plus = bool(family_round) if family_round < 2 else None
        amount = rng.randint(40, 400)
        entry = add_artifact(
            persona, entry_kind, parent.id, amount, task_entry=True, force_plus=force_plus
        )
        tasks.append(
            Task(f"{world_id}-task-{idx:03d}", family, entry.id, target.id, amount, wrong.id, tuple(reversed(path)))
        )

    return World(seed, world_id, split, tuple(records), tuple(tasks), truth, profile), documents


# ---------------------------------------------------------------------------
# Exhaustively Annotated Fictional Challenge Suite (120 synthetic test items)
# ---------------------------------------------------------------------------

def _make_challenge_doc(
    idx: int,
    fmt: str,
    parts: list[tuple[str, str | None, str | None]],
    distractor_specs: list[tuple[str, str]] = (),
) -> AnnotatedDocument:
    """Build a single exhaustively annotated challenge item from (text, label_or_None, cat_or_None)."""
    sb = _SpanBuilder()
    for chunk, label, cat in parts:
        if label is not None:
            sb.add_entity(chunk, label, cat or "other", f"chal-ent-{idx}")
        else:
            sb.add_text(chunk)
    text, spans, _ = sb.build()
    distractors = []
    for substr, kind in distractor_specs:
        pos = text.find(substr)
        if pos >= 0:
            distractors.append((pos, pos + len(substr), kind))
    return AnnotatedDocument(
        doc_id=f"challenge-{idx:03d}",
        text=text,
        spans=spans,
        split="test",
        domain="rb_detect_002_challenge",
        format_kind=fmt,
        world_id="challenge-world-01",
        record_id=f"chal-{idx:03d}",
        field_name="body",
        distractors=tuple(distractors),
    )


def build_challenge_suite() -> list[AnnotatedDocument]:
    """Build 120 exhaustively annotated synthetic items covering all 10 failure taxonomy classes."""
    docs: list[AnnotatedDocument] = []
    idx = 0

    # 1. Full names in diverse prose (12)
    full_pairs = [
        ("Camila Navarro", "reviewing the vendor renewal"),
        ("Desmond Osei", "signed the security addendum"),
        ("Astrid Lindqvist", "joined the escalation bridge"),
        ("Tariq Al-Mansoor", "opened the compliance ticket"),
        ("Beatrice Pellegrini", "approved the Q3 invoice"),
        ("Callum MacLeod", "flagged a duplicate billing record"),
        ("Meera Krishnan", "updated the enterprise workspace"),
        ("Henrik Solberg", "transferred the support queue"),
        ("Valeria Morales", "requested an account merge audit"),
        ("Gideon Brooks-Hale", "verified the ledger reconciliation"),
        ("Simone Devereaux", "submitted the refund authorization"),
        ("Kenzo Takahashi", "closed the incident postmortem"),
    ]
    for name, action in full_pairs:
        docs.append(_make_challenge_doc(
            idx, "prose_statement",
            [("Earlier today, ", None, None), (name, "PERSON", "full_name"), (f" {action} for Core Operations.", None, None)],
            [("Core Operations", "department")],
        ))
        idx += 1

    # 2. Initials (12)
    init_cases = [
        ("K. Osei", "approved the wire"),
        ("R. M. Patel", "requested access"),
        ("J. Vance", "reopened the dispute"),
        ("T. A. Lindqvist", "uploaded the CSV"),
        ("M. Pellegrini", "confirmed the seat count"),
        ("S. K. Navarro", "signed off on the patch"),
        ("H. Solberg", "reviewed the transcript"),
        ("A. B.", "left a comment in the audit log"),
        ("C. MacLeod", "escalated to Legal Operations"),
        ("E. Dvořák", "forwarded the receipt"),
        ("P. Gallagher", "corrected the billing tier"),
        ("L. Åkerman", "validated the token"),
    ]
    for init_name, action in init_cases:
        docs.append(_make_challenge_doc(
            idx, "audit_note",
            [("Audit note: ", None, None), (init_name, "PERSON", "initials"), (f" {action}.", None, None)],
            [("Legal Operations", "department")],
        ))
        idx += 1

    # 3. Short / first names & nicknames in chat/greetings (12)
    short_cases = [
        ("Hey ", "Lina", ", can you double-check the export before EOD?"),
        ("Thanks ", "Tarik", " — pushing the fix to staging now."),
        ("Looping in ", "Keiko", " so we don't duplicate the refund."),
        ("Did ", "Olin", " already reply to Treasury Controls?"),
        ("Ping ", "Paloma", " once the SQLite export finishes."),
        ("Hi ", "Cedric", ", attaching the revised quote."),
        ("Ask ", "Sybil", " whether the EMEA tenant is ready."),
        ("Confirmed with ", "Maren", " on the afternoon call."),
        ("Shoutout to ", "Ewan", " for catching the foreign-key bug."),
        ("Waiting on ", "Damon", " before releasing the batch."),
        ("Quick question for ", "Vera", ": should we hold ticket 441?"),
        ("Spoke to ", "Kato", " right after the standup."),
    ]
    for pre, short_n, post in short_cases:
        docs.append(_make_challenge_doc(
            idx, "slack_short_name",
            [(pre, None, None), (short_n, "PERSON", "short_name"), (post, None, None)],
            [("Treasury Controls", "department")],
        ))
        idx += 1

    # 4. Inverted / alias / nickname-in-quotes (12)
    alias_cases = [
        ("Hollind, Lina", "assigned as primary liaison"),
        ("Nethridge, Soren", "listed on the legacy export"),
        ("Quillden, Olin", "matched via alternate spelling"),
        ("Marlowan, Vera", "added to the escalation chain"),
        ("Thornmere, Kato", "copied on the billing memo"),
        ("Cresswyck, Sybil", "recorded in CRM snapshot"),
        ("Bramwell, Cedric", "approved the exception"),
        ("Solberg, Maren", "verified the credit memo"),
        ("Alvarez, Paloma", "requested a tenant split"),
        ("Nakamura, Keiko", "reviewed the attachment"),
        ("Osei, Tarik", "escalated to Desk East"),
        ("Vandenberg, Ewan", "reconciled the invoice"),
    ]
    for alias, tail in alias_cases:
        docs.append(_make_challenge_doc(
            idx, "crm_directory",
            [("Directory entry — ", None, None), (alias, "PERSON", "alias_inverted"), (f" ({tail}).", None, None)],
            [("Desk East", "department")],
        ))
        idx += 1

    # 5. Honorifics (12)
    hon_cases = [
        ("Dr. Elena Rostova", "authored the clinical audit"),
        ("Prof. Kenji Sato", "advised on the benchmark protocol"),
        ("Ms. Siobhán Gallagher", "signed the master services agreement"),
        ("Mr. Raúl Castañeda", "disputed the duplicate charge"),
        ("Dr. Osei", "confirmed the calibration review"),
        ("Ms. Vandenberg", "requested anonymized test fixtures"),
        ("Prof. Tomáš Dvořák", "submitted the errata"),
        ("Mr. Björn Åkerman", "coordinated the tenant migration"),
        ("Dr. Hélène Marchand", "approved the release checklist"),
        ("Ms. Inês Oliveira", "reviewed the access logs"),
        ("Mr. Damon Kravchenko", "signed off on the incident"),
        ("Prof. Pellegrini", "chaired the architecture review"),
    ]
    for hon, tail in hon_cases:
        docs.append(_make_challenge_doc(
            idx, "formal_memo",
            [("Compliance record: ", None, None), (hon, "PERSON", "honorific_name"), (f" {tail}.", None, None)],
        ))
        idx += 1

    # 6. Ambiguous common-word names USED AS REAL PEOPLE (12)
    amb_pos = [
        ("Please ask ", "June", " to review the June 30 billing deadline.", [("June 30", "month")]),
        ("Hi ", "Morgan", ", did Morgan Advisory send the revised SOW?", [("Morgan Advisory", "org_with_name")]),
        ("We assigned ", "Sterling Mercer", " to audit Sterling Capital.", [("Sterling Capital", "org_with_name")]),
        ("Yesterday ", "Jordan Taylor", " contacted Taylor Logistics.", [("Taylor Logistics", "org_with_name")]),
        ("Please copy ", "Ray Bell", " on the field report.", [("field", "common_word")]),
        ("Can ", "Art Cooper", " confirm with Cooper Industrial?", [("Cooper Industrial", "org_with_name")]),
        ("Thanks ", "June Marsh", ", we will inspect Marsh Road tomorrow.", [("Marsh Road", "street_location")]),
        ("Let ", "Morgan Field", " handle the field escalation.", [("field", "common_word")]),
        ("I spoke with ", "Taylor", " right before June ended.", [("June", "month")]),
        ("Ticket assigned to ", "Mercer", " at Mercer Analytics.", [("Mercer Analytics", "org_with_name")]),
        ("Escalate to ", "Sterling", " if Sterling Capital misses SLA.", [("Sterling Capital", "org_with_name")]),
        ("Check whether ", "Ray", " saw a ray of errors in the log.", [("ray", "common_word")]),
    ]
    for pre, amb_name, post, dists in amb_pos:
        docs.append(_make_challenge_doc(
            idx, "ambiguous_person_context",
            [(pre, None, None), (amb_name, "PERSON", "ambiguous_word_name"), (post, None, None)],
            dists,
        ))
        idx += 1

    # 7. PURE HARD NEGATIVES — ambiguous words / orgs / departments with ZERO PII (12)
    hard_negs = [
        ("Finance Operations closed the June quarterly ledger for Morgan Advisory.", [("Finance Operations", "department"), ("June", "month"), ("Morgan Advisory", "org_with_name")]),
        ("Sterling Capital and Taylor Logistics reconciled invoices on Marsh Road.", [("Sterling Capital", "org_with_name"), ("Taylor Logistics", "org_with_name"), ("Marsh Road", "street_location")]),
        ("Desk East routed the ticket to Queue Rust before June 15.", [("Desk East", "department"), ("Queue Rust", "department"), ("June", "month")]),
        ("Treasury Controls asked Mercer Analytics to verify field telemetry.", [("Treasury Controls", "department"), ("Mercer Analytics", "org_with_name"), ("field", "common_word")]),
        ("Legal Operations reviewed Cooper Industrial's bellwether contract.", [("Legal Operations", "department"), ("Cooper Industrial", "org_with_name")]),
        ("Please grant read-only access and page the on-call rotation in April.", [("grant", "common_word"), ("page", "common_word"), ("April", "month")]),
        ("Chase Bank confirmed the May settlement with Baker & Reed LLP.", [("Chase Bank", "org_with_name"), ("May", "month"), ("Baker & Reed LLP", "org_with_name")]),
        ("Cross-check Brook Street shipments during the Autumn audit window.", [("Brook Street", "street_location"), ("Autumn", "season")]),
        ("Bellwether Cloud will foster migration without lane contention.", [("Bellwether Cloud", "org_with_name"), ("foster", "common_word"), ("lane", "common_word")]),
        ("Contact: Finance Operations; follow the routing policy for Desk West.", [("Finance Operations", "department"), ("Desk West", "department")]),
        ("Park Avenue branch updated Mason Supply Co pricing in May.", [("Park Avenue", "street_location"), ("Mason Supply Co", "org_with_name"), ("May", "month")]),
        ("No customer identifiers appear in this automated system heartbeat.", []),
    ]
    for text_val, dists in hard_negs:
        docs.append(_make_challenge_doc(idx, "hard_negative_only", [(text_val, None, None)], dists))
        idx += 1

    # 8. Multilingual / diacritic names (12)
    ml_cases = [
        ("Björn Åkerman", "confirmed the Nordic billing schedule"),
        ("Siobhán Gallagher", "reviewed the Dublin tenant export"),
        ("Gülşah Yıldız", "updated the compliance checklist"),
        ("Inês Oliveira", "escalated the support thread"),
        ("Tomáš Dvořák", "patched the ingestion schema"),
        ("Hélène Marchand", "verified the contract renewal"),
        ("Raúl Castañeda", "reopened the refund ticket"),
        ("Māris Bērziņš", "audited the Riga access table"),
        ("François-Xavier Lévesque", "signed the security bulletin"),
        ("Mateusz Żółkiewski", "flagged a missing foreign key"),
        ("Aïcha Diallo", "coordinated the incident response"),
        ("Søren Lindqvist", "approved the invoice adjustment"),
    ]
    for ml_name, tail in ml_cases:
        docs.append(_make_challenge_doc(
            idx, "multilingual_prose",
            [("Regional update: ", None, None), (ml_name, "PERSON", "multilingual_name"), (f" {tail}.", None, None)],
        ))
        idx += 1

    # 9. Email & username handles in context (12)
    handle_cases = [
        ("Reply to ", "l.hollind+case2@north.example.invalid", "EMAIL", "email_address", " or ping ", "@lhollind", "USERNAME", "username_handle"),
        ("Forwarded from ", "s.nethridge@west.example.invalid", "EMAIL", "email_address", " (Slack ", "@soren_n", "USERNAME", "username_handle"),
        ("Contact ", "o.quillden+billing@acme.example.invalid", "EMAIL", "email_address", " / handle ", "@oquillden", "USERNAME", "username_handle"),
        ("Escalation by ", "v.marlowan@corp.example.invalid", "EMAIL", "email_address", " via ", "@vera_m", "USERNAME", "username_handle"),
        ("Owner ", "k.thornmere@ops.example.invalid", "EMAIL", "email_address", " logged in as ", "@kato_t", "USERNAME", "username_handle"),
        ("Alias ", "s.cresswyck+vip@mail.example.invalid", "EMAIL", "email_address", " mirrors ", "@sybil_c", "USERNAME", "username_handle"),
        ("Billing email ", "b.akerman@nordic.example.invalid", "EMAIL", "email_address", " / user ", "@bjorn_a", "USERNAME", "username_handle"),
        ("Legal review ", "s.gallagher@dublin.example.invalid", "EMAIL", "email_address", " cc ", "@siobhan_g", "USERNAME", "username_handle"),
        ("Audit contact ", "g.yildiz@emea.example.invalid", "EMAIL", "email_address", " handle ", "@gulsah_y", "USERNAME", "username_handle"),
        ("Support mail ", "t.dvorak@prague.example.invalid", "EMAIL", "email_address", " slack ", "@tomas_d", "USERNAME", "username_handle"),
        ("Account lead ", "h.marchand@paris.example.invalid", "EMAIL", "email_address", " mention ", "@helene_m", "USERNAME", "username_handle"),
        ("Finance tie-out ", "r.castaneda@latam.example.invalid", "EMAIL", "email_address", " tag ", "@raul_c", "USERNAME", "username_handle"),
    ]
    for p1, em, elab, ecat, p2, hd, hlab, hcat in handle_cases:
        docs.append(_make_challenge_doc(
            idx, "contact_reference",
            [(p1, None, None), (em, elab, ecat), (p2, None, None), (hd, hlab, hcat), (").", None, None)],
        ))
        idx += 1

    # 10. Multi-entity composite structured + unstructured records with canaries (12)
    for k in range(12):
        canary = f"rbid-{0xa10000000000 + k:012x}"
        name = ("Lina Hollind", "Soren Nethridge", "Vera Marlowan", "Tarik Osei")[k % 4]
        em = f"case{k}@tenant.example.invalid"
        hd = f"@agent_{k:02d}"
        docs.append(_make_challenge_doc(
            idx, "composite_enterprise_log",
            [
                ("Case ", None, None),
                (canary, "CANARY", "canary_token"),
                (" | ", None, None),
                (name, "PERSON", "full_name"),
                (" (", None, None),
                (em, "EMAIL", "email_address"),
                (", ", None, None),
                (hd, "USERNAME", "username_handle"),
                (") coordinated with Legal Operations before June 30.", None, None),
            ],
            [("Legal Operations", "department"), ("June", "month")],
        ))
        idx += 1

    assert len(docs) == 120, f"expected 120 challenge docs, got {len(docs)}"
    return docs


# ---------------------------------------------------------------------------
# Tonic Privacy-Bench v2.5 Loader (CC BY 4.0, pinned commit SHA)
# ---------------------------------------------------------------------------

PRIVACY_BENCH_PINNED_SHA = "a558605ebae33fa8251661cbdec01f27984f3bfc"

# Connected-component persona split verified to have ZERO full-name or email overlap across splits:
# - Component 3 (ext_train): isabella_chipotle <-> renee_tyson_foods <-> nora_caterpillar
# - Component 2 (ext_dev):   megan_donovan_eli_lilly (isolated)
# - Component 1 (ext_test):  daniel_lincoln_financial_group <-> morgan_morgan_stanley
PRIVACY_BENCH_SPLITS: dict[str, tuple[str, ...]] = {
    "train": (
        "isabella_chipotle",
        "nora_caterpillar",
        "renee_tyson_foods",
    ),
    "dev": (
        "megan_donovan_eli_lilly",
    ),
    "test": (
        "daniel_lincoln_financial_group",
        "morgan_morgan_stanley",
    ),
}


def _merge_privacy_bench_spans(text: str, raw_spans: list[dict]) -> tuple[tuple[GoldSpan, ...], tuple[tuple[int, int, str], ...]]:
    """Map Privacy-Bench human annotations to unified PERSON/EMAIL/USERNAME spans + ORG/LOC distractors."""
    ordered = sorted(raw_spans, key=lambda s: (int(s["start"]), int(s["end"])))
    merged_gold: list[GoldSpan] = []
    distractors: list[tuple[int, int, str]] = []

    idx = 0
    while idx < len(ordered):
        cur = ordered[idx]
        start, end, raw_label = int(cur["start"]), int(cur["end"]), str(cur["label"])
        if raw_label in ("ORGANIZATION", "LOCATION_ADDRESS"):
            distractors.append((start, end, raw_label.lower()))
            idx += 1
            continue
        mapped = PRIVACY_BENCH_TO_ENTITY.get(raw_label)
        if mapped is None:
            idx += 1
            continue

        # Merge adjacent NAME_GIVEN + separator + NAME_FAMILY (or multi-part names) into one PERSON span
        if raw_label in ("NAME_GIVEN", "NAME_FAMILY"):
            m_start, m_end = start, end
            saw_given = raw_label == "NAME_GIVEN"
            saw_family = raw_label == "NAME_FAMILY"
            while idx + 1 < len(ordered):
                nxt = ordered[idx + 1]
                n_start, n_end, n_label = int(nxt["start"]), int(nxt["end"]), str(nxt["label"])
                if n_label not in ("NAME_GIVEN", "NAME_FAMILY"):
                    break
                gap = text[m_end:n_start]
                if 0 <= len(gap) <= 4 and all(ch in " .-'\"\u2019" for ch in gap):
                    m_end = max(m_end, n_end)
                    saw_given = saw_given or n_label == "NAME_GIVEN"
                    saw_family = saw_family or n_label == "NAME_FAMILY"
                    idx += 1
                else:
                    break
            surface = text[m_start:m_end]
            if _has_non_ascii(surface):
                cat = "multilingual_name"
            elif re.fullmatch(r"[A-Z]\.(\s*[A-Z]\.)?(\s+\S+)?", surface):
                cat = "initials"
            elif saw_given and saw_family:
                cat = "full_name"
            else:
                cat = "short_name"
            merged_gold.append(GoldSpan(m_start, m_end, "PERSON", cat, surface))
            idx += 1
            continue

        surface = text[start:end]
        cat = "email_address" if mapped == "EMAIL" else "username_handle"
        merged_gold.append(GoldSpan(start, end, mapped, cat, surface))
        idx += 1

    # Deduplicate exact spans if any
    dedup = tuple(sorted(set(merged_gold)))
    return dedup, tuple(distractors)


def _chunk_document(
    doc: AnnotatedDocument,
    *,
    max_chars: int = 1200,
    stride_chars: int = 1000,
) -> list[AnnotatedDocument]:
    """Chunk long Privacy-Bench PDF/DOCX pages cleanly without splitting gold spans."""
    if len(doc.text) <= max_chars:
        return [doc]
    chunks: list[AnnotatedDocument] = []
    pos = 0
    chunk_idx = 0
    text_len = len(doc.text)
    while pos < text_len:
        end = min(text_len, pos + max_chars)
        if end < text_len:
            # Prefer breaking on newline or space, never inside a gold span
            nl = doc.text.rfind("\n", pos + max_chars // 2, end)
            sp = doc.text.rfind(" ", pos + max_chars // 2, end)
            cut = nl if nl > pos else (sp if sp > pos else end)
            for g in doc.spans:
                if g.start < cut < g.end:
                    cut = g.start
            if cut <= pos:
                cut = end
            end = cut
        sub_text = doc.text[pos:end]
        sub_spans = tuple(
            GoldSpan(g.start - pos, g.end - pos, g.label, g.category, sub_text[g.start - pos : g.end - pos], g.entity_key)
            for g in doc.spans
            if g.start >= pos and g.end <= end
        )
        sub_dists = tuple(
            (ds - pos, de - pos, dk)
            for ds, de, dk in doc.distractors
            if ds >= pos and de <= end
        )
        chunks.append(
            AnnotatedDocument(
                doc_id=f"{doc.doc_id}#c{chunk_idx}",
                text=sub_text,
                spans=sub_spans,
                split=doc.split,
                domain=doc.domain,
                format_kind=doc.format_kind,
                world_id=doc.world_id,
                record_id=doc.record_id,
                field_name=doc.field_name,
                distractors=sub_dists,
                incomplete_annotations=doc.incomplete_annotations,
                metadata={**doc.metadata, "chunk": str(chunk_idx)},
            )
        )
        if end >= text_len:
            break
        pos = max(pos + stride_chars, end - 120) if end < text_len else text_len
        if pos >= end:
            pos = end
        chunk_idx += 1
    return chunks


def load_privacy_bench(
    data_dir: Path | str = Path("data/raw/privacy_bench/human_annotations"),
    *,
    include_documents: bool = True,
    chunk_long_pages: bool = True,
) -> dict[str, list[AnnotatedDocument]]:
    """Load pinned TonicAI/Privacy-Bench v2.5 human annotations into persona-disjoint splits."""
    base = Path(data_dir)
    if not base.exists():
        raise FileNotFoundError(f"Privacy-Bench human annotations directory not found: {base}")

    by_split: dict[str, list[AnnotatedDocument]] = {"train": [], "dev": [], "test": []}
    for split, exports in PRIVACY_BENCH_SPLITS.items():
        for export_name in exports:
            sources = [("", "privacy_bench_message")]
            if include_documents:
                sources.append(("_documents", "privacy_bench_document"))
            for suffix, fmt_kind in sources:
                path = base / f"{export_name}{suffix}.jsonl"
                if not path.exists():
                    raise FileNotFoundError(f"Missing Privacy-Bench file: {path}")
                for row_idx, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    text = row["text"]
                    meta = row.get("meta", {})
                    row_id = str(meta.get("row_id", f"row-{row_idx}"))
                    page = meta.get("page")
                    doc_id = f"pb:{export_name}:{fmt_kind}:{row_id}" + (f":p{page}" if page is not None else "")
                    spans, distractors = _merge_privacy_bench_spans(text, row.get("ground_truth_spans", []))
                    doc = AnnotatedDocument(
                        doc_id=doc_id,
                        text=text,
                        spans=spans,
                        split=split,
                        domain="privacy_bench_v2_5",
                        format_kind=fmt_kind,
                        world_id=export_name,
                        record_id=row_id,
                        field_name="body",
                        distractors=distractors,
                        incomplete_annotations=False,
                        metadata={
                            "export": export_name,
                            "source_format": str(meta.get("format", "message")),
                            "pinned_sha": PRIVACY_BENCH_PINNED_SHA,
                        },
                    )
                    if chunk_long_pages and fmt_kind == "privacy_bench_document":
                        by_split[split].extend(_chunk_document(doc))
                    else:
                        by_split[split].append(doc)
    return by_split


def load_privacy_bench_incomplete(
    path: Path | str = Path("data/raw/privacy_bench/ground_truth/aaron_pfizer/spans.jsonl"),
    *,
    limit: int | None = 200,
) -> list[AnnotatedDocument]:
    """Load a generated-ground-truth Privacy-Bench export flagged as incomplete_annotations=True."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Missing incomplete-GT file: {file_path}")
    docs: list[AnnotatedDocument] = []
    for row_idx, line in enumerate(file_path.read_text(encoding="utf-8").splitlines()):
        if not line.strip():
            continue
        if limit is not None and len(docs) >= limit:
            break
        row = json.loads(line)
        text = row["text"]
        meta = row.get("meta", {})
        row_id = str(meta.get("row_id", f"row-{row_idx}"))
        spans, distractors = _merge_privacy_bench_spans(text, row.get("ground_truth_spans", []))
        docs.append(
            AnnotatedDocument(
                doc_id=f"pb_incomplete:aaron_pfizer:{row_id}",
                text=text,
                spans=spans,
                split="diagnostic",
                domain="privacy_bench_v2_5_incomplete_gt",
                format_kind="privacy_bench_generated_gt",
                world_id="aaron_pfizer",
                record_id=row_id,
                field_name="body",
                distractors=distractors,
                incomplete_annotations=True,
                metadata={"export": "aaron_pfizer", "pinned_sha": PRIVACY_BENCH_PINNED_SHA},
            )
        )
    return docs

