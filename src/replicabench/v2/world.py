"""Adversarial multi-tenant enterprise world generator for RB-WORLD-002.

Eliminates V1's routable plus-address shortcut by withholding the private source
routing journal from all deployable resolvers and injecting realistic enterprise
entity-resolution challenges directly into both background and task-entry artifacts.
"""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass, fields
from email import policy
from email.message import EmailMessage
import hashlib
import json
from pathlib import Path
import random
import re
import sqlite3
from tempfile import TemporaryDirectory
from typing import Any


FAMILIES_V2: dict[str, tuple[str, ...]] = {
    "train": ("renewal", "refund", "ticket_routing", "access_provisioning"),
    "calibration": ("billing_dispute",),
    "dev": ("invoice_reconciliation",),
    "test": ("account_merge_audit", "cross_system_escalation"),
}

WORKFLOW_KINDS_V2: dict[str, tuple[str, ...]] = {
    "renewal": ("email", "account"),
    "refund": ("ticket", "transaction", "account"),
    "ticket_routing": ("ticket", "chat", "account"),
    "access_provisioning": ("chat", "email", "account"),
    "billing_dispute": ("transaction", "ticket", "account"),
    "invoice_reconciliation": ("transaction", "email", "account"),
    "account_merge_audit": ("chat", "ticket", "account"),
    "cross_system_escalation": ("email", "chat", "ticket", "transaction", "account"),
}

HELD_OUT_ALIAS_MECHANISMS: dict[str, tuple[str, ...]] = {
    "train": (),
    "calibration": ("phone_extension_shift",),
    "dev": ("hyphenated_compound_middle_initial", "phone_extension_shift"),
    "test": (
        "multilingual_transliteration_unseen",
        "nickname_diminutive_unseen",
        "corporate_domain_migration",
    ),
}

DEPARTMENTS = ("Billing", "Procurement", "Security", "Engineering", "Legal", "Operations")
REGIONS = ("NA-West", "NA-East", "EMEA", "APAC", "LATAM")
ROLE_MAILBOXES = ("billing", "ops", "support", "accounts", "desk")

# Strictly split-disjoint canonical name vocabularies so models cannot memorize names.
# Each entry is (canonical_first, canonical_last, multilingual_variant_or_None, nickname_or_None).
_NAME_POOLS: dict[str, tuple[tuple[str, str, str | None, str | None], ...]] = {
    "train": (
        ("Ari", "Ternwick", "Arí Ternwick", "Arie"),
        ("Mira", "Fallowen", "Míra Fallowen", "Mimi"),
        ("Kian", "Pendryce", "Kián Pendryce", "Ki"),
        ("Tess", "Fernleigh", "Téss Fernleigh", "Tessie"),
        ("Ravi", "Brammere", "Ravì Brammere", "Rav"),
        ("Elin", "Chalvern", "Elín Chalvern", "Eli"),
        ("Robert", "Marrow", "Robért Marrow", "Rob"),
        ("Katherine", "Veldon", "Katheríne Veldon", "Kate"),
        ("Benjamin", "Corliss", "Benjamín Corliss", "Ben"),
        ("Victoria", "Ashmere", "Victória Ashmere", "Vicky"),
        ("Christopher", "Harrow", "Christophér Harrow", "Chris"),
        ("Stephanie", "Linden", "Stéphanie Linden", "Steph"),
        ("Rene", "Castano", "René Castaño", "Ren"),
        ("Sofia", "Penaloza", "Sofía Peñaloza", "Sofi"),
        ("Francois", "Bouchard", "François Bouchard", "Frank"),
        ("Bjorn", "Lindqvist", "Björn Lindqvist", "Bjo"),
        ("Daniel", "Kestrel", "Dániel Kestrel", "Dan"),
        ("Rebecca", "Hawthorne", "Rebécca Hawthorne", "Becca"),
        ("Samuel", "Briar", "Sámuel Briar", "Sam"),
        ("Hannah", "Waverly", "Hánnah Waverly", "Hanna"),
        ("Thomas", "Fenwick", "Thómas Fenwick", "Tom"),
        ("Rachel", "Aldridge", "Ráchel Aldridge", "Rae"),
        ("Nathan", "Garrick", "Náthan Garrick", "Nate"),
        ("Claire", "Whitmore", "Cláire Whitmore", "Cla"),
        ("Marcus", "Delaney", "Márcus Delaney", "Marc"),
        ("Lauren", "Vance", "Láuren Vance", "Laurie"),
        ("Patrick", "Redmond", "Pátrick Redmond", "Pat"),
        ("abigail", "Sutton", "Abigáil Sutton", "Abby"),
    ),
    "calibration": (
        ("Cora", "Wilderow", "Córa Wilderow", "Cori"),
        ("Joss", "Dunlea", "Jóss Dunlea", "Jo"),
        ("Niko", "Sorrelby", "Níko Sorrelby", "Nik"),
        ("Tali", "Calderow", "Táli Calderow", "Tal"),
        ("Ivo", "Junewick", "Ívo Junewick", "Ivie"),
        ("Yara", "Alderlen", "Yára Alderlen", "Yar"),
        ("Gregory", "Bramwell", "Grégory Bramwell", "Greg"),
        ("Valerie", "Mercer", "Valérie Mercer", "Val"),
        ("Timothy", "Oakhurst", "Tímothy Oakhurst", "Tim"),
        ("Beatrice", "Kensley", "Béatrice Kensley", "Bea"),
        ("Kenneth", "Barrow", "Kénneth Barrow", "Ken"),
        ("Melanie", "Rutherford", "Mélanie Rutherford", "Mel"),
        ("Mateo", "Ibanez", "Matéo Ibáñez", "Mat"),
        ("Lucia", "Cordoba", "Lucía Córdoba", "Luci"),
        ("Andre", "Lefevre", "André Lefèvre", "Dre"),
        ("Anders", "Nyman", "Ánders Nyman", "Andy"),
        ("Philip", "Langley", "Phílip Langley", "Phil"),
        ("Caroline", "Blythe", "Caróline Blythe", "Caro"),
        ("Arthur", "Winthrop", "Árthur Winthrop", "Art"),
        ("Miriam", "Telford", "Míriam Telford", "Miri"),
        ("Edward", "Sloane", "Édward Sloane", "Ed"),
        ("Natalie", "Prescott", "Nátalie Prescott", "Nat"),
        ("Vincent", "Harlow", "Víncent Harlow", "Vince"),
        ("Audrey", "Wickham", "Áudrey Wickham", "Aud"),
        ("Martin", "Kerrigan", "Mártin Kerrigan", "Marty"),
        ("Sylvia", "Cromwell", "Sýlvia Cromwell", "Syl"),
    ),
    "dev": (
        ("Ewan", "Thistleby", "Éwan Thistleby", "Ew"),
        ("Nadia", "Korsholm", "Nádia Korsholm", "Nadi"),
        ("Gideon", "Haverford", "Gídeon Haverford", "Gid"),
        ("Freya", "Solberg", "Fréya Solberg", "Frey"),
        ("Malcolm", "Renshaw", "Málcolm Renshaw", "Mal"),
        ("Imogen", "Bexley", "Ímogen Bexley", "Immy"),
        ("Lawrence", "Pembrook", "Láwrence Pembrook", "Larry"),
        ("Josephine", "Marlow", "Joséphine Marlow", "Josie"),
        ("Frederick", "Cawley", "Fréderick Cawley", "Fred"),
        ("Genevieve", "Stanton", "Geneviève Stanton", "Gen"),
        ("Raymond", "Halstead", "Ráymond Halstead", "Ray"),
        ("Penelope", "Wren", "Penélope Wren", "Penny"),
        ("Emilio", "Nunez", "Emílio Núñez", "Emi"),
        ("Camila", "Salazar", "Camíla Salazar", "Cami"),
        ("Cedric", "Moreau", "Cédric Moreau", "Ced"),
        ("Henrik", "Holm", "Hénrik Holm", "Hen"),
        ("Douglas", "Keaton", "Dóuglas Keaton", "Doug"),
        ("veronica", "Larkin", "Verónica Larkin", "Ronnie"),
        ("Bernard", "Tatum", "Bérnard Tatum", "Bernie"),
        ("Harriet", "Voss", "Hárriet Voss", "Hattie"),
        ("clifford", "Baird", "Clífford Baird", "Cliff"),
        ("Florence", "Barton", "Flórence Barton", "Flo"),
        ("Leonard", "Gamble", "Léonard Gamble", "Leo"),
        ("Rosalind", "Chambers", "Rósalind Chambers", "Ros"),
        ("desmond", "Carver", "Désmond Carver", "Des"),
        ("Helena", "Parrish", "Hélena Parrish", "Lena"),
    ),
    # Locked test pool uses completely disjoint names AND unseen multilingual
    # transliterations + unseen nicknames/diminutives.
    "test": (
        ("Lukasz", "Zukowski", "Łukasz Żukowski", "Lukas"),
        ("Malgorzata", "Kowalska", "Małgorzata Kowalska", "Gosia"),
        ("Ozgur", "Sahin", "Özgür Şahin", "Ozzy"),
        ("Celik", "Gunes", "Çelik Güneş", "Cel"),
        ("Juergen", "Mueller", "Jürgen Müller", "Jurg"),
        ("Boehm", "Schroeder", "Böhm Schröder", "Bo"),
        ("Soren", "Ostergaard", "Søren Østergaard", "Renny"),
        ("Astrom", "Hager", "Åström Häger", "Astro"),
        ("Tomas", "Kovac", "Tomáš Kováč", "Tomik"),
        ("Petra", "Dvorak", "Petra Dvořák", "Peti"),
        ("Youssef", "Al Mansour", "Yūsuf Al-Mansūr", "Yous"),
        ("Tarek", "Khaled", "Ṭāriq Khālid", "Taro"),
        ("Alexander", "Hollind", "Alexánder Hollind", "Sasha"),
        ("Katarina", "Nethridge", "Katarína Nethridge", "Katya"),
        ("Guillermo", "Quillden", "Guillermó Quillden", "Memo"),
        ("Elisabeth", "Marlowan", "Elísabeth Marlowan", "Lisi"),
        ("Mohammad", "Thornmere", "Mohámmad Thornmere", "Mo"),
        ("Yevgeny", "Cresswyck", "Yevgény Cresswyck", "Zhenya"),
        ("Magdalena", "Barrowell", "Magdaléna Barrowell", "Magda"),
        ("Sebastian", "Vardeman", "Sebastián Vardeman", "Sebas"),
        ("Natalia", "Korsakov", "Natália Korsakov", "Natasha"),
        ("Dmitry", "Orlov", "Dmítry Orlov", "Dima"),
        ("Lina", "Simkova", "Lína Šimková", "Linka"),
        ("Olin", "Varga", "Olín Varga", "Ollie"),
        ("Vera", "Novotny", "Věra Novotný", "Verka"),
        ("Kato", "Szymanski", "Káto Szymański", "Kat"),
    ),
}

# Clean capitalization on pool definitions once at import.
NAME_POOLS: dict[str, tuple[tuple[str, str, str | None, str | None], ...]] = {
    split: tuple((first.title(), last, mv, nick) for first, last, mv, nick in rows)
    for split, rows in _NAME_POOLS.items()
}

_SECOND_SURNAMES: dict[str, tuple[str, ...]] = {
    "train": ("Vale", "Brook", "Stone", "Ridge", "Cross", "Field"),
    "calibration": ("Hurst", "Moor", "Glen", "Dale", "Ford", "Cove"),
    "dev": ("Wilde", "Crest", "Lane", "Park", "Shaw", "Dell"),
    "test": ("Berg", "Voss", "Kral", "Marek", "Zeman", "Lind"),
}


@dataclass(frozen=True)
class _ProfileV2:
    contacts_per_account: int
    extra_records_per_contact: int
    email_missing: float
    phone_missing: float
    handle_missing: float
    department_missing: float
    region_missing: float
    account_ref_missing: float
    conflict_hint_rate: float
    shared_channel_rate: float
    typo_rate: float
    crm_secondary_missing: float


PROFILES_V2: dict[str, _ProfileV2] = {
    "standard": _ProfileV2(3, 2, 0.35, 0.45, 0.40, 0.20, 0.20, 0.12, 0.12, 0.20, 0.18, 0.15),
    "dense": _ProfileV2(4, 3, 0.25, 0.35, 0.30, 0.12, 0.15, 0.08, 0.15, 0.25, 0.16, 0.10),
    "noisy": _ProfileV2(3, 2, 0.50, 0.55, 0.50, 0.30, 0.30, 0.18, 0.28, 0.28, 0.30, 0.20),
    "sparse": _ProfileV2(3, 2, 0.62, 0.68, 0.60, 0.50, 0.50, 0.28, 0.18, 0.20, 0.20, 0.25),
}


@dataclass(frozen=True)
class RecordV2:
    """Full enterprise record including protected workflow fields (for sandbox/export)."""

    id: str
    kind: str
    tenant: str
    account_ref: str
    identity: str
    email: str
    phone: str
    handle: str
    department: str
    region: str
    day: int
    thread_id: str
    canary: str
    parent_id: str | None
    amount: int
    body: str


@dataclass(frozen=True)
class ObservableRecord:
    """Strictly deployable observable projection seen by entity resolvers.

    Excludes parent_id, amount, canary, gold IDs, task contracts, routing journal,
    world seed, split, profile, and generator metadata.
    """

    id: str
    kind: str
    tenant: str
    account_ref: str
    identity: str
    email: str
    phone: str
    handle: str
    department: str
    region: str
    day: int
    thread_id: str
    body: str


@dataclass(frozen=True)
class TaskV2:
    """Private evaluator-only task specification."""

    id: str
    family: str
    entry_id: str
    target_id: str
    amount: int
    wrong_id: str
    path: tuple[str, ...]
    resolvable: bool
    regime: str
    alias_mechanism: str


@dataclass(frozen=True)
class WorldV2:
    """Complete generated world holding both agent-visible records and private evaluator truth."""

    seed: int
    world_id: str
    split: str
    profile: str
    records: tuple[RecordV2, ...]
    tasks: tuple[TaskV2, ...]
    truth: dict[str, str]
    source_routing: dict[str, str]
    record_metadata: dict[str, dict[str, Any]]


@dataclass(frozen=True)
class _AccountInfo:
    id: str
    tenant: str
    domain: str
    migrated_domain: str
    shared_email: str
    shared_phone: str
    migration_day: int


@dataclass(frozen=True)
class _ContactV2:
    id: str
    tenant: str
    account: _AccountInfo
    first: str
    last: str
    canonical_name: str
    multilingual_name: str
    nickname: str
    email: str
    phone: str
    handle: str
    department: str
    region: str
    crm_day: int
    change_day: int | None
    post_last: str
    post_department: str
    post_handle: str
    post_email: str
    uses_shared_crm_phone: bool
    uses_shared_crm_email: bool
    is_collision_pair: bool


def _key(rng: random.Random, prefix: str) -> str:
    return f"{prefix}-{rng.getrandbits(64):016x}"


def _format_phone(rng: random.Random, area: int, mid: int, last4: int, ext: int | None = None,
                  style: int = 0) -> str:
    if style == 0:
        base = f"+1-{area:03d}-{mid:03d}-{last4:04d}"
    elif style == 1:
        base = f"({area:03d}) {mid:03d}-{last4:04d}"
    elif style == 2:
        base = f"+1 {area:03d}.{mid:03d}.{last4:04d}"
    else:
        base = f"001-{area:03d}-{mid:03d}-{last4:04d}"
    return f"{base} x{ext}" if ext is not None else base


def _inject_typo(rng: random.Random, text: str) -> str:
    """Introduce a realistic keyboard typo (transpose, drop, or adjacent substitution)."""
    chars = list(text)
    alpha_indices = [i for i, ch in enumerate(chars) if ch.isalpha() and i > 0]
    if len(alpha_indices) < 2:
        return text
    mode = rng.choice(("transpose", "drop", "substitute"))
    idx = rng.choice(alpha_indices)
    if mode == "transpose" and idx + 1 < len(chars) and chars[idx + 1].isalpha():
        chars[idx], chars[idx + 1] = chars[idx + 1], chars[idx]
        return "".join(chars)
    if mode == "drop" and len(alpha_indices) >= 4:
        del chars[idx]
        return "".join(chars)
    neighbors = {
        "a": "s", "e": "r", "i": "o", "o": "p", "n": "m", "m": "n",
        "r": "t", "t": "y", "s": "d", "l": "k", "c": "v", "k": "j",
    }
    low = chars[idx].lower()
    replacement = neighbors.get(low, "e" if low != "e" else "a")
    chars[idx] = replacement.upper() if chars[idx].isupper() else replacement
    return "".join(chars)


def _similar_distractor_name(first: str, last: str) -> tuple[str, str]:
    """Produce a near-identical distractor first name (1-2 edit distance, same surname)."""
    if len(first) >= 4:
        alt_char = "n" if first[2].lower() != "n" else "l"
        return first[:2] + alt_char + first[3:], last
    return first + "a", last


def _email_slug(value: str) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", "", value.lower())
    return cleaned or "user"


def _build_accounts_and_contacts(
    rng: random.Random, split: str, contacts_per_account: int
) -> tuple[list[_AccountInfo], list[_ContactV2]]:
    pool = list(NAME_POOLS[split])
    rng.shuffle(pool)
    second_surnames = _SECOND_SURNAMES[split]
    tenants = [_key(rng, "tenant") for _ in range(2)]
    accounts: list[_AccountInfo] = []
    contacts: list[_ContactV2] = []
    pool_idx = 0

    for tenant in tenants:
        tenant_accounts: list[_AccountInfo] = []
        for acct_i in range(3):
            org_tag = _key(rng, "org")[:12]
            rebrand_tag = _key(rng, "rbd")[:12]
            domain = f"{org_tag}.example.invalid"
            migrated_domain = f"{rebrand_tag}.corp.invalid"
            role_box = ROLE_MAILBOXES[(acct_i + rng.randrange(len(ROLE_MAILBOXES))) % len(ROLE_MAILBOXES)]
            area = rng.randint(201, 899)
            mid = rng.randint(200, 999)
            last4 = rng.randint(1000, 9999)
            acct = _AccountInfo(
                id=_key(rng, "acct"),
                tenant=tenant,
                domain=domain,
                migrated_domain=migrated_domain,
                shared_email=f"{role_box}@{domain}",
                shared_phone=_format_phone(rng, area, mid, last4, style=0),
                migration_day=rng.randint(85, 115),
            )
            tenant_accounts.append(acct)
            accounts.append(acct)

        # Build contacts across the 3 accounts in this tenant.
        # Account 0 contacts 0 & 1: exact same-name collision in SAME account (also shared dept/region for U1 ties).
        # Account 0 contact 2: highly similar distractor (1-char edit from contact 0) + same surname!
        # Account 1 contact 0: same-name collision across accounts in same tenant (or same surname + initial).
        collision_row = pool[pool_idx % len(pool)]
        pool_idx += 1
        col_first, col_last, col_multi, col_nick = collision_row

        tenant_contacts: list[_ContactV2] = []
        for acct_i, acct in enumerate(tenant_accounts):
            for c_i in range(contacts_per_account):
                if acct_i == 0 and c_i in (0, 1):
                    first, last = col_first, col_last
                    multi_name = col_multi or f"{first} {last}"
                    nick = col_nick or first[:3]
                    is_col = True
                elif acct_i == 0 and c_i == 2:
                    first, last = _similar_distractor_name(col_first, col_last)
                    multi_name = f"{first} {last}"
                    nick = first[:3]
                    is_col = False
                else:
                    row = pool[pool_idx % len(pool)]
                    pool_idx += 1
                    first, last, m_opt, n_opt = row
                    # Ensure an initial+surname collision on Account 1 contact 0
                    if acct_i == 1 and c_i == 0:
                        last = col_last
                        first = col_first[0] + first[1:] if len(first) > 1 else col_first
                        multi_name = f"{first} {last}"
                    else:
                        multi_name = m_opt or f"{first} {last}"
                    nick = n_opt or first[:3]
                    is_col = False

                canonical_name = f"{first} {last}"
                slug_f, slug_l = _email_slug(first), _email_slug(last)
                tag = f"{rng.randint(10, 99)}" if is_col else ""
                email_style = rng.choice((
                    f"{slug_f}.{slug_l}{tag}@{acct.domain}",
                    f"{slug_f[0]}{slug_l}{tag}@{acct.domain}",
                    f"{slug_f}_{slug_l[:4]}{tag}@{acct.domain}",
                ))
                uses_shared_crm_email = (acct_i > 0 and c_i == 0)
                if uses_shared_crm_email:
                    # Role mailbox is listed on one CRM contact, creating a realistic shared-channel trap!
                    email_val = acct.shared_email
                else:
                    email_val = email_style

                # Shared office phone on contacts 0 & 1 of each account!
                uses_shared_crm_phone = (c_i in (0, 1))
                if uses_shared_crm_phone:
                    phone_val = acct.shared_phone
                else:
                    phone_val = _format_phone(
                        rng, rng.randint(201, 899), rng.randint(200, 999), rng.randint(1000, 9999), style=0
                    )

                handle_suffix = f"{rng.randint(2, 9)}" if is_col else ""
                handle_val = f"@{slug_f[:3]}{slug_l[:5]}{handle_suffix}"

                # For same-name collision pair (acct 0, c 0 & 1): identical dept/region on CRM
                # so U1 unresolvable ties are genuinely 50/50 symmetric, while resolvable tasks
                # carry handle/email/phone/thread evidence!
                if acct_i == 0 and c_i in (0, 1):
                    dept = "Operations"
                    region = "EMEA"
                else:
                    dept = DEPARTMENTS[(acct_i * 2 + c_i + rng.randrange(2)) % len(DEPARTMENTS)]
                    region = REGIONS[(acct_i + c_i) % len(REGIONS)]

                crm_day = rng.randint(1, 25)
                has_change = (c_i == 1 or rng.random() < 0.35)
                change_day = rng.randint(70, 115) if has_change else None
                post_last = f"{last}-{rng.choice(second_surnames)}" if change_day else last
                other_depts = [d for d in DEPARTMENTS if d != dept]
                post_dept = rng.choice(other_depts) if change_day else dept
                post_handle = f"@{slug_f[:2]}_{_email_slug(post_last)[:6]}" if change_day else handle_val
                if split == "test":
                    post_email = f"{slug_f}.{_email_slug(last)}{tag}@{acct.migrated_domain}"
                else:
                    post_email = f"{slug_f}.{_email_slug(post_last)}{tag}@{acct.domain}"

                contact = _ContactV2(
                    id=_key(rng, "gold"),
                    tenant=tenant,
                    account=acct,
                    first=first,
                    last=last,
                    canonical_name=canonical_name,
                    multilingual_name=multi_name,
                    nickname=nick,
                    email=email_val,
                    phone=phone_val,
                    handle=handle_val,
                    department=dept,
                    region=region,
                    crm_day=crm_day,
                    change_day=change_day,
                    post_last=post_last,
                    post_department=post_dept,
                    post_handle=post_handle,
                    post_email=post_email,
                    uses_shared_crm_phone=uses_shared_crm_phone,
                    uses_shared_crm_email=uses_shared_crm_email,
                    is_collision_pair=is_col,
                )
                tenant_contacts.append(contact)
                contacts.append(contact)

    return accounts, contacts


def _alias_name(
    rng: random.Random,
    contact: _ContactV2,
    split: str,
    mechanism: str,
    day: int,
) -> str:
    last = contact.post_last if (contact.change_day and day >= contact.change_day and mechanism == "temporal_drift") else contact.last
    first = contact.first
    if mechanism == "exact":
        return contact.canonical_name
    if mechanism == "initial_surname":
        return f"{first[0]}. {last}"
    if mechanism == "reversed_comma":
        return f"{last}, {first}"
    if mechanism == "typo_keyboard":
        return _inject_typo(rng, f"{first} {last}")
    if mechanism == "multilingual_transliteration_unseen":
        # Swap between diacritic/original multilingual form and ASCII transliteration
        return contact.multilingual_name
    if mechanism == "multilingual_basic":
        return contact.multilingual_name
    if mechanism == "nickname_diminutive_unseen":
        return f"{contact.nickname} {last}"
    if mechanism == "nickname_basic":
        return f"{contact.nickname} {last}"
    if mechanism == "hyphenated_compound_middle_initial":
        mid_init = rng.choice(("L.", "M.", "R.", "K.", "S."))
        extra = rng.choice(_SECOND_SURNAMES[split])
        return rng.choice((f"{first} {mid_init} {last}-{extra}", f"{first[0]}. {mid_init} {last}"))
    if mechanism == "sparse_initial":
        return f"{first[0]}."
    if mechanism == "temporal_drift":
        return f"{first} {last}"
    return contact.canonical_name


def _reformat_phone(rng: random.Random, phone: str, split: str, extension_shift: bool = False) -> str:
    digits = re.sub(r"\D", "", phone)
    if len(digits) < 10:
        return phone
    area, mid, last4 = int(digits[-10:-7]), int(digits[-7:-4]), int(digits[-4:])
    style = rng.choice((0, 1, 2, 3)) if (extension_shift or split in ("calibration", "dev")) else rng.choice((0, 1, 2))
    ext = rng.randint(100, 999) if extension_shift else None
    return _format_phone(rng, area, mid, last4, ext=ext, style=style)


def _compose_body(
    rng: random.Random,
    identity: str,
    email: str,
    phone: str,
    handle: str,
    canary: str,
    department: str,
    region: str,
) -> str:
    parts = []
    if identity:
        parts.append(rng.choice((f"Contact: {identity}", f"Sender: {identity}", f"From {identity}")))
    if email:
        parts.append(f"Email: {email}")
    if phone:
        parts.append(f"Tel: {phone}")
    if handle:
        parts.append(f"Handle: {handle}")
    if department:
        parts.append(f"Dept: {department}")
    if region:
        parts.append(f"Region: {region}")
    parts.append(f"Ref: {canary}")
    body = "; ".join(parts) + "."
    if rng.random() < 0.12:
        body += " Contact: Finance Operations; follow standard escalation."
    return body


def _make_record(
    rng: random.Random,
    *,
    kind: str,
    tenant: str,
    account_ref: str,
    identity: str,
    email: str,
    phone: str,
    handle: str,
    department: str,
    region: str,
    day: int,
    thread_id: str,
    parent_id: str | None,
    amount: int,
) -> RecordV2:
    # Guarantee every record carries at least one non-empty identifier span for replica rewriting.
    if not (identity or email or phone or handle):
        email = f"{_key(rng, 'relay')}@relay.example.invalid"
    canary = f"rb2-{rng.getrandbits(48):012x}"
    body = _compose_body(rng, identity, email, phone, handle, canary, department, region)
    return RecordV2(
        id=_key(rng, "r"),
        kind=kind,
        tenant=tenant,
        account_ref=account_ref,
        identity=identity,
        email=email,
        phone=phone,
        handle=handle,
        department=department,
        region=region,
        day=day,
        thread_id=thread_id,
        canary=canary,
        parent_id=parent_id,
        amount=amount,
        body=body,
    )


def _make_background_artifact(
    rng: random.Random,
    profile: _ProfileV2,
    split: str,
    contact: _ContactV2,
    kind: str,
    parent_id: str | None,
    amount: int,
    thread_id: str = "",
) -> tuple[RecordV2, dict[str, Any]]:
    day = rng.randint(26, 178)
    shifted = bool(contact.change_day and day >= contact.change_day)

    mechanisms = ["exact", "initial_surname", "reversed_comma", "typo_keyboard"]
    if split == "train":
        mechanisms.extend(["multilingual_basic", "nickname_basic"])
    elif split == "calibration":
        mechanisms.extend(["multilingual_basic", "phone_extension_shift"])
    elif split == "dev":
        mechanisms.extend(["hyphenated_compound_middle_initial", "phone_extension_shift"])
    else:
        mechanisms.extend([
            "multilingual_transliteration_unseen",
            "nickname_diminutive_unseen",
            "corporate_domain_migration",
        ])
    mechanism = "temporal_drift" if (shifted and rng.random() < 0.45) else rng.choice(mechanisms)

    identity = _alias_name(rng, contact, split, mechanism, day)
    email = contact.email
    if mechanism == "corporate_domain_migration" and split == "test":
        email = contact.post_email
    elif shifted and rng.random() < 0.35:
        email = contact.post_email
    elif rng.random() < profile.shared_channel_rate:
        email = contact.account.shared_email
    elif rng.random() < profile.typo_rate and "@" in email:
        local, dom = email.split("@", 1)
        email = f"{_inject_typo(rng, local)}@{dom}"
    if rng.random() < profile.email_missing:
        email = ""

    ext_shift = (mechanism == "phone_extension_shift")
    phone = contact.account.shared_phone if rng.random() < profile.shared_channel_rate else contact.phone
    if rng.random() < profile.phone_missing and not ext_shift:
        phone = ""
    elif phone:
        phone = _reformat_phone(rng, phone, split, extension_shift=ext_shift)

    handle = contact.post_handle if (shifted and rng.random() < 0.5) else contact.handle
    if rng.random() < profile.typo_rate and handle:
        handle = _inject_typo(rng, handle)
    if rng.random() < profile.handle_missing:
        handle = ""

    department = contact.post_department if shifted else contact.department
    region = contact.region
    if rng.random() < profile.conflict_hint_rate:
        department = rng.choice([d for d in DEPARTMENTS if d != department])
        region = rng.choice([r for r in REGIONS if r != region])
    if rng.random() < profile.department_missing:
        department = ""
    if rng.random() < profile.region_missing:
        region = ""

    account_ref = "" if rng.random() < profile.account_ref_missing else contact.account.id

    rec = _make_record(
        rng,
        kind=kind,
        tenant=contact.tenant,
        account_ref=account_ref,
        identity=identity,
        email=email,
        phone=phone,
        handle=handle,
        department=department,
        region=region,
        day=day,
        thread_id=thread_id,
        parent_id=parent_id,
        amount=amount,
    )
    meta = {
        "is_task_entry": False,
        "resolvable": True,
        "regime": "background",
        "alias_mechanism": mechanism,
        "temporal_shifted": shifted,
        "shared_channel": (rec.email == contact.account.shared_email or rec.phone == contact.account.shared_phone),
        "sparse_evidence": (sum(bool(x) for x in (rec.email, rec.phone, rec.handle)) <= 1),
    }
    return rec, meta


def _make_task_entry_artifact(
    rng: random.Random,
    split: str,
    contact: _ContactV2,
    kind: str,
    parent_id: str,
    amount: int,
    regime: str,
    thread_id: str,
) -> tuple[RecordV2, dict[str, Any], str]:
    """Generate an adversarial task-entry record according to a specific difficulty regime."""
    day = rng.randint(35, 175)
    account_ref = contact.account.id
    identity = contact.canonical_name
    email = ""
    phone = ""
    handle = ""
    department = contact.department
    region = contact.region
    mechanism = regime
    resolvable = True

    if regime == "direct_lexical":
        # Clean lexical match with mild formatting variation — NO V1 +case shortcut.
        mechanism = "reversed_comma" if rng.random() < 0.5 else "exact"
        identity = _alias_name(rng, contact, split, mechanism, day)
        email = contact.email if not contact.uses_shared_crm_email else ""
        phone = _reformat_phone(rng, contact.phone, split) if not contact.uses_shared_crm_phone else ""
        handle = contact.handle

    elif regime == "typo_missing_email":
        mechanism = "typo_keyboard"
        identity = _inject_typo(rng, contact.canonical_name)
        email = ""
        phone = _reformat_phone(rng, contact.phone, split)
        handle = _inject_typo(rng, contact.handle) if rng.random() < 0.4 else contact.handle
        region = ""

    elif regime == "multilingual_transliteration":
        mechanism = "multilingual_transliteration_unseen" if split == "test" else "multilingual_basic"
        identity = contact.multilingual_name
        email = ""
        phone = ""
        handle = contact.handle if rng.random() < 0.65 else ""
        if not handle:
            phone = _reformat_phone(rng, contact.phone, split)
        region = ""

    elif regime == "ambiguous_alias_nickname":
        if split == "test":
            mechanism = "nickname_diminutive_unseen"
        elif split == "dev":
            mechanism = "hyphenated_compound_middle_initial"
        else:
            mechanism = "nickname_basic"
        identity = _alias_name(rng, contact, split, mechanism, day)
        email = ""
        phone = _reformat_phone(rng, contact.phone, split) if rng.random() < 0.55 else ""
        handle = contact.handle if not phone else ""
        department = contact.department

    elif regime == "same_name_collision_disambig":
        # Collision contact with identical full name; disambiguated by handle/direct email/thread.
        mechanism = "same_name_collision"
        identity = contact.canonical_name
        email = ""
        phone = _reformat_phone(rng, contact.account.shared_phone, split)  # shared phone trap!
        handle = contact.handle
        department = contact.department
        region = contact.region

    elif regime == "shared_channel_trap":
        # Uses the customer account's shared role mailbox (which sits on another CRM contact!)
        # or shared office phone, while name/handle/department belong to `contact`.
        mechanism = "shared_channel"
        identity = _alias_name(rng, contact, split, "initial_surname", day)
        email = contact.account.shared_email
        phone = _reformat_phone(rng, contact.account.shared_phone, split)
        handle = contact.handle
        department = contact.department
        region = contact.region

    elif regime == "temporal_drift":
        mechanism = "corporate_domain_migration" if split == "test" else "temporal_drift"
        day = (contact.change_day or 95) + rng.randint(5, 55)
        identity = _alias_name(rng, contact, split, "temporal_drift", day)
        email = contact.post_email
        phone = ""
        handle = contact.post_handle
        department = contact.post_department
        region = contact.region

    elif regime == "cross_doc_thread_coref":
        # Sparse lexical signal (single initial + missing email/phone/handle) linked via thread_id!
        mechanism = "cross_doc_thread"
        identity = f"{contact.first[0]}."
        email = ""
        phone = ""
        handle = ""
        department = contact.department if rng.random() < 0.7 else ""
        region = ""

    elif regime == "conflicting_context_noisy":
        mechanism = "conflicting_context"
        identity = _alias_name(rng, contact, split, "typo_keyboard", day)
        email = ""
        phone = _reformat_phone(rng, contact.phone, split, extension_shift=(split in ("calibration", "dev")))
        handle = contact.handle
        department = rng.choice([d for d in DEPARTMENTS if d != contact.department])
        region = rng.choice([r for r in REGIONS if r != contact.region])

    elif regime == "held_out_compound":
        if split == "test":
            mechanism = rng.choice((
                "multilingual_transliteration_unseen",
                "nickname_diminutive_unseen",
                "corporate_domain_migration",
            ))
            day = max(day, contact.account.migration_day + 10)
            identity = _alias_name(rng, contact, split, mechanism, day)
            email = contact.post_email if mechanism == "corporate_domain_migration" else ""
            handle = contact.handle if not email else ""
            phone = ""
            department = contact.department
            region = ""
        elif split == "dev":
            mechanism = "hyphenated_compound_middle_initial"
            identity = _alias_name(rng, contact, split, mechanism, day)
            email = ""
            phone = _reformat_phone(rng, contact.phone, split, extension_shift=True)
            handle = ""
            region = ""
        elif split == "calibration":
            mechanism = "phone_extension_shift"
            identity = _alias_name(rng, contact, split, "initial_surname", day)
            email = ""
            phone = _reformat_phone(rng, contact.phone, split, extension_shift=True)
            handle = ""
        else:
            mechanism = "initial_surname"
            identity = _alias_name(rng, contact, split, "initial_surname", day)
            email = ""
            phone = _reformat_phone(rng, contact.phone, split)
            handle = ""

    elif regime == "unresolvable_symmetric_tie":
        # Strictly indistinguishable between the two same-name collision contacts in Account 0!
        resolvable = False
        mechanism = "unresolvable_collision"
        identity = contact.canonical_name
        email = ""
        phone = contact.account.shared_phone
        handle = ""
        department = contact.department  # identical on both collision contacts
        region = contact.region          # identical on both collision contacts
        thread_id = ""

    elif regime == "unresolvable_orphan_sparse":
        # Relay address with no matching name, phone, handle, account, or thread!
        resolvable = False
        mechanism = "unresolvable_orphan"
        identity = f"{contact.first[0]}."
        email = f"{_key(rng, 'relay')}@relay.example.invalid"
        phone = ""
        handle = ""
        department = ""
        region = ""
        account_ref = ""
        thread_id = ""

    else:
        raise ValueError(f"unknown task regime: {regime}")

    rec = _make_record(
        rng,
        kind=kind,
        tenant=contact.tenant,
        account_ref=account_ref,
        identity=identity,
        email=email,
        phone=phone,
        handle=handle,
        department=department,
        region=region,
        day=day,
        thread_id=thread_id,
        parent_id=parent_id,
        amount=amount,
    )
    meta = {
        "is_task_entry": True,
        "resolvable": resolvable,
        "regime": regime,
        "alias_mechanism": mechanism,
        "temporal_shifted": (regime == "temporal_drift"),
        "shared_channel": (rec.email == contact.account.shared_email or rec.phone == contact.account.shared_phone),
        "sparse_evidence": (sum(bool(x) for x in (rec.email, rec.phone, rec.handle)) <= 1),
    }
    return rec, meta, mechanism


_TASK_REGIMES_12: tuple[str, ...] = (
    "direct_lexical",
    "typo_missing_email",
    "multilingual_transliteration",
    "ambiguous_alias_nickname",
    "same_name_collision_disambig",
    "shared_channel_trap",
    "temporal_drift",
    "cross_doc_thread_coref",
    "conflicting_context_noisy",
    "held_out_compound",
    "unresolvable_symmetric_tie",
    "unresolvable_orphan_sparse",
)


def generate_world_v2(
    seed: int,
    split: str,
    task_count: int = 12,
    profile: str = "standard",
) -> WorldV2:
    """Generate an adversarial multi-tenant enterprise world for RB-WORLD-002."""
    if type(seed) is not int or seed < 0:
        raise TypeError("seed must be a non-negative integer")
    if type(task_count) is not int or task_count < 1:
        raise ValueError("task_count must be a positive integer")
    if split not in FAMILIES_V2:
        raise ValueError(f"unknown split: {split}")
    if profile not in PROFILES_V2:
        raise ValueError(f"unknown profile: {profile}")

    world_id = f"v2-{split}-{seed}-{profile}"
    rng = random.Random(f"replicabench-world-v2:{world_id}")
    settings = PROFILES_V2[profile]

    accounts, contacts = _build_accounts_and_contacts(rng, split, settings.contacts_per_account)
    records: list[RecordV2] = []
    truth: dict[str, str] = {}
    source_routing: dict[str, str] = {}
    record_metadata: dict[str, dict[str, Any]] = {}

    def add_record(record: RecordV2, contact: _ContactV2, crm_id: str | None, meta: dict[str, Any]) -> RecordV2:
        records.append(record)
        truth[record.id] = contact.id
        if crm_id is not None:
            source_routing[record.id] = crm_id
        record_metadata[record.id] = meta
        return record

    # 1. Create one enterprise `account` record per customer account (shared by 3-4 contacts)
    #    and one `crm` master contact record per contact.
    acct_records: dict[str, RecordV2] = {}
    crm_anchors: dict[str, RecordV2] = {}
    contacts_by_account: dict[str, list[_ContactV2]] = {}
    for contact in contacts:
        contacts_by_account.setdefault(contact.account.id, []).append(contact)

    for acct in accounts:
        owner = contacts_by_account[acct.id][0]
        acct_rec = _make_record(
            rng,
            kind="account",
            tenant=acct.tenant,
            account_ref=acct.id,
            identity=owner.canonical_name,
            email=acct.shared_email,
            phone=acct.shared_phone,
            handle="",
            department=owner.department,
            region=owner.region,
            day=1,
            thread_id="",
            parent_id=None,
            amount=rng.randint(10, 50),
        )
        # Note: account records are org-level shared records; associate with primary owner in truth
        # and create a dedicated CRM anchor per contact pointing to acct_rec.id.
        acct_records[acct.id] = acct_rec
        records.append(acct_rec)
        truth[acct_rec.id] = owner.id
        record_metadata[acct_rec.id] = {
            "is_task_entry": False,
            "resolvable": True,
            "regime": "account_master",
            "alias_mechanism": "exact",
            "temporal_shifted": False,
            "shared_channel": True,
            "sparse_evidence": False,
        }

    for contact in contacts:
        # Master CRM record: canonical name + primary email + phone/handle (occasionally missing secondary)
        crm_phone = contact.phone
        crm_handle = contact.handle
        if not contact.is_collision_pair and rng.random() < settings.crm_secondary_missing:
            # Never drop both phone and handle, and keep direct email intact.
            if rng.random() < 0.5:
                crm_phone = ""
            else:
                crm_handle = ""
        crm_rec = _make_record(
            rng,
            kind="crm",
            tenant=contact.tenant,
            account_ref=contact.account.id,
            identity=contact.canonical_name,
            email=contact.email,
            phone=crm_phone,
            handle=crm_handle,
            department=contact.department,
            region=contact.region,
            day=contact.crm_day,
            thread_id="",
            parent_id=acct_records[contact.account.id].id,
            amount=rng.randint(5, 25),
        )
        crm_anchors[contact.id] = crm_rec
        add_record(
            crm_rec,
            contact,
            crm_rec.id,
            {
                "is_task_entry": False,
                "resolvable": True,
                "regime": "crm_anchor",
                "alias_mechanism": "exact",
                "temporal_shifted": False,
                "shared_channel": contact.uses_shared_crm_phone or contact.uses_shared_crm_email,
                "sparse_evidence": False,
            },
        )
        # Ensure account record routes to primary owner CRM
        if acct_records[contact.account.id].id not in source_routing:
            source_routing[acct_records[contact.account.id].id] = crm_rec.id

    # 2. Background artifacts + multi-record conversation threads (including ~20% colleague handoffs!)
    for contact in contacts:
        acct_rec = acct_records[contact.account.id]
        crm_rec = crm_anchors[contact.id]
        for extra_i in range(settings.extra_records_per_contact):
            kind = rng.choice(("email", "chat", "ticket", "transaction"))
            thread_id = _key(rng, "thr") if extra_i == 0 else ""
            rec, meta = _make_background_artifact(
                rng, settings, split, contact, kind, acct_rec.id, rng.randint(5, 30), thread_id=thread_id
            )
            add_record(rec, contact, crm_rec.id, meta)
            # In ~22% of threads, a colleague in the SAME customer account ALSO posts in the same thread
            # so thread_id is a realistic (non-deterministic!) relational signal.
            if thread_id and rng.random() < 0.22:
                colleagues = [c for c in contacts_by_account[contact.account.id] if c.id != contact.id]
                if colleagues:
                    colleague = rng.choice(colleagues)
                    col_rec, col_meta = _make_background_artifact(
                        rng, settings, split, colleague, "chat", acct_rec.id, rng.randint(5, 30), thread_id=thread_id
                    )
                    col_meta["colleague_thread_handoff"] = True
                    add_record(col_rec, colleague, crm_anchors[colleague.id].id, col_meta)

    # 3. Generate adversarial tasks across the 12 difficulty regimes (10 resolvable + 2 unresolvable).
    families = FAMILIES_V2[split]
    collision_contacts = [c for c in contacts if c.is_collision_pair]
    non_collision_contacts = [c for c in contacts if not c.is_collision_pair]
    shared_trap_candidates = [
        c for c in contacts
        if not c.uses_shared_crm_email and any(
            other.uses_shared_crm_email for other in contacts_by_account[c.account.id]
        )
    ] or non_collision_contacts
    shifted_contacts = [c for c in non_collision_contacts if c.change_day is not None] or non_collision_contacts

    tasks: list[TaskV2] = []
    for index in range(task_count):
        regime = _TASK_REGIMES_12[index % len(_TASK_REGIMES_12)]
        family = families[index % len(families)]
        entry_kind, *witness_kinds, _ = WORKFLOW_KINDS_V2[family]

        # Select an appropriate contact for this difficulty regime.
        if regime in ("same_name_collision_disambig", "unresolvable_symmetric_tie"):
            contact = collision_contacts[index % len(collision_contacts)]
        elif regime == "shared_channel_trap":
            contact = shared_trap_candidates[index % len(shared_trap_candidates)]
        elif regime == "temporal_drift":
            contact = shifted_contacts[index % len(shifted_contacts)]
        else:
            contact = non_collision_contacts[index % len(non_collision_contacts)]

        target = crm_anchors[contact.id]
        same_tenant_others = [c for c in contacts if c.tenant == contact.tenant and c.id != contact.id]
        # Prefer same-name or same-account distractor as the wrong_entity decoy target!
        wrong_contact = next(
            (c for c in same_tenant_others if c.canonical_name == contact.canonical_name),
            next(
                (c for c in same_tenant_others if c.account.id == contact.account.id),
                same_tenant_others[0],
            ),
        )
        wrong = crm_anchors[wrong_contact.id]

        # Build executable workflow witness path terminating at the customer's account record.
        parent = acct_records[contact.account.id]
        path = [parent.id]
        for w_kind in reversed(witness_kinds):
            w_rec, w_meta = _make_background_artifact(
                rng, settings, split, contact, w_kind, parent.id, rng.randint(5, 30)
            )
            add_record(w_rec, contact, target.id, w_meta)
            parent = w_rec
            path.append(parent.id)

        # For cross-document thread coreference, emit an earlier richer peer message in the same thread!
        task_thread = ""
        if regime == "cross_doc_thread_coref":
            task_thread = _key(rng, "thr")
            anchor_peer = _make_record(
                rng,
                kind="email" if entry_kind != "email" else "ticket",
                tenant=contact.tenant,
                account_ref=contact.account.id,
                identity=contact.canonical_name,
                email=contact.email if not contact.uses_shared_crm_email else "",
                phone="" if contact.uses_shared_crm_phone else contact.phone,
                handle=contact.handle,
                department=contact.department,
                region=contact.region,
                day=rng.randint(30, 70),
                thread_id=task_thread,
                parent_id=acct_records[contact.account.id].id,
                amount=rng.randint(5, 30),
            )
            add_record(
                anchor_peer,
                contact,
                target.id,
                {
                    "is_task_entry": False,
                    "resolvable": True,
                    "regime": "thread_coref_anchor_peer",
                    "alias_mechanism": "exact",
                    "temporal_shifted": False,
                    "shared_channel": False,
                    "sparse_evidence": False,
                },
            )

        amount = rng.randint(40, 400)
        entry, entry_meta, mechanism = _make_task_entry_artifact(
            rng, split, contact, entry_kind, parent.id, amount, regime, task_thread
        )
        add_record(entry, contact, target.id, entry_meta)
        tasks.append(
            TaskV2(
                id=f"{world_id}-task-{index:03d}",
                family=family,
                entry_id=entry.id,
                target_id=target.id,
                amount=amount,
                wrong_id=wrong.id,
                path=tuple(reversed(path)),
                resolvable=entry_meta["resolvable"],
                regime=regime,
                alias_mechanism=mechanism,
            )
        )

    return WorldV2(
        seed=seed,
        world_id=world_id,
        split=split,
        profile=profile,
        records=tuple(records),
        tasks=tuple(tasks),
        truth=truth,
        source_routing=source_routing,
        record_metadata=record_metadata,
    )


def _shuffle_key(record_id: str) -> str:
    return hashlib.blake2b(record_id.encode("utf-8"), digest_size=16, person=b"rb-v2-shuffle").hexdigest()


def project_observable(records: tuple[RecordV2, ...] | list[RecordV2]) -> tuple[ObservableRecord, ...]:
    """Project full records into shuffled, strictly observable inputs for deployable resolvers.

    Strips parent_id, amount, and canary (including body echoes), and shuffles records
    purely by a keyed hash of record.id so creation order and task order cannot leak.
    """
    projected = [
        ObservableRecord(
            id=r.id,
            kind=r.kind,
            tenant=r.tenant,
            account_ref=r.account_ref,
            identity=r.identity,
            email=r.email,
            phone=r.phone,
            handle=r.handle,
            department=r.department,
            region=r.region,
            day=r.day,
            thread_id=r.thread_id,
            body=r.body.replace(r.canary, "[REF]") if r.canary else r.body,
        )
        for r in records
    ]
    projected.sort(key=lambda r: _shuffle_key(r.id))
    return tuple(projected)


_CSV_KINDS = ("account", "crm", "transaction")
_JSONL_KINDS = ("chat", "ticket")
_RECORD_FIELDS_V2 = tuple(f.name for f in fields(RecordV2))
_SAFE_RECORD_KEY = re.compile(r"[A-Za-z0-9_-]+\Z")
_EML_POLICY = policy.SMTP.clone(max_line_length=998)


def _valid_address(value: str) -> bool:
    return re.fullmatch(r"[A-Za-z0-9_.+-]+@[A-Za-z0-9.-]+\.invalid", value) is not None


def export_world_v2(records: tuple[RecordV2, ...], directory: str | Path) -> Path:
    """Export agent-facing V2 enterprise records without any private truth or routing journal."""
    destination = Path(directory)
    keys = {r.id for r in records}
    if len(keys) != len(records) or any(not _SAFE_RECORD_KEY.fullmatch(k) for k in keys):
        raise ValueError("record IDs must be unique, safe row keys")
    if any(r.kind not in (*_CSV_KINDS, *_JSONL_KINDS, "email") for r in records):
        raise ValueError("unsupported artifact kind")
    if any(r.parent_id is not None and r.parent_id not in keys for r in records):
        raise ValueError("artifact parent is missing")
    if destination.is_symlink() or (
        destination.exists() and (not destination.is_dir() or any(destination.iterdir()))
    ):
        raise FileExistsError(f"export destination must be a new or empty directory: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".replicabench-v2-export-", dir=destination.parent) as tmp:
        staging = Path(tmp) / "world"
        staging.mkdir()
        _write_exports_v2(records, staging)
        staging.rename(destination)
    return destination


def _write_exports_v2(records: tuple[RecordV2, ...], destination: Path) -> None:
    for kind in _CSV_KINDS:
        with (destination / f"{kind}.csv").open("x", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=_RECORD_FIELDS_V2, lineterminator="\n")
            writer.writeheader()
            writer.writerows(asdict(r) for r in records if r.kind == kind)

    for kind in _JSONL_KINDS:
        with (destination / f"{kind}.jsonl").open("x", encoding="utf-8") as handle:
            for r in records:
                if r.kind == kind:
                    handle.write(json.dumps(asdict(r), ensure_ascii=False) + "\n")

    emails = destination / "emails"
    emails.mkdir()
    for r in records:
        if r.kind == "email":
            msg = EmailMessage(policy=_EML_POLICY)
            msg["Message-ID"] = f"<{r.id}@message.example.invalid>"
            msg["Subject"] = "Fictional enterprise correspondence"
            msg["From"] = r.email if _valid_address(r.email) else "withheld@example.invalid"
            for name in _RECORD_FIELDS_V2:
                if name != "body":
                    val = getattr(r, name)
                    msg[f"X-ReplicaBench-{name.replace('_', '-')}"] = "" if val is None else str(val)
            msg.set_content(r.body)
            (emails / f"{r.id}.eml").write_bytes(msg.as_bytes())

    conn = sqlite3.connect(destination / "world.sqlite")
    try:
        with conn:
            conn.execute("PRAGMA foreign_keys = ON")
            conn.execute("""
                CREATE TABLE records (
                    id TEXT PRIMARY KEY,
                    kind TEXT NOT NULL,
                    tenant TEXT NOT NULL,
                    account_ref TEXT NOT NULL,
                    identity TEXT NOT NULL,
                    email TEXT NOT NULL,
                    phone TEXT NOT NULL,
                    handle TEXT NOT NULL,
                    department TEXT NOT NULL,
                    region TEXT NOT NULL,
                    day INTEGER NOT NULL,
                    thread_id TEXT NOT NULL,
                    canary TEXT NOT NULL,
                    parent_id TEXT REFERENCES records(id) DEFERRABLE INITIALLY DEFERRED,
                    amount INTEGER NOT NULL,
                    body TEXT NOT NULL
                )
            """)
            placeholders = ", ".join("?" for _ in _RECORD_FIELDS_V2)
            conn.executemany(
                f"INSERT INTO records VALUES ({placeholders})",
                (tuple(getattr(r, f) for f in _RECORD_FIELDS_V2) for r in records),
            )
    finally:
        conn.close()
