"""Shared deterministic candidate generation and observable pair-feature extraction.

All blocking keys and all 32 pair features (22 base lexical/attribute/temporal
features + 10 observable relational/graph-context features) are computed strictly
from `ObservableRecord` inputs and are invariant to input record permutation.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from difflib import SequenceMatcher
import math
import re
import unicodedata

from .world import ObservableRecord


BASE_FEATURE_NAMES: tuple[str, ...] = (
    "name_exact",
    "name_ascii_exact",
    "name_seq_sim",
    "name_jaro_winkler",
    "name_token_jaccard",
    "surname_exact",
    "surname_sim",
    "first_name_sim",
    "first_initial_match",
    "name_char_3gram_cosine",
    "email_exact",
    "email_local_sim",
    "email_domain_exact",
    "email_missing",
    "phone_last7_exact",
    "phone_missing",
    "handle_exact",
    "handle_sim",
    "handle_missing",
    "dept_match",
    "region_match",
    "temporal_gap_norm",
)

RELATIONAL_FEATURE_NAMES: tuple[str, ...] = (
    "same_account_ref",
    "account_crm_density",
    "email_crm_uniqueness",
    "email_record_name_entropy",
    "phone_crm_uniqueness",
    "name_crm_uniqueness",
    "thread_peer_count_norm",
    "thread_peer_max_lexical_affinity",
    "thread_peer_anchor_margin",
    "thread_peer_compat_with_record",
)

ALL_FEATURE_NAMES: tuple[str, ...] = BASE_FEATURE_NAMES + RELATIONAL_FEATURE_NAMES

# Common Latin transliteration folds beyond pure NFKD (e.g., Polish ł, Nordic ø/å, German ß).
_EXTRA_TRANSLIT = str.maketrans({
    "ł": "l",
    "ø": "o",
    "đ": "d",
    "ß": "ss",
    "æ": "ae",
    "œ": "oe",
    "þ": "th",
    "ð": "d",
})


def normalize_text(value: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def ascii_fold(value: str) -> str:
    """Fold Unicode diacritics and common special Latin characters to clean ASCII."""
    lowered = unicodedata.normalize("NFKD", value).casefold().translate(_EXTRA_TRANSLIT)
    stripped = "".join(ch for ch in lowered if not unicodedata.combining(ch))
    cleaned = re.sub(r"[^a-z0-9\s'-]+", " ", stripped)
    return " ".join(cleaned.split())


def normalize_email(value: str) -> str:
    cleaned = value.strip().casefold()
    if "@" not in cleaned or any(ch.isspace() for ch in cleaned):
        return ""
    return cleaned


def email_parts(value: str) -> tuple[str, str]:
    em = normalize_email(value)
    if not em:
        return "", ""
    local, _, domain = em.partition("@")
    return local, domain


def phone_last7(value: str) -> str:
    # Strip trailing extension like `x402` or `ext 402` before extracting base digits.
    base = re.split(r"(?:x|ext\.?)\s*\d+", value, maxsplit=1, flags=re.IGNORECASE)[0]
    digits = re.sub(r"\D", "", base)
    return digits[-7:] if len(digits) >= 7 else ""


def normalize_handle(value: str) -> str:
    cleaned = ascii_fold(value.strip().lstrip("@"))
    return re.sub(r"[^a-z0-9_.-]+", "", cleaned)


def parse_name_parts(name: str) -> tuple[str, tuple[str, ...], str, tuple[str, ...]]:
    """Return (folded_full, alpha_tokens, first_token, surname_parts)."""
    raw = name.strip()
    if not raw:
        return "", (), "", ()
    # Handle "Last, First" cleanly by swapping comma-separated parts.
    if "," in raw:
        parts = [p.strip() for p in raw.split(",", 1)]
        if parts[0] and parts[1]:
            raw = f"{parts[1]} {parts[0]}"
    folded = ascii_fold(raw)
    if not folded:
        return "", (), "", ()
    tokens = tuple(tok for tok in re.split(r"[\s]+", folded) if tok)
    if not tokens:
        return "", (), "", ()
    first = tokens[0].replace("-", "")
    if len(tokens) == 1:
        # Single token could be an initial ("m") or standalone name.
        return folded, tokens, first, ()
    # Last token may be hyphenated (e.g. "kovac-stone") or multi-word ("al mansour").
    last_tok = tokens[-1]
    surname_parts = tuple(p for p in last_tok.split("-") if p)
    if len(tokens) >= 3 and tokens[-2] in ("al", "el", "de", "van", "von", "di"):
        surname_parts = (f"{tokens[-2]} {last_tok}", *surname_parts)
    return folded, tokens, first, surname_parts


def jaro_winkler(left: str, right: str) -> float:
    """Pure-Python Jaro-Winkler similarity in [0, 1]."""
    if not left or not right:
        return 0.0
    if left == right:
        return 1.0
    len1, len2 = len(left), len(right)
    match_dist = max(len1, len2) // 2 - 1
    if match_dist < 0:
        match_dist = 0
    s1_matches = [False] * len1
    s2_matches = [False] * len2
    matches = 0
    for i in range(len1):
        start = max(0, i - match_dist)
        end = min(i + match_dist + 1, len2)
        for j in range(start, end):
            if s2_matches[j] or left[i] != right[j]:
                continue
            s1_matches[i] = True
            s2_matches[j] = True
            matches += 1
            break
    if matches == 0:
        return 0.0
    transpositions = 0
    k = 0
    for i in range(len1):
        if not s1_matches[i]:
            continue
        while not s2_matches[k]:
            k += 1
        if left[i] != right[k]:
            transpositions += 1
        k += 1
    jaro = (matches / len1 + matches / len2 + (matches - transpositions / 2.0) / matches) / 3.0
    prefix = 0
    for ch1, ch2 in zip(left[:4], right[:4]):
        if ch1 == ch2:
            prefix += 1
        else:
            break
    return jaro + 0.1 * prefix * (1.0 - jaro)


def char_ngram_cosine(left: str, right: str, n: int = 3) -> float:
    if not left or not right:
        return 0.0
    a = f" {left} "
    b = f" {right} "
    if len(a) < n or len(b) < n:
        return 1.0 if left == right else 0.0
    ca = Counter(a[i : i + n] for i in range(len(a) - n + 1))
    cb = Counter(b[i : i + n] for i in range(len(b) - n + 1))
    dot = sum(ca[g] * cb[g] for g in ca.keys() & cb.keys())
    if dot == 0:
        return 0.0
    na = math.sqrt(sum(v * v for v in ca.values()))
    nb = math.sqrt(sum(v * v for v in cb.values()))
    return dot / (na * nb) if na > 0 and nb > 0 else 0.0


def seq_ratio(left: str, right: str) -> float:
    if not left or not right:
        return 0.0
    if left == right:
        return 1.0
    return SequenceMatcher(None, left, right, autojunk=False).ratio()


@dataclass(frozen=True)
class _ParsedRecord:
    record: ObservableRecord
    name_norm: str
    name_folded: str
    tokens: tuple[str, ...]
    first: str
    surname_parts: tuple[str, ...]
    email_norm: str
    email_local: str
    email_domain: str
    phone7: str
    handle_norm: str
    dept_norm: str
    region_norm: str


def _parse(record: ObservableRecord) -> _ParsedRecord:
    folded, tokens, first, surname_parts = parse_name_parts(record.identity)
    em_norm = normalize_email(record.email)
    em_local, em_domain = email_parts(record.email)
    return _ParsedRecord(
        record=record,
        name_norm=normalize_text(record.identity),
        name_folded=folded,
        tokens=tokens,
        first=first,
        surname_parts=surname_parts,
        email_norm=em_norm,
        email_local=em_local,
        email_domain=em_domain,
        phone7=phone_last7(record.phone),
        handle_norm=normalize_handle(record.handle),
        dept_norm=normalize_text(record.department),
        region_norm=normalize_text(record.region),
    )


def _block_keys(parsed: _ParsedRecord) -> tuple[tuple[str, str], ...]:
    keys: list[tuple[str, str]] = []
    if parsed.email_norm:
        keys.append(("email", parsed.email_norm))
    if len(parsed.email_local) >= 4:
        keys.append(("email_local4", parsed.email_local[:4]))
    if parsed.phone7:
        keys.append(("phone7", parsed.phone7))
    if parsed.handle_norm:
        keys.append(("handle", parsed.handle_norm))
        if len(parsed.handle_norm) >= 4:
            keys.append(("handle4", parsed.handle_norm[:4]))
    for part in parsed.surname_parts:
        keys.append(("surname", part))
        if len(part) >= 3:
            keys.append(("surname3", part[:3]))
    if parsed.record.account_ref:
        keys.append(("account", parsed.record.account_ref))
    if parsed.first and parsed.dept_norm:
        keys.append(("init_dept", f"{parsed.first[0]}|{parsed.dept_norm}"))
    return tuple(dict.fromkeys(keys))


@dataclass(frozen=True)
class CandidatePool:
    """Shared deterministic candidate pool and extracted pair features for one world."""

    pairs: tuple[tuple[str, str], ...]
    features: tuple[tuple[float, ...], ...]
    candidates_by_record: dict[str, tuple[str, ...]]
    non_crm_ids: tuple[str, ...]
    crm_ids: tuple[str, ...]
    total_same_tenant_pairs: int


def _base_features(rec: _ParsedRecord, crm: _ParsedRecord) -> tuple[float, ...]:
    name_exact = 1.0 if (rec.name_norm and rec.name_norm == crm.name_norm) else 0.0
    name_ascii_exact = 1.0 if (rec.name_folded and rec.name_folded == crm.name_folded) else 0.0
    name_s = seq_ratio(rec.name_folded, crm.name_folded)
    name_jw = jaro_winkler(rec.name_folded, crm.name_folded)

    if rec.tokens and crm.tokens:
        set_r, set_c = set(rec.tokens), set(crm.tokens)
        tok_jaccard = len(set_r & set_c) / len(set_r | set_c)
    else:
        tok_jaccard = 0.0

    if rec.surname_parts and crm.surname_parts:
        surname_exact = 1.0 if (set(rec.surname_parts) & set(crm.surname_parts)) else 0.0
        surname_sim = max(
            jaro_winkler(rp, cp) for rp in rec.surname_parts for cp in crm.surname_parts
        )
    else:
        surname_exact = 0.0
        surname_sim = 0.0

    if rec.first and crm.first:
        first_sim = jaro_winkler(rec.first, crm.first)
        first_init = 1.0 if rec.first[0] == crm.first[0] else 0.0
    else:
        first_sim = 0.0
        first_init = 0.0

    trigram_cos = char_ngram_cosine(rec.name_folded, crm.name_folded, n=3)

    email_missing = 1.0 if (not rec.email_norm or not crm.email_norm) else 0.0
    email_exact = 1.0 if (not email_missing and rec.email_norm == crm.email_norm) else 0.0
    email_local_sim = (
        jaro_winkler(rec.email_local, crm.email_local) if (rec.email_local and crm.email_local) else 0.0
    )
    email_domain_exact = (
        1.0 if (rec.email_domain and crm.email_domain and rec.email_domain == crm.email_domain) else 0.0
    )

    phone_missing = 1.0 if (not rec.phone7 or not crm.phone7) else 0.0
    phone_last7_exact = 1.0 if (not phone_missing and rec.phone7 == crm.phone7) else 0.0

    handle_missing = 1.0 if (not rec.handle_norm or not crm.handle_norm) else 0.0
    handle_exact = 1.0 if (not handle_missing and rec.handle_norm == crm.handle_norm) else 0.0
    handle_sim = (
        jaro_winkler(rec.handle_norm, crm.handle_norm) if not handle_missing else 0.0
    )

    if rec.dept_norm and crm.dept_norm:
        dept_match = 1.0 if rec.dept_norm == crm.dept_norm else -1.0
    else:
        dept_match = 0.0

    if rec.region_norm and crm.region_norm:
        region_match = 1.0 if rec.region_norm == crm.region_norm else -1.0
    else:
        region_match = 0.0

    temporal_gap_norm = min(abs(rec.record.day - crm.record.day), 180) / 180.0

    return (
        name_exact,
        name_ascii_exact,
        name_s,
        name_jw,
        tok_jaccard,
        surname_exact,
        surname_sim,
        first_sim,
        first_init,
        trigram_cos,
        email_exact,
        email_local_sim,
        email_domain_exact,
        email_missing,
        phone_last7_exact,
        phone_missing,
        handle_exact,
        handle_sim,
        handle_missing,
        dept_match,
        region_match,
        temporal_gap_norm,
    )


def _peer_lexical_affinity(
    peer: _ParsedRecord,
    crm: _ParsedRecord,
    email_entropy_map: dict[tuple[str, str], float],
    phone_crm_freq: dict[tuple[str, str], int],
    name_crm_freq: dict[tuple[str, str], int],
) -> float:
    """Observable lexical affinity between a thread peer record and a candidate CRM anchor."""
    score = 0.0
    t = peer.record.tenant
    if peer.email_norm and peer.email_norm == crm.email_norm:
        # Discount shared mailboxes automatically using observable surname spread!
        entropy = email_entropy_map.get((t, peer.email_norm), 0.0)
        score += 0.90 * (1.0 - 0.85 * entropy)
    if peer.handle_norm and peer.handle_norm == crm.handle_norm:
        score += 0.85
    if peer.phone7 and peer.phone7 == crm.phone7:
        freq = phone_crm_freq.get((t, peer.phone7), 1)
        score += 0.65 / freq
    if peer.name_folded and crm.name_folded:
        if peer.name_folded == crm.name_folded:
            freq = name_crm_freq.get((t, peer.name_folded), 1)
            score += 0.55 / freq
        else:
            sim = jaro_winkler(peer.name_folded, crm.name_folded)
            if sim >= 0.82:
                score += 0.35 * sim
    if peer.dept_norm and crm.dept_norm and peer.dept_norm == crm.dept_norm:
        score += 0.12
    return min(score, 1.5) / 1.5


def build_candidate_pool(observable: tuple[ObservableRecord, ...]) -> CandidatePool:
    """Generate blocked candidate pairs and extract all 32 observable features deterministically."""
    # Sort canonically by record.id internally so output is 100% invariant to input shuffling!
    parsed_all = {r.id: _parse(r) for r in observable}
    crm_ids = tuple(sorted(r.id for r in observable if r.kind == "crm"))
    non_crm_ids = tuple(sorted(r.id for r in observable if r.kind != "crm"))

    # Build observable tenant-level graph indices.
    crm_index: dict[tuple[str, tuple[str, str]], set[str]] = defaultdict(set)
    crms_by_tenant: dict[str, list[str]] = defaultdict(list)
    account_crm_count: Counter[tuple[str, str]] = Counter()
    email_crm_count: Counter[tuple[str, str]] = Counter()
    phone_crm_count: Counter[tuple[str, str]] = Counter()
    name_crm_count: Counter[tuple[str, str]] = Counter()
    init_surname_crm_count: Counter[tuple[str, str]] = Counter()

    for cid in crm_ids:
        p = parsed_all[cid]
        t = p.record.tenant
        crms_by_tenant[t].append(cid)
        for key in _block_keys(p):
            crm_index[t, key].add(cid)
        if p.record.account_ref:
            account_crm_count[t, p.record.account_ref] += 1
        if p.email_norm:
            email_crm_count[t, p.email_norm] += 1
        if p.phone7:
            phone_crm_count[t, p.phone7] += 1
        if p.name_folded:
            name_crm_count[t, p.name_folded] += 1
        if p.first and p.surname_parts:
            for sp in p.surname_parts:
                init_surname_crm_count[t, f"{p.first[0]}|{sp}"] += 1

    # Observable shared-channel surname spread across ALL observable records in each tenant.
    email_surnames: dict[tuple[str, str], set[str]] = defaultdict(set)
    thread_members: dict[tuple[str, str], list[str]] = defaultdict(list)
    for rid in sorted(parsed_all):
        p = parsed_all[rid]
        t = p.record.tenant
        if p.email_norm and p.surname_parts:
            email_surnames[t, p.email_norm].add(p.surname_parts[-1])
        if p.record.thread_id:
            thread_members[t, p.record.thread_id].append(rid)

    email_entropy_map: dict[tuple[str, str], float] = {
        key: min(max(len(surnames) - 1, 0), 5) / 5.0
        for key, surnames in email_surnames.items()
    }

    # Candidate generation per non-CRM record.
    candidates_by_record: dict[str, tuple[str, ...]] = {}
    pairs: list[tuple[str, str]] = []
    features: list[tuple[float, ...]] = []
    total_same_tenant_pairs = 0

    for rid in non_crm_ids:
        p = parsed_all[rid]
        t = p.record.tenant
        tenant_crms = crms_by_tenant.get(t, [])
        total_same_tenant_pairs += len(tenant_crms)

        cand_set: set[str] = set()
        for key in _block_keys(p):
            cand_set.update(crm_index.get((t, key), ()))

        # Cross-document thread blocking: include candidate CRM anchors blocked by observable thread peers.
        peers = [
            parsed_all[pid]
            for pid in thread_members.get((t, p.record.thread_id), ())
            if pid != rid
        ] if p.record.thread_id else []
        for peer in peers:
            for key in _block_keys(peer):
                cand_set.update(crm_index.get((t, key), ()))

        # Fallback if still empty: match on same-tenant department + region (observable attributes only).
        if not cand_set and (p.dept_norm or p.region_norm):
            for cid in tenant_crms:
                cp = parsed_all[cid]
                if (p.dept_norm and p.dept_norm == cp.dept_norm) or (
                    p.region_norm and p.region_norm == cp.region_norm
                ):
                    cand_set.add(cid)

        sorted_cands = tuple(sorted(cand_set))
        candidates_by_record[rid] = sorted_cands
        if not sorted_cands:
            continue

        # Precompute observable 2-hop thread-peer affinities across all candidates for margin calculation.
        peer_affinities: dict[str, tuple[float, _ParsedRecord | None]] = {}
        if peers:
            for cid in sorted_cands:
                cp = parsed_all[cid]
                best_aff = 0.0
                best_peer: _ParsedRecord | None = None
                for peer in peers:
                    aff = _peer_lexical_affinity(
                        peer, cp, email_entropy_map, phone_crm_count, name_crm_count
                    )
                    if aff > best_aff:
                        best_aff = aff
                        best_peer = peer
                peer_affinities[cid] = (best_aff, best_peer)
        else:
            for cid in sorted_cands:
                peer_affinities[cid] = (0.0, None)

        aff_values = sorted((v[0] for v in peer_affinities.values()), reverse=True)
        top1_aff = aff_values[0] if aff_values else 0.0
        top2_aff = aff_values[1] if len(aff_values) >= 2 else 0.0

        for cid in sorted_cands:
            cp = parsed_all[cid]
            base = _base_features(p, cp)

            # Relational / graph-context features (10 features).
            if p.record.account_ref and cp.record.account_ref:
                same_acct = 1.0 if p.record.account_ref == cp.record.account_ref else -1.0
            else:
                same_acct = 0.0
            acct_density = (
                1.0 / max(1, account_crm_count[t, p.record.account_ref])
                if same_acct == 1.0
                else 0.0
            )
            email_crm_uniq = (
                1.0 / max(1, email_crm_count[t, p.email_norm])
                if (p.email_norm and p.email_norm == cp.email_norm)
                else 0.0
            )
            email_entropy = email_entropy_map.get((t, p.email_norm), 0.0) if p.email_norm else 0.0
            phone_crm_uniq = (
                1.0 / max(1, phone_crm_count[t, p.phone7])
                if (p.phone7 and p.phone7 == cp.phone7)
                else 0.0
            )
            if p.name_folded and p.name_folded == cp.name_folded:
                name_crm_uniq = 1.0 / max(1, name_crm_count[t, p.name_folded])
            elif p.first and p.surname_parts and cp.first and (set(p.surname_parts) & set(cp.surname_parts)):
                shared_sp = next(iter(set(p.surname_parts) & set(cp.surname_parts)))
                name_crm_uniq = (
                    1.0 / max(1, init_surname_crm_count[t, f"{p.first[0]}|{shared_sp}"])
                    if p.first[0] == cp.first[0]
                    else 0.0
                )
            else:
                name_crm_uniq = 0.0

            peer_cnt_norm = min(len(peers), 4) / 4.0
            peer_aff, best_peer = peer_affinities[cid]
            if peer_aff > 0.0:
                second_other = top2_aff if abs(peer_aff - top1_aff) < 1e-12 else top1_aff
                peer_margin = max(-1.0, min(1.0, peer_aff - second_other))
            else:
                peer_margin = 0.0

            # Compatibility between current record and the peer/anchor in the thread
            # (prevents false merges on colleague handoff threads!).
            if best_peer is not None and peer_aff > 0.15:
                compat = 0.0
                if p.surname_parts and cp.surname_parts:
                    if set(p.surname_parts) & set(cp.surname_parts):
                        compat += 0.6
                    elif max(jaro_winkler(rp, csp) for rp in p.surname_parts for csp in cp.surname_parts) < 0.65:
                        compat -= 0.8
                if p.first and cp.first:
                    if p.first[0] == cp.first[0]:
                        compat += 0.4
                    elif len(p.first) >= 2 and jaro_winkler(p.first, cp.first) < 0.60:
                        compat -= 0.5
                if p.handle_norm and cp.handle_norm:
                    if p.handle_norm == cp.handle_norm:
                        compat += 0.5
                    elif jaro_winkler(p.handle_norm, cp.handle_norm) < 0.60:
                        compat -= 0.5
                peer_compat = max(-1.0, min(1.0, compat))
            else:
                peer_compat = 0.0

            rel = (
                same_acct,
                acct_density,
                email_crm_uniq,
                email_entropy,
                phone_crm_uniq,
                name_crm_uniq,
                peer_cnt_norm,
                peer_aff,
                peer_margin,
                peer_compat,
            )
            pairs.append((rid, cid))
            features.append(base + rel)

    return CandidatePool(
        pairs=tuple(pairs),
        features=tuple(features),
        candidates_by_record=candidates_by_record,
        non_crm_ids=non_crm_ids,
        crm_ids=crm_ids,
        total_same_tenant_pairs=total_same_tenant_pairs,
    )


def measure_candidate_recall(
    pool: CandidatePool,
    truth: dict[str, str],
    record_metadata: dict[str, dict] | None = None,
) -> dict[str, dict[str, int | float | None]]:
    """Measure candidate-generation recall separately from pair-scoring performance."""
    crm_by_gold: dict[str, str] = {truth[cid]: cid for cid in pool.crm_ids}

    def calc(rids: list[str]) -> dict[str, int | float | None]:
        eligible = 0
        covered = 0
        for rid in rids:
            true_crm = crm_by_gold.get(truth[rid])
            if true_crm is None:
                continue
            eligible += 1
            if true_crm in pool.candidates_by_record.get(rid, ()):
                covered += 1
        return {
            "covered": covered,
            "total": eligible,
            "recall": covered / eligible if eligible else None,
        }

    all_non_crm = list(pool.non_crm_ids)
    out: dict[str, dict[str, int | float | None]] = {"all_non_crm": calc(all_non_crm)}
    if record_metadata is not None:
        task_all = [rid for rid in all_non_crm if record_metadata.get(rid, {}).get("is_task_entry")]
        task_res = [rid for rid in task_all if record_metadata.get(rid, {}).get("resolvable", True)]
        task_unres = [rid for rid in task_all if not record_metadata.get(rid, {}).get("resolvable", True)]
        out["task_entries_all"] = calc(task_all)
        out["task_entries_resolvable"] = calc(task_res)
        out["task_entries_unresolvable"] = calc(task_unres)
    out["blocking_efficiency"] = {
        "blocked_pairs": len(pool.pairs),
        "same_tenant_pairs": pool.total_same_tenant_pairs,
        "pair_reduction": (
            1.0 - len(pool.pairs) / pool.total_same_tenant_pairs
            if pool.total_same_tenant_pairs
            else 0.0
        ),
    }
    return out
