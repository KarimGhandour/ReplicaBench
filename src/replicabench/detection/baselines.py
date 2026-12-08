"""Pure-stdlib rule-based detector baselines: D0 (legacy) and D1 (improved schema/regex)."""

from __future__ import annotations

import re
import sys
from time import perf_counter, process_time

from ..transform import CANARY_PATTERN, EMAIL_PATTERN, NAME_PATTERN
from .schema import AnnotatedDocument, DetectedSpan, DetectorResult, resolve_overlaps


def _peak_rss_bytes() -> int | None:
    try:
        import resource
    except ImportError:
        return None
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == "darwin" else peak * 1024


class LegacyReplicaBenchDetector:
    """D0: Exact ReplicaBench RB-WORLD-001 body regex detector (Contact:, .invalid email, rbid canary)."""

    name = "D0_legacy_regex"

    def predict_text(self, text: str, *, threshold: float = 0.5) -> tuple[DetectedSpan, ...]:
        if threshold > 1.0:
            return ()
        candidates: list[DetectedSpan] = []
        for label, pattern, group, score in (
            ("PERSON", NAME_PATTERN, 1, 0.90),
            ("EMAIL", EMAIL_PATTERN, 0, 0.99),
            ("CANARY", CANARY_PATTERN, 0, 0.99),
        ):
            if score < threshold:
                continue
            for match in pattern.finditer(text):
                start, end = match.span(group)
                trimmed = text[start:end].rstrip()
                end = start + len(trimmed)
                if start < end:
                    candidates.append(
                        DetectedSpan(start, end, label, score, text[start:end], self.name)
                    )
        return resolve_overlaps(candidates)

    def predict_documents(
        self,
        documents: tuple[AnnotatedDocument, ...] | list[AnnotatedDocument],
        *,
        threshold: float = 0.5,
    ) -> DetectorResult:
        t0 = perf_counter()
        c0 = process_time()
        preds = {doc.doc_id: self.predict_text(doc.text, threshold=threshold) for doc in documents}
        return DetectorResult(
            detector_name=self.name,
            predictions=preds,
            wall_seconds=perf_counter() - t0,
            cpu_seconds=process_time() - c0,
            peak_rss_bytes=_peak_rss_bytes(),
        )


# ---------------------------------------------------------------------------
# D1: Improved schema-aware and contextual-cue rule baseline
# ---------------------------------------------------------------------------

_RFC_EMAIL_RE = re.compile(
    r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
)
_HANDLE_RE = re.compile(
    r"(?<![\w.])@[A-Za-z][A-Za-z0-9_.-]{2,28}\b"
)
_D1_CANARY_RE = re.compile(
    r"\b(?:rbid-[a-f0-9]{12}|tok-[a-z0-9]{8,16})\b", re.IGNORECASE
)

# Capitalized Unicode name token (supports diacritics, apostrophes, hyphens)
_CAP_TOK = r"[A-ZÀ-ÖØ-ÞĀ-Ž][a-zà-öø-ÿā-ž']+(?:-[A-ZÀ-ÖØ-ÞĀ-Ž][a-zà-öø-ÿā-ž']+)*"
_INIT_TOK = r"[A-ZÀ-ÖØ-ÞĀ-Ž]\."
_NAME_CORE = rf"(?:{_INIT_TOK}\s+{_CAP_TOK}|{_CAP_TOK},\s+{_CAP_TOK}|{_CAP_TOK}\s+{_CAP_TOK})"
_HONORIFIC_RE = re.compile(
    rf"\b(?:Dr|Mr|Ms|Mrs|Prof)\.\s+(?:{_NAME_CORE}|{_CAP_TOK})\b"
)
_LABELED_NAME_RE = re.compile(
    rf"(?i:\b(?:Contact|Memo from|From|To|Reporter|Ticket owner|Account liaison|Attendees|Counsel|Customer|Primary stakeholder|Submitted by)\s*:?\s*)({_NAME_CORE})"
)
_WROTE_RE = re.compile(
    rf"\b({_NAME_CORE})(?=\s+(?:wrote to|flagged|confirmed|requested|approved|signed|opened|verified|reviewed|escalated|handed off|copied))"
)
_GREETING_RE = re.compile(
    rf"\b(?:Hi|Hello|Hey|Dear|Thanks|Good morning|Good afternoon)\s+({_CAP_TOK})(?=[,\s!—-])"
)
_SIGNATURE_RE = re.compile(
    rf"(?i:(?:Best regards|Regards|Sincerely|Cheers|Best),?\s*\n\s*)({_NAME_CORE}|{_CAP_TOK})"
)
_INVERTED_RE = re.compile(
    rf"\b({_CAP_TOK},\s+{_CAP_TOK})\b"
)
_INITIAL_NAME_RE = re.compile(
    rf"\b({_INIT_TOK}(?:\s*{_INIT_TOK})?\s+{_CAP_TOK})\b"
)

_ORG_AND_NON_PERSON_STOP = {
    "finance operations", "revenue desk", "people operations", "legal operations",
    "treasury controls", "procurement advisory", "trust & safety", "core operations",
    "desk west", "desk north", "desk east", "queue indigo", "queue moss", "queue rust",
    "chase bank", "morgan stanley", "morgan advisory", "sterling capital",
    "taylor logistics", "mercer analytics", "cooper industrial", "foster capital",
    "mason supply", "baker & reed", "bellwether cloud", "park avenue", "marsh road",
    "brook street", "lincoln financial", "northstar compliance", "parkview systems",
    "crossroads health", "board minutes", "confidential review", "audit note",
    "directory entry", "regional update", "ticket owner", "shift handoff",
    "good morning", "best regards", "forwarded message", "incident brief",
    "renewal review", "account liaison", "contact", "team", "all", "everyone",
    "january", "february", "march", "april", "may", "june", "july", "august",
    "september", "october", "november", "december", "monday", "tuesday",
    "wednesday", "thursday", "friday", "saturday", "sunday",
}
_ORG_SUFFIX_WORDS = {
    "operations", "bank", "capital", "logistics", "analytics", "advisory",
    "industrial", "group", "inc", "llc", "llp", "corp", "company", "co",
    "systems", "cloud", "street", "avenue", "road", "desk", "queue",
    "controls", "partners", "health", "compliance", "supply", "foods",
    "lilly", "stanley", "financial", "caterpillar", "chipotle",
}


def _is_blocked_non_person(surface: str) -> bool:
    norm = " ".join(surface.strip().casefold().split())
    if not norm or norm in _ORG_AND_NON_PERSON_STOP:
        return True
    words = [w.strip(".,;:") for w in norm.split()]
    if any(w in _ORG_SUFFIX_WORDS for w in words):
        return True
    return False


class ImprovedRuleDetector:
    """D1: Schema-aware and contextual-cue regex baseline with negative-org denylist."""

    name = "D1_improved_rules"

    def predict_text(self, text: str, *, threshold: float = 0.5) -> tuple[DetectedSpan, ...]:
        candidates: list[DetectedSpan] = []

        for label, pattern, score in (
            ("EMAIL", _RFC_EMAIL_RE, 0.98),
            ("CANARY", _D1_CANARY_RE, 0.99),
            ("USERNAME", _HANDLE_RE, 0.92),
        ):
            if score < threshold:
                continue
            for match in pattern.finditer(text):
                s, e = match.span(0)
                candidates.append(DetectedSpan(s, e, label, score, text[s:e], self.name))

        person_rules = (
            (_HONORIFIC_RE, 0, 0.92),
            (_LABELED_NAME_RE, 1, 0.88),
            (_SIGNATURE_RE, 1, 0.84),
            (_WROTE_RE, 1, 0.82),
            (_INITIAL_NAME_RE, 1, 0.78),
            (_INVERTED_RE, 1, 0.76),
            (_GREETING_RE, 1, 0.72),
        )
        for pattern, group, score in person_rules:
            if score < threshold:
                continue
            for match in pattern.finditer(text):
                s, e = match.span(group)
                surf = text[s:e].strip()
                if not surf or _is_blocked_non_person(surf):
                    continue
                # Adjust offsets if stripped
                lead = len(text[s:e]) - len(text[s:e].lstrip())
                s += lead
                e = s + len(surf)
                candidates.append(DetectedSpan(s, e, "PERSON", score, surf, self.name))

        return resolve_overlaps(candidates)

    def predict_documents(
        self,
        documents: tuple[AnnotatedDocument, ...] | list[AnnotatedDocument],
        *,
        threshold: float = 0.5,
    ) -> DetectorResult:
        t0 = perf_counter()
        c0 = process_time()
        preds = {doc.doc_id: self.predict_text(doc.text, threshold=threshold) for doc in documents}
        return DetectorResult(
            detector_name=self.name,
            predictions=preds,
            wall_seconds=perf_counter() - t0,
            cpu_seconds=process_time() - c0,
            peak_rss_bytes=_peak_rss_bytes(),
        )
