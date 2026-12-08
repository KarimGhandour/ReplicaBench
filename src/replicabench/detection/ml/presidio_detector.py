"""D2 baseline: Microsoft/data-privacy-stack Presidio analyzer with pinned spaCy backend."""

from __future__ import annotations

import logging
import sys
from time import perf_counter, process_time

from ..schema import AnnotatedDocument, DetectedSpan, DetectorResult, resolve_overlaps


def _peak_rss_bytes() -> int | None:
    try:
        import resource
    except ImportError:
        return None
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == "darwin" else peak * 1024


class PresidioDetector:
    """D2: Pinned Presidio Analyzer (MIT) + spaCy en_core_web_sm (MIT) + domain recognizers."""

    name = "D2_presidio_spacy"

    def __init__(self, *, spacy_model: str = "en_core_web_sm", min_score: float = 0.05) -> None:
        from presidio_analyzer import AnalyzerEngine, Pattern, PatternRecognizer
        from presidio_analyzer.nlp_engine import NlpEngineProvider

        logging.getLogger("presidio-analyzer").setLevel(logging.ERROR)
        self.spacy_model = spacy_model
        self.min_score = min_score

        provider = NlpEngineProvider(
            nlp_configuration={
                "nlp_engine_name": "spacy",
                "models": [{"lang_code": "en", "model_name": spacy_model}],
            }
        )
        nlp_engine = provider.create_engine()
        self.analyzer = AnalyzerEngine(nlp_engine=nlp_engine, supported_languages=["en"])

        # Add clean pattern recognizers for ReplicaBench canary tokens and @handles
        canary_rec = PatternRecognizer(
            supported_entity="RB_CANARY",
            patterns=[
                Pattern("rb_canary", r"\b(?:rbid-[a-f0-9]{12}|tok-[a-z0-9]{8,16})\b", 0.95)
            ],
        )
        username_rec = PatternRecognizer(
            supported_entity="RB_USERNAME",
            patterns=[
                Pattern("rb_handle", r"(?<![\w.])@[A-Za-z][A-Za-z0-9_.-]{2,28}\b", 0.85)
            ],
        )
        # Also recognize RFC-valid .invalid synthetic emails reliably alongside Presidio EMAIL_ADDRESS
        invalid_email_rec = PatternRecognizer(
            supported_entity="EMAIL_ADDRESS",
            patterns=[
                Pattern("invalid_email", r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.invalid\b", 0.95)
            ],
        )
        self.analyzer.registry.add_recognizer(canary_rec)
        self.analyzer.registry.add_recognizer(username_rec)
        self.analyzer.registry.add_recognizer(invalid_email_rec)

        self._entities = ["PERSON", "EMAIL_ADDRESS", "RB_CANARY", "RB_USERNAME"]
        self._label_map = {
            "PERSON": "PERSON",
            "EMAIL_ADDRESS": "EMAIL",
            "RB_CANARY": "CANARY",
            "RB_USERNAME": "USERNAME",
        }

    def predict_text(self, text: str, *, threshold: float = 0.5) -> tuple[DetectedSpan, ...]:
        eff_thresh = max(self.min_score, threshold)
        results = self.analyzer.analyze(
            text=text,
            language="en",
            entities=self._entities,
            score_threshold=eff_thresh,
        )
        spans: list[DetectedSpan] = []
        for item in results:
            mapped = self._label_map.get(item.entity_type)
            if mapped is None:
                continue
            s, e = int(item.start), int(item.end)
            if s < e:
                spans.append(
                    DetectedSpan(s, e, mapped, float(item.score), text[s:e], self.name)
                )
        return resolve_overlaps(spans)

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
            metadata={"spacy_model": self.spacy_model},
        )
