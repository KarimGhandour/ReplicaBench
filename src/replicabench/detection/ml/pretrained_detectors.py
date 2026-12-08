"""D3 pretrained neural PII/NER detectors (GLiNER Apache-2.0 and BERT-NER MIT)."""

from __future__ import annotations

import re
import sys
from time import perf_counter, process_time

from ..schema import AnnotatedDocument, DetectedSpan, DetectorResult, resolve_overlaps

_CANARY_RE = re.compile(r"\b(?:rbid-[a-f0-9]{12}|tok-[a-z0-9]{8,16})\b", re.IGNORECASE)
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_HANDLE_RE = re.compile(r"(?<![\w.])@[A-Za-z][A-Za-z0-9_.-]{2,28}\b")


def _peak_rss_bytes() -> int | None:
    try:
        import resource
    except ImportError:
        return None
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == "darwin" else peak * 1024


def _supplemental_structured_spans(text: str, source: str, *, include_email_handle: bool = True) -> list[DetectedSpan]:
    out: list[DetectedSpan] = []
    for match in _CANARY_RE.finditer(text):
        out.append(DetectedSpan(match.start(), match.end(), "CANARY", 0.99, match.group(0), source))
    if include_email_handle:
        for match in _EMAIL_RE.finditer(text):
            out.append(DetectedSpan(match.start(), match.end(), "EMAIL", 0.98, match.group(0), source))
        for match in _HANDLE_RE.finditer(text):
            out.append(DetectedSpan(match.start(), match.end(), "USERNAME", 0.90, match.group(0), source))
    return out


class GlinerPIIDetector:
    """D3 candidate: Zero-shot / PII-specialized GLiNER detector (Apache-2.0)."""

    def __init__(
        self,
        model_id: str = "urchade/gliner_multi_pii-v1",
        *,
        name: str | None = None,
        device: str = "cpu",
        chunk_chars: int = 1100,
        stride_chars: int = 900,
        supplement_canary: bool = True,
    ) -> None:
        from gliner import GLiNER

        self.model_id = model_id
        self.name = name or f"D3_gliner_{model_id.split('/')[-1]}"
        self.device = device
        self.chunk_chars = chunk_chars
        self.stride_chars = stride_chars
        self.supplement_canary = supplement_canary
        self.model = GLiNER.from_pretrained(model_id)
        self.model.to(device)
        self.model.eval()
        self._labels = ["person", "email", "username"]
        self._label_map = {
            "person": "PERSON",
            "email": "EMAIL",
            "username": "USERNAME",
        }

    def _chunks(self, text: str) -> list[tuple[int, str]]:
        if len(text) <= self.chunk_chars:
            return [(0, text)]
        chunks: list[tuple[int, str]] = []
        pos = 0
        while pos < len(text):
            end = min(len(text), pos + self.chunk_chars)
            chunks.append((pos, text[pos:end]))
            if end >= len(text):
                break
            pos += self.stride_chars
        return chunks

    def predict_text(self, text: str, *, threshold: float = 0.5) -> tuple[DetectedSpan, ...]:
        eff_thresh = max(0.05, threshold)
        candidates: list[DetectedSpan] = []
        for offset, piece in self._chunks(text):
            entities = self.model.predict_entities(piece, self._labels, threshold=eff_thresh)
            for ent in entities:
                mapped = self._label_map.get(str(ent["label"]).lower())
                if mapped is None:
                    continue
                s = offset + int(ent["start"])
                e = offset + int(ent["end"])
                if s < e:
                    candidates.append(
                        DetectedSpan(s, e, mapped, float(ent["score"]), text[s:e], self.name)
                    )
        if self.supplement_canary:
            candidates.extend(_supplemental_structured_spans(text, self.name, include_email_handle=False))
        return resolve_overlaps(candidates)

    def predict_documents(
        self,
        documents: tuple[AnnotatedDocument, ...] | list[AnnotatedDocument],
        *,
        threshold: float = 0.5,
        batch_size: int = 8,
    ) -> DetectorResult:
        t0 = perf_counter()
        c0 = process_time()
        eff_thresh = max(0.05, threshold)
        preds: dict[str, tuple[DetectedSpan, ...]] = {}

        # Batch short documents for faster CPU throughput
        flat_items: list[tuple[str, int, str]] = []
        for doc in documents:
            for offset, piece in self._chunks(doc.text):
                flat_items.append((doc.doc_id, offset, piece))

        doc_text_map = {doc.doc_id: doc.text for doc in documents}
        per_doc: dict[str, list[DetectedSpan]] = {doc.doc_id: [] for doc in documents}

        for start_idx in range(0, len(flat_items), batch_size):
            batch = flat_items[start_idx : start_idx + batch_size]
            texts = [item[2] for item in batch]
            if hasattr(self.model, "inference"):
                batch_out = self.model.inference(texts, self._labels, threshold=eff_thresh)
            elif hasattr(self.model, "batch_predict_entities"):
                batch_out = self.model.batch_predict_entities(texts, self._labels, threshold=eff_thresh)
            else:
                batch_out = [
                    self.model.predict_entities(t, self._labels, threshold=eff_thresh)
                    for t in texts
                ]
            for (doc_id, offset, _), ents in zip(batch, batch_out):
                full_text = doc_text_map[doc_id]
                for ent in ents:
                    mapped = self._label_map.get(str(ent["label"]).lower())
                    if mapped is None:
                        continue
                    s = offset + int(ent["start"])
                    e = offset + int(ent["end"])
                    if s < e:
                        per_doc[doc_id].append(
                            DetectedSpan(s, e, mapped, float(ent["score"]), full_text[s:e], self.name)
                        )

        for doc in documents:
            cands = per_doc[doc.doc_id]
            if self.supplement_canary:
                cands.extend(
                    _supplemental_structured_spans(doc.text, self.name, include_email_handle=False)
                )
            preds[doc.doc_id] = resolve_overlaps(cands)

        return DetectorResult(
            detector_name=self.name,
            predictions=preds,
            wall_seconds=perf_counter() - t0,
            cpu_seconds=process_time() - c0,
            peak_rss_bytes=_peak_rss_bytes(),
            metadata={"model_id": self.model_id, "device": self.device},
        )


class HFTokenNERDetector:
    """D3 comparator: Pretrained Hugging Face token-classification NER (e.g., dslim/bert-base-NER, MIT)."""

    def __init__(
        self,
        model_id: str = "dslim/bert-base-NER",
        *,
        name: str | None = None,
        device: str = "cpu",
        max_length: int = 256,
        stride: int = 64,
    ) -> None:
        import torch
        from transformers import AutoModelForTokenClassification, AutoTokenizer

        self.model_id = model_id
        self.name = name or f"D3_hf_{model_id.split('/')[-1]}"
        self.device = device
        self.max_length = max_length
        self.stride = stride
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True)
        self.model = AutoModelForTokenClassification.from_pretrained(model_id)
        self.model.to(device)
        self.model.eval()
        self._torch = torch
        self._id2label = {int(k): str(v) for k, v in self.model.config.id2label.items()}
        self._per_b_ids = [idx for idx, lab in self._id2label.items() if lab.upper() == "B-PER"]
        self._per_i_ids = [idx for idx, lab in self._id2label.items() if lab.upper() == "I-PER"]
        self._per_ids = set(self._per_b_ids + self._per_i_ids)

    def _decode_person_spans(
        self,
        text: str,
        offsets: list[tuple[int, int]],
        probs: list[list[float]],
        min_score: float,
    ) -> list[DetectedSpan]:
        spans: list[DetectedSpan] = []
        cur_start = -1
        cur_end = -1
        cur_scores: list[float] = []

        def flush() -> None:
            nonlocal cur_start, cur_end, cur_scores
            if cur_start < cur_end and cur_scores:
                score = sum(cur_scores) / len(cur_scores)
                if score >= min_score:
                    s, e = cur_start, cur_end
                    while s < e and text[s].isspace():
                        s += 1
                    while e > s and text[e - 1].isspace():
                        e -= 1
                    if s < e:
                        spans.append(DetectedSpan(s, e, "PERSON", round(score, 6), text[s:e], self.name))
            cur_start = -1
            cur_end = -1
            cur_scores = []

        for (ts, te), pvec in zip(offsets, probs):
            if ts == 0 and te == 0:
                flush()
                continue
            per_mass = sum(pvec[i] for i in self._per_ids)
            if per_mass < min_score:
                flush()
                continue
            p_b = sum(pvec[i] for i in self._per_b_ids)
            p_i = sum(pvec[i] for i in self._per_i_ids)
            if cur_start >= 0 and (p_i >= p_b or ts <= cur_end) and ts - cur_end <= 2:
                cur_end = max(cur_end, te)
                cur_scores.append(per_mass)
            else:
                flush()
                cur_start = ts
                cur_end = te
                cur_scores = [per_mass]
        flush()
        return spans

    def predict_documents(
        self,
        documents: tuple[AnnotatedDocument, ...] | list[AnnotatedDocument],
        *,
        threshold: float = 0.5,
        batch_size: int = 16,
    ) -> DetectorResult:
        torch = self._torch
        t0 = perf_counter()
        c0 = process_time()
        eff_thresh = max(0.05, threshold)

        # Build sliding windows across all documents
        windows: list[tuple[str, list[int], list[int], list[tuple[int, int]]]] = []
        doc_text_map = {doc.doc_id: doc.text for doc in documents}
        for doc in documents:
            enc = self.tokenizer(
                doc.text,
                truncation=True,
                max_length=self.max_length,
                stride=self.stride,
                return_overflowing_tokens=True,
                return_offsets_mapping=True,
                padding=False,
            )
            for ids, mask, offs in zip(enc["input_ids"], enc["attention_mask"], enc["offset_mapping"]):
                windows.append((doc.doc_id, ids, mask, [(int(a), int(b)) for a, b in offs]))

        per_doc: dict[str, list[DetectedSpan]] = {doc.doc_id: [] for doc in documents}
        pad_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 0

        with torch.no_grad():
            for i in range(0, len(windows), batch_size):
                chunk = windows[i : i + batch_size]
                max_len = max(len(w[1]) for w in chunk)
                input_ids = torch.full((len(chunk), max_len), pad_id, dtype=torch.long)
                attn = torch.zeros((len(chunk), max_len), dtype=torch.long)
                for row_idx, (_, ids, mask, _) in enumerate(chunk):
                    input_ids[row_idx, : len(ids)] = torch.tensor(ids, dtype=torch.long)
                    attn[row_idx, : len(mask)] = torch.tensor(mask, dtype=torch.long)
                logits = self.model(input_ids=input_ids.to(self.device), attention_mask=attn.to(self.device)).logits
                probs = torch.softmax(logits, dim=-1).cpu().tolist()
                for (doc_id, ids, _, offs), prob_seq in zip(chunk, probs):
                    spans = self._decode_person_spans(
                        doc_text_map[doc_id], offs, prob_seq[: len(ids)], eff_thresh
                    )
                    per_doc[doc_id].extend(spans)

        preds: dict[str, tuple[DetectedSpan, ...]] = {}
        for doc in documents:
            cands = per_doc[doc.doc_id]
            cands.extend(_supplemental_structured_spans(doc.text, self.name, include_email_handle=True))
            preds[doc.doc_id] = resolve_overlaps(cands)

        return DetectorResult(
            detector_name=self.name,
            predictions=preds,
            wall_seconds=perf_counter() - t0,
            cpu_seconds=process_time() - c0,
            peak_rss_bytes=_peak_rss_bytes(),
            metadata={"model_id": self.model_id, "device": self.device},
        )

    def predict_text(self, text: str, *, threshold: float = 0.5) -> tuple[DetectedSpan, ...]:
        doc = AnnotatedDocument("single", text, (), "eval", "single", "single")
        return self.predict_documents([doc], threshold=threshold).predictions["single"]
