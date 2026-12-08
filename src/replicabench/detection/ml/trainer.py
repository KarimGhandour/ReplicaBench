"""Custom readable PyTorch training loop and inference engine for D4 and D5."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import random
import sys
from time import perf_counter, process_time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForTokenClassification, AutoTokenizer

from ..metrics import evaluate_predictions
from ..schema import (
    AnnotatedDocument,
    BIO_LABELS,
    DetectedSpan,
    DetectorResult,
    ID_TO_BIO,
    LABEL_TO_BIO_ID,
)
from .alignment import (
    AlignedWindow,
    IGNORE_INDEX,
    align_document_to_windows,
    decode_window_spans,
    merge_window_predictions,
)


def _peak_rss_bytes() -> int | None:
    try:
        import resource
    except ImportError:
        return None
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == "darwin" else peak * 1024


def set_deterministic_seed(seed: int) -> None:
    """Fix Python, NumPy, and PyTorch RNG states for deterministic training."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class TrainingConfig:
    """Explicit training hyperparameters and resource controls for D4 / D5."""

    model_id: str = "distilbert/distilbert-base-cased"
    seed: int = 42
    max_length: int = 160
    doc_stride: int = 40
    batch_size: int = 8
    eval_batch_size: int = 32
    learning_rate: float = 8e-5
    head_lr_multiplier: float = 5.0
    weight_decay: float = 0.01
    max_steps: int = 240
    eval_every_steps: int = 60
    warmup_ratio: float = 0.10
    max_grad_norm: float = 1.0
    max_class_weight: float = 2.5
    focal_gamma: float = 0.5
    freeze_embeddings: bool = True
    early_stopping_patience: int = 4
    use_amp_if_cuda: bool = True
    device: str = "auto"


class TokenWindowDataset(Dataset):
    """Dataset of aligned sliding-window token sequences."""

    def __init__(self, windows: list[AlignedWindow]) -> None:
        self.windows = windows

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, idx: int) -> AlignedWindow:
        return self.windows[idx]


def make_collate_fn(pad_token_id: int):
    """Dynamic batch padding with explicit attention masks and IGNORE_INDEX labels."""

    def collate(batch: list[AlignedWindow]) -> dict[str, Any]:
        max_len = max(len(item.input_ids) for item in batch)
        bsz = len(batch)
        input_ids = torch.full((bsz, max_len), pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)
        labels = torch.full((bsz, max_len), IGNORE_INDEX, dtype=torch.long)
        sample_weights = torch.ones((bsz,), dtype=torch.float32)

        for row, item in enumerate(batch):
            seq_len = len(item.input_ids)
            input_ids[row, :seq_len] = torch.tensor(item.input_ids, dtype=torch.long)
            attention_mask[row, :seq_len] = torch.tensor(item.attention_mask, dtype=torch.long)
            labels[row, :seq_len] = torch.tensor(item.labels, dtype=torch.long)
            sample_weights[row] = float(item.weight)

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "sample_weights": sample_weights,
            "doc_ids": [item.doc_id for item in batch],
            "offsets": [item.offsets for item in batch],
            "seq_lens": [len(item.input_ids) for item in batch],
        }

    return collate


def compute_class_weights(
    windows: list[AlignedWindow],
    *,
    max_weight: float = 2.5,
) -> torch.Tensor:
    """Inverse-sqrt bounded class weights handling heavy O-vs-entity token imbalance."""
    counts: Counter[int] = Counter()
    for win in windows:
        for lab in win.labels:
            if lab != IGNORE_INDEX:
                counts[lab] += 1
    o_count = max(counts.get(0, 1), 1)
    weights = []
    for idx in range(len(BIO_LABELS)):
        if idx == 0:
            weights.append(1.0)
        else:
            c = counts.get(idx, 0)
            if c == 0:
                weights.append(1.0)
            else:
                raw = math.sqrt(o_count / c)
                weights.append(min(max(raw, 1.0), max_weight))
    return torch.tensor(weights, dtype=torch.float32)


def token_focal_ce_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    class_weights: torch.Tensor,
    *,
    sample_weights: torch.Tensor | None = None,
    focal_gamma: float = 0.5,
) -> torch.Tensor:
    """Class-weighted token cross-entropy with optional focal modulation and sample weighting."""
    bsz, seq_len, num_classes = logits.shape
    flat_logits = logits.reshape(-1, num_classes)
    flat_labels = labels.reshape(-1)
    valid_mask = flat_labels != IGNORE_INDEX

    if not torch.any(valid_mask):
        return logits.sum() * 0.0

    ce = F.cross_entropy(
        flat_logits,
        flat_labels,
        weight=class_weights,
        ignore_index=IGNORE_INDEX,
        reduction="none",
    )
    if focal_gamma > 0.0:
        with torch.no_grad():
            probs = torch.softmax(flat_logits, dim=-1)
            safe_labels = flat_labels.clamp(min=0)
            pt = probs.gather(1, safe_labels.unsqueeze(1)).squeeze(1)
        ce = ((1.0 - pt).clamp(min=1e-6) ** focal_gamma) * ce

    ce = ce.reshape(bsz, seq_len)
    valid_2d = (labels != IGNORE_INDEX).to(ce.dtype)
    if sample_weights is not None:
        token_weights = valid_2d * sample_weights.unsqueeze(1)
    else:
        token_weights = valid_2d
    denom = token_weights.sum().clamp(min=1.0)
    return (ce * token_weights).sum() / denom


def build_optimizer_and_scheduler(
    model: nn.Module,
    config: TrainingConfig,
) -> tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LambdaLR]:
    """AdamW with differential head/backbone LR + no decay on bias/LayerNorm + cosine decay."""
    no_decay = ("bias", "LayerNorm.weight", "layer_norm.weight", "layernorm.weight")
    head_lr = config.learning_rate * config.head_lr_multiplier
    grouped = [
        {
            "params": [
                p for n, p in model.named_parameters()
                if p.requires_grad and "classifier" not in n and not any(nd in n for nd in no_decay)
            ],
            "lr": config.learning_rate,
            "weight_decay": config.weight_decay,
        },
        {
            "params": [
                p for n, p in model.named_parameters()
                if p.requires_grad and "classifier" not in n and any(nd in n for nd in no_decay)
            ],
            "lr": config.learning_rate,
            "weight_decay": 0.0,
        },
        {
            "params": [
                p for n, p in model.named_parameters()
                if p.requires_grad and "classifier" in n
            ],
            "lr": head_lr,
            "weight_decay": 0.0,
        },
    ]
    grouped = [g for g in grouped if g["params"]]
    optimizer = torch.optim.AdamW(grouped, lr=config.learning_rate)
    warmup_steps = max(1, int(config.max_steps * config.warmup_ratio))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, config.max_steps - warmup_steps))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    return optimizer, scheduler


def _resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


def _build_length_bucketed_batches(
    windows: list[AlignedWindow],
    *,
    batch_size: int,
    total_steps: int,
    seed: int,
    sampling_weights: list[float] | None = None,
) -> list[list[AlignedWindow]]:
    """Construct length-bucketed mini-batches minimizing padding FLOPs for both uniform & weighted modes."""
    rng = random.Random(seed)
    total_needed = total_steps * batch_size
    if sampling_weights is not None:
        # Weighted draw of indices (deterministic) then sort into mega-chunks of 16 batches by length
        chosen = rng.choices(windows, weights=sampling_weights, k=total_needed)
        batches: list[list[AlignedWindow]] = []
        mega = batch_size * 16
        for start in range(0, len(chosen), mega):
            chunk = sorted(chosen[start : start + mega], key=lambda w: len(w.input_ids))
            sub_batches = [chunk[i : i + batch_size] for i in range(0, len(chunk), batch_size)]
            rng.shuffle(sub_batches)
            batches.extend(sub_batches)
        return batches[:total_steps]

    # Uniform epoch-level length-bucketed batches with per-epoch jitter
    batches = []
    epoch_idx = 0
    while len(batches) < total_steps:
        epoch_idx += 1
        ordered = sorted(
            windows,
            key=lambda w: len(w.input_ids) + rng.randint(-6, 6),
        )
        ep_batches = [
            ordered[i : i + batch_size]
            for i in range(0, len(ordered) - (len(ordered) % batch_size), batch_size)
        ]
        rng.shuffle(ep_batches)
        batches.extend(ep_batches)
    return batches[:total_steps]


class FineTunedTokenDetector:
    """Inference wrapper for trained D4 / D5 contextual token classifiers."""

    def __init__(
        self,
        model: nn.Module,
        tokenizer: Any,
        *,
        name: str = "D4_finetuned_encoder",
        device: str | torch.device = "cpu",
        max_length: int = 160,
        doc_stride: int = 40,
        batch_size: int = 32,
        temperature: float = 1.0,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.name = name
        self.device = torch.device(device)
        self.max_length = max_length
        self.doc_stride = doc_stride
        self.batch_size = batch_size
        self.temperature = temperature
        self.model.to(self.device)
        self.model.eval()

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_dir: str | Path,
        *,
        name: str | None = None,
        device: str = "auto",
        temperature: float = 1.0,
    ) -> "FineTunedTokenDetector":
        ckpt = Path(checkpoint_dir)
        meta_path = ckpt / "training_meta.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        tok = AutoTokenizer.from_pretrained(ckpt, use_fast=True)
        model = AutoModelForTokenClassification.from_pretrained(ckpt)
        dev = _resolve_device(device)
        return cls(
            model,
            tok,
            name=name or meta.get("detector_name", ckpt.name),
            device=dev,
            max_length=int(meta.get("max_length", 160)),
            doc_stride=int(meta.get("doc_stride", 40)),
            temperature=temperature,
        )

    def predict_documents(
        self,
        documents: tuple[AnnotatedDocument, ...] | list[AnnotatedDocument],
        *,
        threshold: float = 0.05,
        return_token_entropy: bool = False,
    ) -> DetectorResult:
        t0 = perf_counter()
        c0 = process_time()
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)

        windows: list[AlignedWindow] = []
        doc_text_map: dict[str, str] = {}
        for doc in documents:
            doc_text_map[doc.doc_id] = doc.text
            windows.extend(
                align_document_to_windows(
                    doc,
                    self.tokenizer,
                    max_length=self.max_length,
                    doc_stride=self.doc_stride,
                )
            )

        # Length-sort windows strictly for zero-padding-waste batched inference
        windows.sort(key=lambda w: len(w.input_ids))
        pad_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 0
        loader = DataLoader(
            TokenWindowDataset(windows),
            batch_size=self.batch_size,
            shuffle=False,
            collate_fn=make_collate_fn(pad_id),
        )

        per_doc_spans: dict[str, list[DetectedSpan]] = {doc.doc_id: [] for doc in documents}
        per_doc_entropies: dict[str, list[float]] = {doc.doc_id: [] for doc in documents}
        total_tokens = 0
        min_decode = min(max(threshold, 0.05), 0.05) if threshold <= 0.05 else threshold

        self.model.eval()
        with torch.no_grad():
            for batch in loader:
                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)
                total_tokens += int(attention_mask.sum().item())
                logits = self.model(input_ids=input_ids, attention_mask=attention_mask).logits
                if self.temperature != 1.0:
                    logits = logits / self.temperature
                probs_t = torch.softmax(logits, dim=-1)
                if return_token_entropy:
                    ent_t = -(probs_t * probs_t.clamp(min=1e-7).log()).sum(dim=-1)
                    ent_list = ent_t.cpu().tolist()
                else:
                    ent_list = None
                probs_list = probs_t.cpu().tolist()

                for row_idx, (doc_id, offsets, seq_len) in enumerate(
                    zip(batch["doc_ids"], batch["offsets"], batch["seq_lens"])
                ):
                    spans = decode_window_spans(
                        doc_text_map[doc_id],
                        offsets,
                        probs_list[row_idx][:seq_len],
                        min_score=min_decode,
                        source=self.name,
                    )
                    per_doc_spans[doc_id].extend(spans)
                    if ent_list is not None:
                        valid_ent = [
                            ent_list[row_idx][ti]
                            for ti, (os_, oe_) in enumerate(offsets[:seq_len])
                            if os_ < oe_
                        ]
                        if valid_ent:
                            top_k = sorted(valid_ent, reverse=True)[:5]
                            per_doc_entropies[doc_id].append(sum(top_k) / len(top_k))

        preds = {doc_id: merge_window_predictions(spans) for doc_id, spans in per_doc_spans.items()}
        wall = perf_counter() - t0
        cpu = process_time() - c0
        peak_vram = (
            int(torch.cuda.max_memory_allocated(self.device))
            if self.device.type == "cuda"
            else None
        )
        meta: dict[str, object] = {
            "total_tokens": total_tokens,
            "tokens_per_second": total_tokens / wall if wall > 0 else 0.0,
            "docs_per_second": len(documents) / wall if wall > 0 else 0.0,
            "device": str(self.device),
            "temperature": self.temperature,
        }
        if return_token_entropy:
            meta["doc_top5_entropy"] = {
                doc_id: (sum(vals) / len(vals) if vals else 0.0)
                for doc_id, vals in per_doc_entropies.items()
            }

        return DetectorResult(
            detector_name=self.name,
            predictions=preds,
            wall_seconds=wall,
            cpu_seconds=cpu,
            peak_rss_bytes=_peak_rss_bytes(),
            peak_vram_bytes=peak_vram,
            metadata=meta,
        )

    def predict_text(self, text: str, *, threshold: float = 0.5) -> tuple[DetectedSpan, ...]:
        doc = AnnotatedDocument("single", text, (), "eval", "single", "single")
        return self.predict_documents([doc], threshold=threshold).predictions["single"]


def train_token_classifier(
    train_docs: list[AnnotatedDocument],
    dev_docs: list[AnnotatedDocument],
    output_dir: str | Path,
    *,
    config: TrainingConfig | None = None,
    detector_name: str = "D4_finetuned_encoder",
    doc_sampling_weights: dict[str, float] | None = None,
    init_checkpoint_dir: str | Path | None = None,
) -> tuple[FineTunedTokenDetector, dict[str, object]]:
    """Train a compact contextual encoder with a custom PyTorch loop and full profiling."""
    cfg = config or TrainingConfig()
    set_deterministic_seed(cfg.seed)
    device = _resolve_device(cfg.device)
    use_amp = bool(cfg.use_amp_if_cuda and device.type == "cuda")

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    t_start = perf_counter()
    c_start = process_time()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    load_src = str(init_checkpoint_dir) if init_checkpoint_dir is not None else cfg.model_id
    tokenizer = AutoTokenizer.from_pretrained(load_src, use_fast=True)
    model = AutoModelForTokenClassification.from_pretrained(
        load_src,
        num_labels=len(BIO_LABELS),
        id2label=ID_TO_BIO,
        label2id=LABEL_TO_BIO_ID,
        ignore_mismatched_sizes=True,
    )
    if cfg.freeze_embeddings:
        for param_name, param in model.named_parameters():
            if "embeddings" in param_name:
                param.requires_grad = False
    model.to(device)

    train_windows: list[AlignedWindow] = []
    sampling_weights_list: list[float] = []
    for doc in train_docs:
        w_val = float(doc_sampling_weights.get(doc.doc_id, 1.0)) if doc_sampling_weights else 1.0
        wins = align_document_to_windows(
            doc, tokenizer, max_length=cfg.max_length, doc_stride=cfg.doc_stride, weight=1.0
        )
        train_windows.extend(wins)
        sampling_weights_list.extend([w_val] * len(wins))

    if not train_windows:
        raise ValueError("training set produced zero aligned windows")

    class_weights = compute_class_weights(train_windows, max_weight=cfg.max_class_weight).to(device)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    collate_fn = make_collate_fn(pad_id)

    scheduled_batches = _build_length_bucketed_batches(
        train_windows,
        batch_size=cfg.batch_size,
        total_steps=cfg.max_steps,
        seed=cfg.seed,
        sampling_weights=sampling_weights_list if doc_sampling_weights is not None else None,
    )

    optimizer, scheduler = build_optimizer_and_scheduler(model, cfg)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    history: list[dict[str, object]] = []
    best_dev_score = -1.0
    best_step = 0
    no_improve_evals = 0
    total_train_tokens = 0
    total_train_examples = 0
    running_loss = 0.0
    running_grad_norm = 0.0
    running_steps = 0

    def evaluate_dev(cur_step: int) -> dict[str, object]:
        det = FineTunedTokenDetector(
            model,
            tokenizer,
            name=detector_name,
            device=device,
            max_length=cfg.max_length,
            doc_stride=cfg.doc_stride,
            batch_size=cfg.eval_batch_size,
        )
        res = det.predict_documents(dev_docs, threshold=0.05)
        metrics = evaluate_predictions(dev_docs, res.predictions, threshold=0.50, bootstrap_reps=20)
        return {
            "step": cur_step,
            "person_exact_f1": metrics["per_label_exact"]["PERSON"]["f1"],
            "person_exact_f5": metrics["per_label_exact"]["PERSON"]["f5"],
            "person_exact_precision": metrics["per_label_exact"]["PERSON"]["precision"],
            "person_exact_recall": metrics["per_label_exact"]["PERSON"]["recall"],
            "person_overlap_f1": metrics["per_label_overlap"]["PERSON"]["f1"],
            "overall_exact_f1": metrics["overall_exact"]["f1"],
            "eval_wall_seconds": round(res.wall_seconds, 3),
        }

    model.train()
    for step_idx, raw_batch in enumerate(scheduled_batches, start=1):
        batch = collate_fn(raw_batch)
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)
        sample_weights = batch["sample_weights"].to(device)

        total_train_tokens += int(attention_mask.sum().item())
        total_train_examples += int(input_ids.shape[0])

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=use_amp):
            logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
            loss = token_focal_ce_loss(
                logits,
                labels,
                class_weights,
                sample_weights=sample_weights,
                focal_gamma=cfg.focal_gamma,
            )

        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite training loss at step {step_idx}: {loss.item()}")

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm))
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        running_loss += float(loss.item())
        running_grad_norm += grad_norm
        running_steps += 1

        if step_idx % cfg.eval_every_steps == 0 or step_idx == len(scheduled_batches):
            dev_eval = evaluate_dev(step_idx)
            mean_loss = running_loss / max(running_steps, 1)
            mean_grad = running_grad_norm / max(running_steps, 1)
            row = {
                "step": step_idx,
                "train_loss": round(mean_loss, 6),
                "mean_grad_norm": round(mean_grad, 4),
                "lr": scheduler.get_last_lr()[0],
                "tokens_seen": total_train_tokens,
                "examples_seen": total_train_examples,
                **dev_eval,
            }
            history.append(row)
            print(
                f"    [{detector_name}] step {step_idx}/{len(scheduled_batches)} | loss={mean_loss:.4f} "
                f"| dev P_F1={dev_eval['person_exact_f1']:.4f} "
                f"(R={dev_eval['person_exact_recall']:.3f} P={dev_eval['person_exact_precision']:.3f}) "
                f"| tokens={total_train_tokens}",
                flush=True,
            )
            running_loss = 0.0
            running_grad_norm = 0.0
            running_steps = 0

            score = (
                float(dev_eval["person_exact_f1"] or 0.0) * 0.6
                + float(dev_eval["person_exact_f5"] or 0.0) * 0.4
            )
            if score > best_dev_score:
                best_dev_score = score
                best_step = step_idx
                no_improve_evals = 0
                model.save_pretrained(out_path)
                tokenizer.save_pretrained(out_path)
            else:
                no_improve_evals += 1

            model.train()
            if no_improve_evals >= cfg.early_stopping_patience:
                break

    best_model = AutoModelForTokenClassification.from_pretrained(out_path)
    best_model.to(device)
    best_model.eval()

    wall_total = perf_counter() - t_start
    cpu_total = process_time() - c_start
    peak_vram = int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else None

    weight_file = next(
        (p for p in (out_path / "model.safetensors", out_path / "pytorch_model.bin") if p.exists()),
        None,
    )
    ckpt_sha = file_sha256(weight_file) if weight_file else None

    train_report = {
        "detector_name": detector_name,
        "config": asdict(cfg),
        "device": str(device),
        "amp_enabled": use_amp,
        "num_parameters": int(sum(p.numel() for p in best_model.parameters())),
        "trainable_parameters": int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
        "class_weights": [round(float(x), 4) for x in class_weights.cpu().tolist()],
        "train_documents": len(train_docs),
        "train_windows": len(train_windows),
        "dev_documents": len(dev_docs),
        "weighted_curriculum": doc_sampling_weights is not None,
        "steps_executed": history[-1]["step"] if history else 0,
        "best_step": best_step,
        "best_dev_composite_score": round(best_dev_score, 6),
        "total_train_tokens": total_train_tokens,
        "total_train_examples": total_train_examples,
        "train_wall_seconds": round(wall_total, 4),
        "train_cpu_seconds": round(cpu_total, 4),
        "train_tokens_per_second": round(total_train_tokens / wall_total, 2) if wall_total > 0 else 0.0,
        "peak_rss_bytes": _peak_rss_bytes(),
        "peak_vram_bytes": peak_vram,
        "checkpoint_sha256": ckpt_sha,
        "history": history,
    }
    (out_path / "training_meta.json").write_text(
        json.dumps(
            {
                "detector_name": detector_name,
                "max_length": cfg.max_length,
                "doc_stride": cfg.doc_stride,
                "model_id": cfg.model_id,
                "checkpoint_sha256": ckpt_sha,
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    (out_path / "training_report.json").write_text(
        json.dumps(train_report, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    detector = FineTunedTokenDetector(
        best_model,
        tokenizer,
        name=detector_name,
        device=device,
        max_length=cfg.max_length,
        doc_stride=cfg.doc_stride,
        batch_size=cfg.eval_batch_size,
    )
    return detector, train_report
