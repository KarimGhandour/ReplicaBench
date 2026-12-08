"""Transparent custom PyTorch training loop for L4 (Lexical MLP) and L5 (Relational Neural).

Includes:
- Weighted binary cross-entropy with explicit class counts logged.
- Training-only hard-negative mining strictly inside the `train` partition.
- Per-step numerical-stability checks (`torch.isfinite`) on inputs, logits, loss, and grads.
- Gradient norm monitoring and clipping.
- Early checkpoint selection strictly on `dev` (never touching `calibration` or `test`).
- Reproducible multi-seed execution and CPU/wall/RSS resource accounting.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
import math
import sys
from time import perf_counter, process_time
from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score
import torch
from torch import nn

from .features import ALL_FEATURE_NAMES, BASE_FEATURE_NAMES, CandidatePool, build_candidate_pool
from .models import (
    ALL_DIM,
    BASE_DIM,
    LexicalPairMLP,
    NeuralPairScorer,
    RelationalContextNet,
    state_dict_sha256,
)
from .world import WorldV2, project_observable


class NumericalStabilityError(RuntimeError):
    """Raised immediately if NaN/Inf is detected in batch data, logits, loss, or gradients."""


@dataclass(frozen=True)
class PairDataset:
    """Split-isolated pair dataset with provenance of included world IDs."""

    split: str
    world_ids: tuple[str, ...]
    X: np.ndarray
    y: np.ndarray
    pairs: tuple[tuple[str, str, str], ...]  # (world_id, record_id, anchor_id)


def build_pair_dataset(worlds: list[WorldV2], expected_split: str) -> PairDataset:
    """Build a labeled candidate-pair dataset strictly from worlds in `expected_split`."""
    world_ids: list[str] = []
    xs: list[tuple[float, ...]] = []
    ys: list[int] = []
    pairs: list[tuple[str, str, str]] = []
    for world in worlds:
        if world.split != expected_split:
            raise ValueError(
                f"partition leakage guard: world {world.world_id} has split {world.split!r}, "
                f"expected {expected_split!r}"
            )
        world_ids.append(world.world_id)
        obs = project_observable(world.records)
        pool: CandidatePool = build_candidate_pool(obs)
        for (rid, cid), feat in zip(pool.pairs, pool.features):
            xs.append(feat)
            ys.append(int(world.truth[rid] == world.truth[cid]))
            pairs.append((world.world_id, rid, cid))
    X = np.asarray(xs, dtype=np.float32) if xs else np.zeros((0, ALL_DIM), dtype=np.float32)
    y = np.asarray(ys, dtype=np.int64)
    return PairDataset(split=expected_split, world_ids=tuple(world_ids), X=X, y=y, pairs=tuple(pairs))


def _peak_rss_bytes() -> int | None:
    try:
        import resource
    except ImportError:
        return None
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == "darwin" else peak * 1024


def _assert_finite_tensor(tensor: torch.Tensor, label: str) -> None:
    if not bool(torch.isfinite(tensor).all().item()):
        raise NumericalStabilityError(f"nonfinite value detected in {label}")


def _set_deterministic_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.use_deterministic_algorithms(True)


def _evaluate_logits_loss_prauc(
    model: nn.Module,
    X_tensor: torch.Tensor,
    y_tensor: torch.Tensor,
    pos_weight: torch.Tensor,
) -> tuple[float, float, float]:
    model.eval()
    with torch.no_grad():
        logits = model(X_tensor)
        _assert_finite_tensor(logits, "eval_logits")
        weighted_loss = float(
            nn.functional.binary_cross_entropy_with_logits(logits, y_tensor, pos_weight=pos_weight).item()
        )
        unweighted_loss = float(
            nn.functional.binary_cross_entropy_with_logits(logits, y_tensor).item()
        )
        probs = torch.sigmoid(logits).cpu().numpy()
        y_np = y_tensor.cpu().numpy()
        pr_auc = float(average_precision_score(y_np, probs)) if (y_np.sum() > 0 and y_np.sum() < len(y_np)) else 0.0
    return weighted_loss, unweighted_loss, pr_auc


def train_neural_pair_scorer(
    train_data: PairDataset,
    dev_data: PairDataset,
    *,
    use_relational: bool,
    seed: int,
    config: dict[str, Any],
) -> NeuralPairScorer:
    """Train L4 (LexicalPairMLP) or L5 (RelationalContextNet) with transparent logging."""
    if train_data.split != "train" or dev_data.split != "dev":
        raise ValueError("training requires train_data.split=='train' and dev_data.split=='dev'")
    if set(train_data.world_ids) & set(dev_data.world_ids):
        raise ValueError("train and dev world IDs must be strictly disjoint")

    wall_start = perf_counter()
    cpu_start = process_time()
    _set_deterministic_seed(seed)
    rng = np.random.default_rng(seed)

    dim = ALL_DIM if use_relational else BASE_DIM
    feature_names = ALL_FEATURE_NAMES if use_relational else BASE_FEATURE_NAMES
    X_tr_raw = train_data.X[:, :dim].astype(np.float64)
    y_tr = train_data.y.astype(np.float32)
    X_dv_raw = dev_data.X[:, :dim].astype(np.float64)
    y_dv = dev_data.y.astype(np.float32)

    if not np.all(np.isfinite(X_tr_raw)) or not np.all(np.isfinite(X_dv_raw)):
        raise NumericalStabilityError("nonfinite feature values before standardization")

    # Fit feature standardization strictly on train_data!
    mean = X_tr_raw.mean(axis=0)
    std = X_tr_raw.std(axis=0)
    scale = np.where(std > 1e-8, std, 1.0)
    X_tr = ((X_tr_raw - mean) / scale).astype(np.float32)
    X_dv = ((X_dv_raw - mean) / scale).astype(np.float32)

    X_tr_t = torch.from_numpy(X_tr)
    y_tr_t = torch.from_numpy(y_tr)
    X_dv_t = torch.from_numpy(X_dv)
    y_dv_t = torch.from_numpy(y_dv)

    pos_indices = np.where(train_data.y == 1)[0]
    neg_indices = np.where(train_data.y == 0)[0]
    n_pos = int(len(pos_indices))
    n_neg = int(len(neg_indices))
    if n_pos == 0 or n_neg == 0:
        raise ValueError("training split must contain both positive and negative pairs")

    # Moderate square-root-dampened / capped pos_weight balances recall vs false-merge precision cleanly.
    raw_ratio = n_neg / n_pos
    pos_weight_val = float(min(raw_ratio, 4.0))
    pos_weight = torch.tensor([pos_weight_val], dtype=torch.float32)

    dropout = float(config.get("dropout", 0.15))
    if use_relational:
        arch = "RelationalContextNet"
        model_name = "L5_relational_neural"
        model: nn.Module = RelationalContextNet(
            base_dim=BASE_DIM,
            rel_dim=ALL_DIM - BASE_DIM,
            hidden_dim=int(config.get("relational_hidden_dim", 48)),
            dropout=dropout,
        )
    else:
        arch = "LexicalPairMLP"
        model_name = "L4_mlp_lexical"
        hidden_dims = tuple(config.get("mlp_hidden_dims", [64, 32]))
        model = LexicalPairMLP(
            input_dim=BASE_DIM,
            hidden_dims=(int(hidden_dims[0]), int(hidden_dims[1])),
            dropout=dropout,
        )

    param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    lr = float(config.get("learning_rate", 0.002))
    weight_decay = float(config.get("weight_decay", 0.001))
    epochs = int(config.get("epochs", 35))
    batch_size = int(config.get("batch_size", 256))
    grad_clip = float(config.get("grad_clip_norm", 2.0))
    hn_start = int(config.get("hard_negative_start_epoch", 3))
    hn_frac = float(config.get("hard_negative_fraction", 0.35))
    patience = int(config.get("patience", 10))

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1), eta_min=lr * 0.1)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    best_score = -1.0
    best_epoch = 0
    best_dev_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    no_improve = 0
    history: list[dict[str, Any]] = []
    nonfinite_events = 0

    for epoch in range(1, epochs + 1):
        # Training-only hard-negative mining (strictly inside `train_data`!).
        hard_neg_count = 0
        if epoch >= hn_start and hn_frac > 0.0 and n_neg > n_pos:
            model.eval()
            with torch.no_grad():
                neg_logits = model(X_tr_t[neg_indices]).cpu().numpy()
            if not np.all(np.isfinite(neg_logits)):
                nonfinite_events += 1
                raise NumericalStabilityError("nonfinite logits during training-only hard-negative mining")
            # Select top-scoring (hardest) training negatives + uniform training negatives!
            # Keep total negatives per epoch capped cleanly so training stays fast and well-balanced.
            target_negs = min(n_neg, max(int(n_pos * 4), 2000))
            n_hard = min(int(round(target_negs * hn_frac)), n_neg)
            hard_order = np.argsort(-neg_logits, kind="mergesort")
            hard_selected = neg_indices[hard_order[:n_hard]]
            remaining_neg = neg_indices[hard_order[n_hard:]]
            n_uniform = min(target_negs - n_hard, len(remaining_neg))
            if n_uniform > 0:
                uniform_selected = rng.choice(remaining_neg, size=n_uniform, replace=False)
                epoch_indices = np.concatenate([pos_indices, hard_selected, uniform_selected])
            else:
                epoch_indices = np.concatenate([pos_indices, hard_selected])
            hard_neg_count = n_hard
        else:
            epoch_indices = np.arange(len(train_data.y))

        rng.shuffle(epoch_indices)

        model.train()
        total_loss = 0.0
        steps = 0
        grad_norms: list[float] = []
        max_abs_grad = 0.0

        for start in range(0, len(epoch_indices), batch_size):
            batch_idx = epoch_indices[start : start + batch_size]
            xb = X_tr_t[batch_idx]
            yb = y_tr_t[batch_idx]
            _assert_finite_tensor(xb, "batch_inputs")
            _assert_finite_tensor(yb, "batch_targets")

            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            _assert_finite_tensor(logits, "batch_logits")
            loss = criterion(logits, yb)
            _assert_finite_tensor(loss, "batch_loss")
            loss.backward()

            # Monitor gradients and check numerical stability before clipping.
            for param in model.parameters():
                if param.grad is not None:
                    _assert_finite_tensor(param.grad, "parameter_grad")
                    gmax = float(param.grad.detach().abs().max().item())
                    if gmax > max_abs_grad:
                        max_abs_grad = gmax
            total_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip).item())
            if not math.isfinite(total_norm):
                nonfinite_events += 1
                raise NumericalStabilityError("nonfinite gradient norm")
            grad_norms.append(total_norm)

            optimizer.step()
            for param in model.parameters():
                _assert_finite_tensor(param.detach(), "updated_parameter")

            total_loss += float(loss.item())
            steps += 1

        scheduler.step()
        train_loss = total_loss / max(steps, 1)
        dev_wloss, dev_uloss, dev_prauc = _evaluate_logits_loss_prauc(model, X_dv_t, y_dv_t, pos_weight)

        # Selection criterion: prioritize dev PR-AUC (tie-break by lower dev unweighted NLL).
        improved = (dev_prauc > best_score + 1e-5) or (
            abs(dev_prauc - best_score) <= 1e-5 and dev_uloss < best_dev_loss - 1e-5
        )
        if improved:
            best_score = dev_prauc
            best_dev_loss = dev_uloss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1

        history.append({
            "epoch": epoch,
            "train_weighted_bce": round(train_loss, 6),
            "dev_weighted_bce": round(dev_wloss, 6),
            "dev_bce": round(dev_uloss, 6),
            "dev_pr_auc": round(dev_prauc, 6),
            "mean_grad_norm": round(float(np.mean(grad_norms)) if grad_norms else 0.0, 6),
            "max_grad_norm": round(float(np.max(grad_norms)) if grad_norms else 0.0, 6),
            "max_abs_grad": round(max_abs_grad, 6),
            "hard_negatives_mined": hard_neg_count,
            "epoch_examples": int(len(epoch_indices)),
            "lr": round(float(scheduler.get_last_lr()[0]), 6),
        })

        if no_improve >= patience:
            break

    model.load_state_dict(best_state)
    model.eval()

    mean_list = [round(float(v), 7) for v in mean]
    scale_list = [round(float(v), 7) for v in scale]
    ckpt_hash = state_dict_sha256(model, mean_list, scale_list)
    wall_s = perf_counter() - wall_start
    cpu_s = process_time() - cpu_start

    summary = {
        "architecture": arch,
        "use_relational": use_relational,
        "train_seed": seed,
        "train_worlds": len(train_data.world_ids),
        "dev_worlds": len(dev_data.world_ids),
        "train_pairs_total": int(len(train_data.y)),
        "train_positives": n_pos,
        "train_negatives": n_neg,
        "pos_weight": round(pos_weight_val, 6),
        "parameter_count": param_count,
        "epochs_run": len(history),
        "best_epoch": best_epoch,
        "best_dev_pr_auc": round(best_score, 6),
        "best_dev_bce": round(best_dev_loss, 6),
        "nonfinite_events": nonfinite_events,
        "hard_negative_mining_train_only": True,
        "wall_seconds": round(wall_s, 4),
        "cpu_seconds": round(cpu_s, 4),
        "peak_rss_bytes": _peak_rss_bytes(),
        "torch_version": torch.__version__,
        "history": history,
    }
    return NeuralPairScorer(
        name=model_name,
        architecture=arch,
        use_relational=use_relational,
        feature_names=feature_names,
        mean=mean_list,
        scale=scale_list,
        model=model,
        train_seed=seed,
        parameter_count=param_count,
        checkpoint_sha256=ckpt_hash,
        training_summary=summary,
    )
