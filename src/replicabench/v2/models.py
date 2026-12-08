"""Entity-resolution model architectures and contenders for RB-WORLD-002.

Implements:
- L1: V1-style hand-crafted heuristic scorer (without the V1 +case routing shortcut).
- L2: Standardized L2-regularized Logistic Regression (base 22 features, plus diagnostic 32-feature ablation).
- L3: Splink 4 (DuckDB) Fellegi-Sunter probabilistic record linkage.
- L4: Custom PyTorch LexicalPairMLP (22 base lexical/attribute/temporal features).
- L5: Custom PyTorch RelationalContextNet (gated dual-branch 22 lexical + 10 observable graph-context features).
"""

from __future__ import annotations

from contextlib import redirect_stdout
from dataclasses import dataclass, field
import hashlib
import io
import json
import logging
import math
from typing import Any

import duckdb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from splink import DuckDBAPI, Linker, SettingsCreator, block_on
import splink.comparison_library as cl
import torch
from torch import nn

from .calibration import clip_prob, prob_to_logit, sigmoid
from .features import (
    ALL_FEATURE_NAMES,
    BASE_FEATURE_NAMES,
    CandidatePool,
    RELATIONAL_FEATURE_NAMES,
    _parse,
)
from .world import ObservableRecord

# Silence verbose Splink / DuckDB info logs during deterministic runs.
for _logger_name in ("splink", "splink.internals", "splink.internals.linker", "splink.internals.em_training_session"):
    _lg = logging.getLogger(_logger_name)
    _lg.setLevel(logging.CRITICAL)
    _lg.propagate = False

BASE_DIM = len(BASE_FEATURE_NAMES)
REL_DIM = len(RELATIONAL_FEATURE_NAMES)
ALL_DIM = len(ALL_FEATURE_NAMES)


def _json_sha256(payload: Any) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


class HeuristicScorerV2:
    """L1: Hand-set heuristic pair scorer adapted from RB-WORLD-001 without routing shortcuts."""

    name = "L1_heuristic"
    feature_mode = "base"

    # Index lookup into BASE_FEATURE_NAMES
    _IDX = {name: i for i, name in enumerate(BASE_FEATURE_NAMES)}

    def score_pool_logits(
        self,
        observable: tuple[ObservableRecord, ...],
        pool: CandidatePool,
    ) -> list[float]:
        del observable
        idx = self._IDX
        logits: list[float] = []
        for feat in pool.features:
            if feat[idx["email_exact"]] >= 0.5:
                prob = 0.96
            elif feat[idx["handle_exact"]] >= 0.5:
                prob = 0.88
            elif feat[idx["phone_last7_exact"]] >= 0.5:
                prob = 0.84
            else:
                score = 0.06
                if feat[idx["name_exact"]] >= 0.5 or feat[idx["name_ascii_exact"]] >= 0.5:
                    score += 0.44
                elif feat[idx["surname_exact"]] >= 0.5 and feat[idx["first_initial_match"]] >= 0.5:
                    score += 0.32
                elif feat[idx["name_seq_sim"]] >= 0.78:
                    score += 0.30 * feat[idx["name_seq_sim"]]
                if feat[idx["email_local_sim"]] >= 0.82:
                    score += 0.20 * feat[idx["email_local_sim"]]
                if feat[idx["handle_sim"]] >= 0.82:
                    score += 0.16 * feat[idx["handle_sim"]]
                if feat[idx["dept_match"]] > 0.5:
                    score += 0.18
                elif feat[idx["dept_match"]] < -0.5:
                    score -= 0.08
                if feat[idx["region_match"]] > 0.5:
                    score += 0.14
                elif feat[idx["region_match"]] < -0.5:
                    score -= 0.06
                prob = clip_prob(min(max(score, 0.01), 0.98))
            logits.append(prob_to_logit(prob))
        return logits


@dataclass
class LinearPairScorer:
    """L2 / L2_rel: Standardized L2-regularized logistic regression pair scorer."""

    name: str
    use_relational: bool
    feature_names: tuple[str, ...]
    mean: list[float]
    scale: list[float]
    weights: list[float]
    bias: float
    train_seed: int
    checkpoint_sha256: str

    @classmethod
    def fit(
        cls,
        X_train: np.ndarray,
        y_train: np.ndarray,
        *,
        use_relational: bool = False,
        seed: int = 101,
        c_reg: float = 1.0,
    ) -> LinearPairScorer:
        dim = ALL_DIM if use_relational else BASE_DIM
        names = ALL_FEATURE_NAMES if use_relational else BASE_FEATURE_NAMES
        X = np.asarray(X_train[:, :dim], dtype=np.float64)
        y = np.asarray(y_train, dtype=np.int64)
        if not np.all(np.isfinite(X)):
            raise ValueError("nonfinite values in X_train for LinearPairScorer")

        scaler = StandardScaler()
        Xs = scaler.fit_transform(X)
        # Guard against zero-variance features cleanly.
        safe_scale = [float(s) if s > 1e-12 else 1.0 for s in scaler.scale_]
        clf = LogisticRegression(
            C=c_reg,
            class_weight="balanced",
            max_iter=500,
            random_state=seed,
            solver="lbfgs",
        )
        clf.fit(Xs, y)
        payload = {
            "name": "L2_logreg_rel" if use_relational else "L2_logreg",
            "use_relational": use_relational,
            "feature_names": list(names),
            "mean": [round(float(v), 8) for v in scaler.mean_],
            "scale": [round(float(v), 8) for v in safe_scale],
            "weights": [round(float(v), 8) for v in clf.coef_[0]],
            "bias": round(float(clf.intercept_[0]), 8),
            "train_seed": seed,
        }
        return cls(
            name=payload["name"],
            use_relational=use_relational,
            feature_names=names,
            mean=payload["mean"],
            scale=payload["scale"],
            weights=payload["weights"],
            bias=payload["bias"],
            train_seed=seed,
            checkpoint_sha256=_json_sha256(payload),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_type": "logistic_regression",
            "name": self.name,
            "use_relational": self.use_relational,
            "feature_names": list(self.feature_names),
            "mean": self.mean,
            "scale": self.scale,
            "weights": self.weights,
            "bias": self.bias,
            "train_seed": self.train_seed,
            "checkpoint_sha256": self.checkpoint_sha256,
        }

    def score_matrix_logits(self, X: np.ndarray) -> np.ndarray:
        dim = len(self.weights)
        sub = np.asarray(X[:, :dim], dtype=np.float64)
        mean = np.asarray(self.mean, dtype=np.float64)
        scale = np.asarray(self.scale, dtype=np.float64)
        w = np.asarray(self.weights, dtype=np.float64)
        z = ((sub - mean) / scale) @ w + self.bias
        return np.clip(z, -20.0, 20.0)

    def score_pool_logits(
        self,
        observable: tuple[ObservableRecord, ...],
        pool: CandidatePool,
    ) -> list[float]:
        del observable
        if not pool.features:
            return []
        X = np.asarray(pool.features, dtype=np.float64)
        return [float(v) for v in self.score_matrix_logits(X)]


def _records_to_splink_frames(
    worlds_observable: list[tuple[ObservableRecord, ...]],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Convert strictly observable records into Splink (non_crm, crm) DataFrames."""
    non_crm_rows = []
    crm_rows = []
    for obs_tuple in worlds_observable:
        for r in obs_tuple:
            p = _parse(r)
            row = {
                "unique_id": r.id,
                "tenant": r.tenant,
                "account_ref": r.account_ref or None,
                "identity_folded": p.name_folded or None,
                "surname": p.surname_parts[-1] if p.surname_parts else None,
                "first_name": p.first or None,
                "email_norm": p.email_norm or None,
                "email_local": p.email_local or None,
                "phone7": p.phone7 or None,
                "handle_norm": p.handle_norm or None,
                "department": p.dept_norm or None,
                "region": p.region_norm or None,
            }
            if r.kind == "crm":
                crm_rows.append(row)
            else:
                non_crm_rows.append(row)
    cols = [
        "unique_id", "tenant", "account_ref", "identity_folded", "surname",
        "first_name", "email_norm", "email_local", "phone7", "handle_norm",
        "department", "region",
    ]
    return pd.DataFrame(non_crm_rows, columns=cols), pd.DataFrame(crm_rows, columns=cols)


def _splink_settings_creator() -> SettingsCreator:
    return SettingsCreator(
        link_type="link_only",
        unique_id_column_name="unique_id",
        blocking_rules_to_generate_predictions=[block_on("tenant")],
        comparisons=[
            cl.JaroWinklerAtThresholds("identity_folded", [0.92, 0.80]),
            cl.JaroWinklerAtThresholds("surname", [0.92, 0.80]),
            cl.JaroWinklerAtThresholds("first_name", [0.90, 0.75]),
            cl.ExactMatch("email_norm"),
            cl.JaroWinklerAtThresholds("email_local", [0.90, 0.78]),
            cl.ExactMatch("phone7"),
            cl.JaroWinklerAtThresholds("handle_norm", [0.92, 0.80]),
            cl.ExactMatch("department"),
            cl.ExactMatch("region"),
            cl.ExactMatch("account_ref"),
        ],
        retain_intermediate_calculation_columns=False,
        retain_matching_columns=False,
    )


def _deterministic_duckdb() -> tuple[duckdb.DuckDBPyConnection, DuckDBAPI]:
    con = duckdb.connect(":memory:")
    con.execute("SET threads TO 1;")
    return con, DuckDBAPI(connection=con)


def _round_nested_floats(obj: Any, digits: int = 10) -> Any:
    if isinstance(obj, float):
        return round(obj, digits)
    if isinstance(obj, dict):
        return {k: _round_nested_floats(v, digits) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_round_nested_floats(v, digits) for v in obj]
    return obj


def _silence_splink_loggers() -> None:
    for name in list(logging.root.manager.loggerDict):
        if name == "splink" or name.startswith("splink."):
            lg = logging.getLogger(name)
            lg.setLevel(logging.CRITICAL)
            lg.propagate = False


@dataclass
class SplinkPairScorer:
    """L3: Splink 4 (DuckDB) Fellegi-Sunter probabilistic record linkage scorer."""

    name: str
    settings_dict: dict[str, Any]
    prior_logit: float
    train_seed: int
    checkpoint_sha256: str
    _pair_cache: dict[tuple[str, str], float] = field(default_factory=dict, repr=False, compare=False)

    @classmethod
    def fit(
        cls,
        train_observables: list[tuple[ObservableRecord, ...]],
        *,
        seed: int = 101,
    ) -> SplinkPairScorer:
        _silence_splink_loggers()
        df_left, df_right = _records_to_splink_frames(train_observables)
        con, db_api = _deterministic_duckdb()
        try:
            with redirect_stdout(io.StringIO()):
                linker = Linker([df_left, df_right], _splink_settings_creator(), db_api=db_api)
                _silence_splink_loggers()
                linker.training.estimate_u_using_random_sampling(max_pairs=60_000, seed=seed)
                linker.training.estimate_parameters_using_expectation_maximisation(
                    block_on("tenant", "account_ref")
                )
                linker.training.estimate_parameters_using_expectation_maximisation(
                    block_on("tenant", "surname")
                )
                settings = linker.misc.save_model_to_json()
        finally:
            con.close()
        settings["linker_uid"] = f"rb-world-002-splink-seed{seed}"
        settings = _round_nested_floats(settings, digits=10)
        prior_prob = float(settings.get("probability_two_random_records_match", 0.05))
        prior_logit = prob_to_logit(prior_prob)
        return cls(
            name="L3_splink",
            settings_dict=settings,
            prior_logit=prior_logit,
            train_seed=seed,
            checkpoint_sha256=_json_sha256(settings),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_type": "splink_fellegi_sunter",
            "name": self.name,
            "train_seed": self.train_seed,
            "prior_logit": round(self.prior_logit, 6),
            "checkpoint_sha256": self.checkpoint_sha256,
            "settings": self.settings_dict,
        }

    def score_pool_logits(
        self,
        observable: tuple[ObservableRecord, ...],
        pool: CandidatePool,
    ) -> list[float]:
        if not pool.pairs:
            return []
        if all(pair in self._pair_cache for pair in pool.pairs):
            return [self._pair_cache[pair] for pair in pool.pairs]
        df_left, df_right = _records_to_splink_frames([observable])
        if df_left.empty or df_right.empty:
            return [self.prior_logit] * len(pool.pairs)
        _silence_splink_loggers()
        con, db_api = _deterministic_duckdb()
        try:
            with redirect_stdout(io.StringIO()):
                linker = Linker([df_left, df_right], self.settings_dict, db_api=db_api)
                pred_df = linker.inference.predict().as_pandas_dataframe()
        finally:
            con.close()
        by_pair: dict[tuple[str, str], float] = {}
        if not pred_df.empty:
            for left_id, right_id, prob in zip(
                pred_df["unique_id_l"].tolist(),
                pred_df["unique_id_r"].tolist(),
                pred_df["match_probability"].tolist(),
            ):
                p = float(prob) if (prob is not None and math.isfinite(float(prob))) else sigmoid(self.prior_logit)
                by_pair[(str(left_id), str(right_id))] = prob_to_logit(p)
        out = [by_pair.get(pair, self.prior_logit) for pair in pool.pairs]
        for pair, val in zip(pool.pairs, out):
            self._pair_cache[pair] = val
        return out


class LexicalPairMLP(nn.Module):
    """L4: Custom PyTorch MLP operating strictly on the 22 base lexical/attribute/temporal features."""

    def __init__(
        self,
        input_dim: int = BASE_DIM,
        hidden_dims: tuple[int, int] = (64, 32),
        dropout: float = 0.15,
    ):
        super().__init__()
        h1, h2 = hidden_dims
        self.net = nn.Sequential(
            nn.Linear(input_dim, h1),
            nn.LayerNorm(h1),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(h1, h2),
            nn.LayerNorm(h2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(h2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class RelationalContextNet(nn.Module):
    """L5: Gated dual-branch neural scorer combining lexical features with observable graph context.

    The relational branch encodes observable tenant collision frequencies, customer
    account density, and 2-hop thread neighborhood affinities, then gates the lexical
    representation before fusion. This enables downweighting shared channels (e.g.
    role mailboxes or shared desk phones) and rescuing sparse cross-document threads.
    """

    def __init__(
        self,
        base_dim: int = BASE_DIM,
        rel_dim: int = REL_DIM,
        hidden_dim: int = 48,
        dropout: float = 0.15,
    ):
        super().__init__()
        self.base_dim = base_dim
        self.rel_dim = rel_dim
        self.lex_encoder = nn.Sequential(
            nn.Linear(base_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        rel_hidden = 32
        self.rel_encoder = nn.Sequential(
            nn.Linear(rel_dim, rel_hidden),
            nn.LayerNorm(rel_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.rel_gate = nn.Linear(rel_hidden, hidden_dim)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim * 2 + rel_hidden, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_lex = x[:, : self.base_dim]
        x_rel = x[:, self.base_dim : self.base_dim + self.rel_dim]
        h_lex = self.lex_encoder(x_lex)
        h_rel = self.rel_encoder(x_rel)
        gate = torch.sigmoid(self.rel_gate(h_rel))
        fused = torch.cat([h_lex * gate, h_lex, h_rel], dim=-1)
        return self.head(fused).squeeze(-1)


@dataclass
class NeuralPairScorer:
    """Inference wrapper for trained PyTorch L4 / L5 checkpoints with feature standardization."""

    name: str
    architecture: str
    use_relational: bool
    feature_names: tuple[str, ...]
    mean: list[float]
    scale: list[float]
    model: nn.Module
    train_seed: int
    parameter_count: int
    checkpoint_sha256: str
    training_summary: dict[str, Any]

    def score_matrix_logits(self, X: np.ndarray) -> np.ndarray:
        dim = len(self.feature_names)
        sub = np.asarray(X[:, :dim], dtype=np.float32)
        mean = np.asarray(self.mean, dtype=np.float32)
        scale = np.asarray(self.scale, dtype=np.float32)
        xs = (sub - mean) / scale
        self.model.eval()
        with torch.no_grad():
            logits = self.model(torch.from_numpy(xs)).cpu().numpy()
        if not np.all(np.isfinite(logits)):
            raise ValueError(f"nonfinite logits produced by {self.name}")
        return np.clip(logits.astype(np.float64), -20.0, 20.0)

    def score_pool_logits(
        self,
        observable: tuple[ObservableRecord, ...],
        pool: CandidatePool,
    ) -> list[float]:
        del observable
        if not pool.features:
            return []
        X = np.asarray(pool.features, dtype=np.float32)
        return [float(v) for v in self.score_matrix_logits(X)]

    def export_weights_dict(self) -> dict[str, Any]:
        """Serialize checkpoint cleanly to portable JSON without pickle."""
        state = {
            key: tensor.detach().cpu().to(torch.float32).tolist()
            for key, tensor in self.model.state_dict().items()
        }
        return {
            "model_type": self.architecture,
            "name": self.name,
            "use_relational": self.use_relational,
            "train_seed": self.train_seed,
            "parameter_count": self.parameter_count,
            "feature_names": list(self.feature_names),
            "mean": self.mean,
            "scale": self.scale,
            "checkpoint_sha256": self.checkpoint_sha256,
            "training_summary": self.training_summary,
            "state_dict": state,
        }


def state_dict_sha256(model: nn.Module, mean: list[float], scale: list[float]) -> str:
    payload = {
        "mean": [round(float(v), 7) for v in mean],
        "scale": [round(float(v), 7) for v in scale],
        "weights": {
            k: np.round(v.detach().cpu().numpy().astype(np.float64), 7).tolist()
            for k, v in sorted(model.state_dict().items())
        },
    }
    return _json_sha256(payload)
