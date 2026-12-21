"""Online ML monitoring: PSI feature drift, rolling performance guard, and causal HMM regime filter."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class DriftStatus:
    """Result of a live feature distribution drift check."""

    level: str  # "ok", "warn", "critical"
    max_psi: float
    mean_psi: float
    action: str  # "none", "tighten_conf", "pause"
    worst_feature: str | None = None


@dataclass(frozen=True)
class PerfStatus:
    """Rolling live trade performance vs model expectation."""

    n_trades: int
    win_rate: float
    avg_realized_r: float
    avg_predicted_r: float
    degraded: bool
    reason: str | None = None


@dataclass(frozen=True)
class RegimeState:
    """Causal filtered market regime probabilities at the latest bar."""

    label: str  # "calm", "trending", "choppy"
    p_calm: float
    p_trending: float
    p_choppy: float
    allow_trade: bool


class FeatureDriftMonitor:
    """Population Stability Index (PSI) monitor comparing live features against training baseline."""

    def __init__(self, max_features: int = 12, n_bins: int = 8) -> None:
        self.max_features = max(1, int(max_features))
        self.n_bins = max(4, int(n_bins))
        self.feature_bins: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    def fit(self, X: pd.DataFrame, feature_names: Sequence[str] | None = None) -> FeatureDriftMonitor:
        """Store quantile bin edges and expected proportions from training features."""
        cols = [c for c in (feature_names or list(X.columns)) if c in X.columns][: self.max_features]
        self.feature_bins.clear()
        qs = np.linspace(0.0, 1.0, self.n_bins + 1)

        for col in cols:
            vals = pd.to_numeric(X[col], errors="coerce").dropna().to_numpy(dtype=np.float64)
            if len(vals) < 30 or float(np.std(vals)) < 1e-12:
                continue
            edges = np.unique(np.quantile(vals, qs))
            if len(edges) < 3:
                continue
            edges[0] = -np.inf
            edges[-1] = np.inf
            counts, _ = np.histogram(vals, bins=edges)
            props = np.clip(counts / max(1, len(vals)), 1e-4, None)
            props = props / props.sum()
            self.feature_bins[col] = (edges, props)
        return self

    def compute_psi(self, X: pd.DataFrame) -> tuple[float, float, dict[str, float]]:
        """Compute PSI per monitored feature on a live feature window."""
        if not self.feature_bins or len(X) == 0:
            return 0.0, 0.0, {}

        per_feat: dict[str, float] = {}
        for col, (edges, exp_props) in self.feature_bins.items():
            if col not in X.columns or col.startswith("HTF_"):
                continue
            vals = pd.to_numeric(X[col], errors="coerce").dropna().to_numpy(dtype=np.float64)
            if len(vals) == 0:
                continue
            counts, _ = np.histogram(vals, bins=edges)
            act_props = np.clip(counts / max(1, len(vals)), 1e-4, None)
            act_props = act_props / act_props.sum()
            psi = float(np.sum((act_props - exp_props) * np.log(act_props / exp_props)))
            per_feat[col] = psi

        if not per_feat:
            return 0.0, 0.0, {}
        vals_psi = list(per_feat.values())
        return float(max(vals_psi)), float(np.mean(vals_psi)), per_feat

    def check_drift(
        self,
        X: pd.DataFrame,
        warn_psi: float = 0.25,
        critical_psi: float = 0.45,
    ) -> DriftStatus:
        """Evaluate drift severity and recommended guard action."""
        max_psi, mean_psi, per_feat = self.compute_psi(X)
        worst = max(per_feat, key=per_feat.get) if per_feat else None
        if mean_psi >= critical_psi:
            return DriftStatus("critical", max_psi, mean_psi, "pause", worst)
        if mean_psi >= warn_psi:
            return DriftStatus("warn", max_psi, mean_psi, "tighten_conf", worst)
        return DriftStatus("ok", max_psi, mean_psi, "none", worst)


class RollingPerformanceMonitor:
    """Tracks rolling live realized R vs predicted E[R] to detect concept drift."""

    def __init__(self, window: int = 25, min_trades: int = 12, min_avg_r: float = -0.25) -> None:
        self.window = max(5, int(window))
        self.min_trades = max(3, int(min_trades))
        self.min_avg_r = float(min_avg_r)
        self._records: deque[tuple[float, float]] = deque(maxlen=self.window)

    def record(self, predicted_r: float, realized_r: float) -> None:
        """Record one completed live trade."""
        self._records.append((float(predicted_r), float(realized_r)))

    def status(self) -> PerfStatus:
        """Return rolling win rate, realized R, and whether degradation circuit breaker triggered."""
        n = len(self._records)
        if n == 0:
            return PerfStatus(0, 0.0, 0.0, 0.0, False, None)

        preds = np.array([r[0] for r in self._records], dtype=np.float64)
        reals = np.array([r[1] for r in self._records], dtype=np.float64)
        win_rate = float(np.mean(reals > 0.0))
        avg_real = float(np.mean(reals))
        avg_pred = float(np.mean(preds))

        degraded = n >= self.min_trades and avg_real < self.min_avg_r
        reason = (
            f"Rolling {n}-trade avg realized R={avg_real:+.3f}R < {self.min_avg_r:+.3f}R"
            if degraded
            else None
        )
        return PerfStatus(n, win_rate, avg_real, avg_pred, degraded, reason)


class OnlineHMMRegimeFilter:
    """Causal 3-state Gaussian HMM (Forward-only filtering, zero look-ahead bias).

    States:
      0 = Calm (low volatility)
      1 = Trending (high ADX, low choppiness)
      2 = Choppy / Turbulent (high choppiness or extreme volatility)
    """

    REGIME_COLS = ("GK_VOL", "ADX_14", "CHOP_14")

    def __init__(self, n_iter: int = 12, sticky: float = 0.90) -> None:
        self.n_iter = max(3, int(n_iter))
        self.sticky = float(np.clip(sticky, 0.5, 0.98))
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None
        self.means_: np.ndarray | None = None  # (3, D)
        self.vars_: np.ndarray | None = None  # (3, D)
        self.trans_: np.ndarray | None = None  # (3, 3)
        self.pi_: np.ndarray = np.array([0.34, 0.33, 0.33], dtype=np.float64)

    def _extract(self, X: pd.DataFrame) -> np.ndarray:
        cols = []
        for c in self.REGIME_COLS:
            if c in X.columns:
                cols.append(pd.to_numeric(X[c], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64))
            else:
                cols.append(np.zeros(len(X), dtype=np.float64))
        return np.column_stack(cols)

    def _emission_probs(self, Z: np.ndarray) -> np.ndarray:
        """Diagonal Gaussian likelihoods (N, 3)."""
        assert self.means_ is not None and self.vars_ is not None
        diff = Z[:, None, :] - self.means_[None, :, :]
        var = np.maximum(self.vars_[None, :, :], 1e-3)
        log_p = -0.5 * np.sum(np.log(2.0 * np.pi * var) + (diff**2) / var, axis=2)
        log_p -= np.max(log_p, axis=1, keepdims=True)
        return np.exp(log_p)

    def fit(self, X: pd.DataFrame) -> OnlineHMMRegimeFilter:
        """Fit 3-state HMM parameters with deterministic regime ordering."""
        raw = self._extract(X)
        if len(raw) < 30:
            return self
        self.mean_ = np.mean(raw, axis=0)
        self.std_ = np.maximum(np.std(raw, axis=0), 1e-8)
        Z = np.clip((raw - self.mean_) / self.std_, -5.0, 5.0)

        # Deterministic initial centroids for (calm, trending, choppy)
        self.means_ = np.array(
            [
                [-0.8, -0.2, -0.2],  # Calm: low vol
                [0.2, 1.0, -0.8],    # Trending: high ADX, low CHOP
                [1.0, -0.7, 1.0],    # Choppy/Turbulent: high vol / high CHOP, low ADX
            ],
            dtype=np.float64,
        )
        self.vars_ = np.ones((3, Z.shape[1]), dtype=np.float64)
        off = (1.0 - self.sticky) / 2.0
        self.trans_ = np.full((3, 3), off, dtype=np.float64)
        np.fill_diagonal(self.trans_, self.sticky)

        # Light EM refinement (diagonal covariance, anchor-regularized to keep state meanings)
        anchor = self.means_.copy()
        for _ in range(self.n_iter):
            em = self._emission_probs(Z)
            alpha = self._forward(em)
            resp = alpha / np.maximum(alpha.sum(axis=1, keepdims=True), 1e-12)
            nk = np.maximum(resp.sum(axis=0), 1.0)
            new_means = (resp.T @ Z) / nk[:, None]
            self.means_ = 0.75 * new_means + 0.25 * anchor
            for k in range(3):
                diff_k = Z - self.means_[k]
                self.vars_[k] = np.maximum((resp[:, k : k + 1] * (diff_k**2)).sum(axis=0) / nk[k], 0.15)
        return self

    def _forward(self, em: np.ndarray) -> np.ndarray:
        """Strictly causal Forward pass (alpha_t depends only on 0..t)."""
        assert self.trans_ is not None
        n = len(em)
        alpha = np.zeros((n, 3), dtype=np.float64)
        a0 = self.pi_ * em[0]
        s0 = float(a0.sum())
        alpha[0] = a0 / s0 if s0 > 0 else self.pi_
        for t in range(1, n):
            at = (alpha[t - 1] @ self.trans_) * em[t]
            st = float(at.sum())
            alpha[t] = at / st if st > 0 else self.pi_
        return alpha

    def filter_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Return causal filtered probabilities (N, 3) for [calm, trending, choppy]."""
        if self.mean_ is None or self.std_ is None or self.means_ is None:
            return np.full((len(X), 3), 1.0 / 3.0, dtype=np.float64)
        raw = self._extract(X)
        Z = np.clip((raw - self.mean_) / self.std_, -5.0, 5.0)
        em = self._emission_probs(Z)
        return self._forward(em)

    def current_regime(self, X: pd.DataFrame, block_choppy_prob: float = 0.75) -> RegimeState:
        """Evaluate current market regime at the latest bar."""
        probs = self.filter_proba(X)
        if len(probs) == 0:
            return RegimeState("calm", 0.34, 0.33, 0.33, True)
        p_calm, p_trend, p_chop = (float(probs[-1, 0]), float(probs[-1, 1]), float(probs[-1, 2]))
        idx = int(np.argmax(probs[-1]))
        label = ("calm", "trending", "choppy")[idx]
        allow = p_chop < block_choppy_prob
        return RegimeState(label, p_calm, p_trend, p_chop, allow)
