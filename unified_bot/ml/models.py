"""Advanced ML Alpha models (Adam Logistic, GBDT Stumps, Neural MLP, Ensemble),
Meta-Labeling, and Threshold Optimization — pure NumPy BLAS-accelerated.
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from unified_bot.core.cache import Cache
from unified_bot.core.clock import Clock
from unified_bot.core.events import Bar, Direction
from unified_bot.framework.models import AlphaModel, Insight


def _prepare_xy(
    X: pd.DataFrame | np.ndarray,
    y: pd.Series | np.ndarray,
    sample_weight: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    if isinstance(X, pd.DataFrame):
        names = list(X.columns)
        x_mat = X.to_numpy(dtype=np.float64)
    else:
        x_mat = np.asarray(X, dtype=np.float64)
        names = [f"f_{i}" for i in range(x_mat.shape[1])]
    y_arr = np.asarray(y, dtype=np.float64)
    # Keep rows with valid target and at least half finite features; impute remaining warmup NaNs
    finite_frac = np.mean(np.isfinite(x_mat), axis=1)
    mask = np.isfinite(y_arr) & (finite_frac >= 0.5)
    if not np.any(mask):
        mask = np.isfinite(y_arr)
    x_clean = np.nan_to_num(x_mat[mask], nan=0.0, posinf=0.0, neginf=0.0)
    y_bin = (y_arr[mask] > 0).astype(np.float64)
    if sample_weight is not None:
        w_clean = np.asarray(sample_weight, dtype=np.float64)[mask]
        w_clean = w_clean / max(float(np.mean(w_clean)), 1e-12)
    else:
        w_clean = np.ones(len(y_bin), dtype=np.float64)
    return x_clean, y_bin, w_clean, names


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


class TabularAlphaModel:
    """Adam-optimized L2-regularized logistic model (or sklearn/LightGBM wrapper)."""

    def __init__(self, l2_reg: float = 1.0, lr: float = 0.03, epochs: int = 250, estimator: Any | None = None) -> None:
        self.l2_reg = l2_reg
        self.lr = lr
        self.epochs = epochs
        self.estimator = estimator
        self._weights: np.ndarray | None = None
        self._bias: float = 0.0
        self._mean: np.ndarray | None = None
        self._std: np.ndarray | None = None
        self.feature_names_: list[str] = []

    def fit(
        self,
        X: pd.DataFrame | np.ndarray,
        y: pd.Series | np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> TabularAlphaModel:
        x_mat, y_bin, sw, self.feature_names_ = _prepare_xy(X, y, sample_weight)
        self._mean = np.mean(x_mat, axis=0)
        sd = np.std(x_mat, axis=0)
        self._std = np.where(sd > 1e-12, sd, 1.0)
        x_norm = (x_mat - self._mean) / self._std

        if self.estimator is not None:
            try:
                self.estimator.fit(x_norm, y_bin, sample_weight=sw)
            except TypeError:
                self.estimator.fit(x_norm, y_bin)
            return self

        n_samples, n_features = x_norm.shape
        w = np.zeros(n_features, dtype=np.float64)
        b = 0.0
        m_w = np.zeros(n_features, dtype=np.float64)
        v_w = np.zeros(n_features, dtype=np.float64)
        m_b = v_b = 0.0
        beta1, beta2, eps = 0.9, 0.999, 1e-8

        for t in range(1, self.epochs + 1):
            preds = _sigmoid(x_norm @ w + b)
            err = (preds - y_bin) * sw
            gw = (x_norm.T @ err) / max(n_samples, 1) + (self.l2_reg / max(n_samples, 1)) * w
            gb = float(np.mean(err))

            m_w = beta1 * m_w + (1.0 - beta1) * gw
            v_w = beta2 * v_w + (1.0 - beta2) * (gw * gw)
            m_b = beta1 * m_b + (1.0 - beta1) * gb
            v_b = beta2 * v_b + (1.0 - beta2) * (gb * gb)

            mw_hat = m_w / (1.0 - beta1**t)
            vw_hat = v_w / (1.0 - beta2**t)
            mb_hat = m_b / (1.0 - beta1**t)
            vb_hat = v_b / (1.0 - beta2**t)

            w -= self.lr * mw_hat / (np.sqrt(vw_hat) + eps)
            b -= self.lr * mb_hat / (np.sqrt(vb_hat) + eps)

        self._weights = w
        self._bias = b
        return self

    def predict_proba(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        x_mat = X.to_numpy(dtype=np.float64) if isinstance(X, pd.DataFrame) else np.asarray(X, dtype=np.float64)
        if x_mat.ndim == 1:
            x_mat = x_mat[None, :]
        assert self._mean is not None and self._std is not None
        x_norm = np.nan_to_num((x_mat - self._mean) / self._std, nan=0.0, posinf=0.0, neginf=0.0)
        if self.estimator is not None:
            if hasattr(self.estimator, "predict_proba"):
                return np.asarray(self.estimator.predict_proba(x_norm)[:, 1], dtype=np.float64)
            return np.asarray(self.estimator.predict(x_norm), dtype=np.float64)
        assert self._weights is not None
        return _sigmoid(x_norm @ self._weights + self._bias)

    def predict_signal(self, X: pd.DataFrame | np.ndarray, long_thresh: float = 0.55, short_thresh: float = 0.45) -> np.ndarray:
        probs = self.predict_proba(X)
        return np.where(probs >= long_thresh, 1, np.where(probs <= short_thresh, -1, 0))

    def feature_importance(self) -> pd.Series:
        if self._weights is not None:
            return pd.Series(np.abs(self._weights), index=self.feature_names_).sort_values(ascending=False)
        if self.estimator is not None and hasattr(self.estimator, "feature_importances_"):
            return pd.Series(self.estimator.feature_importances_, index=self.feature_names_).sort_values(ascending=False)
        return pd.Series(dtype=float)

    def save(self, path: str | Path) -> None:
        Path(path).write_bytes(pickle.dumps(self))

    @classmethod
    def load(cls, path: str | Path) -> Any:
        return pickle.loads(Path(path).read_bytes())


class GradientBoostedStumps:
    """Fast vectorized pure-NumPy Gradient Boosted Decision Stumps (non-linear thresholds)."""

    def __init__(self, n_estimators: int = 80, learning_rate: float = 0.08, n_bins: int = 16, l2_reg: float = 2.0) -> None:
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.n_bins = n_bins
        self.l2_reg = l2_reg
        self._base_score = 0.0
        # list of (feat_idx, threshold, left_val, right_val, gain)
        self._stumps: list[tuple[int, float, float, float, float]] = []
        self.feature_names_: list[str] = []

    def fit(
        self,
        X: pd.DataFrame | np.ndarray,
        y: pd.Series | np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> GradientBoostedStumps:
        x_mat, y_bin, sw, self.feature_names_ = _prepare_xy(X, y, sample_weight)
        n_samples, n_features = x_mat.shape
        p0 = float(np.clip(np.average(y_bin, weights=sw), 1e-4, 1.0 - 1e-4))
        self._base_score = float(np.log(p0 / (1.0 - p0)))
        logits = np.full(n_samples, self._base_score, dtype=np.float64)
        self._stumps.clear()

        # Precompute quantile split candidates per feature for O(F * B * N) speed
        qs = np.linspace(0.05, 0.95, self.n_bins)
        candidates = [np.unique(np.quantile(x_mat[:, f], qs)) for f in range(n_features)]

        for _ in range(self.n_estimators):
            probs = _sigmoid(logits)
            g = (probs - y_bin) * sw
            h = np.maximum(probs * (1.0 - probs) * sw, 1e-6)
            g_tot = float(np.sum(g))
            h_tot = float(np.sum(h))

            best_gain = 0.0
            best_stump: tuple[int, float, float, float, float] | None = None

            for f in range(n_features):
                col = x_mat[:, f]
                for thr in candidates[f]:
                    left_mask = col <= thr
                    g_l = float(np.sum(g[left_mask]))
                    h_l = float(np.sum(h[left_mask]))
                    g_r = g_tot - g_l
                    h_r = h_tot - h_l
                    if h_l < 1e-4 or h_r < 1e-4:
                        continue
                    gain = 0.5 * (
                        (g_l * g_l) / (h_l + self.l2_reg)
                        + (g_r * g_r) / (h_r + self.l2_reg)
                        - (g_tot * g_tot) / (h_tot + self.l2_reg)
                    )
                    if gain > best_gain:
                        best_gain = gain
                        v_l = -g_l / (h_l + self.l2_reg)
                        v_r = -g_r / (h_r + self.l2_reg)
                        best_stump = (f, float(thr), v_l, v_r, gain)

            if best_stump is None:
                break
            f, thr, v_l, v_r, _ = best_stump
            step = np.where(x_mat[:, f] <= thr, v_l, v_r)
            logits += self.learning_rate * step
            self._stumps.append(best_stump)

        return self

    def predict_proba(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        x_mat = X.to_numpy(dtype=np.float64) if isinstance(X, pd.DataFrame) else np.asarray(X, dtype=np.float64)
        if x_mat.ndim == 1:
            x_mat = x_mat[None, :]
        x_mat = np.nan_to_num(x_mat, nan=0.0, posinf=0.0, neginf=0.0)
        logits = np.full(len(x_mat), self._base_score, dtype=np.float64)
        for f, thr, v_l, v_r, _ in self._stumps:
            logits += self.learning_rate * np.where(x_mat[:, f] <= thr, v_l, v_r)
        return _sigmoid(logits)

    def feature_importance(self) -> pd.Series:
        if not self.feature_names_:
            return pd.Series(dtype=float)
        imp = np.zeros(len(self.feature_names_), dtype=np.float64)
        for f, _, _, _, gain in self._stumps:
            imp[f] += gain
        tot = float(np.sum(imp))
        if tot > 0:
            imp /= tot
        return pd.Series(imp, index=self.feature_names_).sort_values(ascending=False)


class MLPAlphaModel:
    """2-layer SiLU Neural Network trained with Adam in pure NumPy."""

    def __init__(self, hidden_dim: int = 24, l2_reg: float = 0.05, lr: float = 0.015, epochs: int = 200, seed: int = 42) -> None:
        self.hidden_dim = hidden_dim
        self.l2_reg = l2_reg
        self.lr = lr
        self.epochs = epochs
        self.seed = seed
        self._mean: np.ndarray | None = None
        self._std: np.ndarray | None = None
        self._w1: np.ndarray | None = None
        self._b1: np.ndarray | None = None
        self._w2: np.ndarray | None = None
        self._b2: float = 0.0
        self.feature_names_: list[str] = []

    def fit(
        self,
        X: pd.DataFrame | np.ndarray,
        y: pd.Series | np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> MLPAlphaModel:
        x_mat, y_bin, sw, self.feature_names_ = _prepare_xy(X, y, sample_weight)
        self._mean = np.mean(x_mat, axis=0)
        sd = np.std(x_mat, axis=0)
        self._std = np.where(sd > 1e-12, sd, 1.0)
        x_norm = (x_mat - self._mean) / self._std

        n_samples, n_features = x_norm.shape
        rng = np.random.default_rng(self.seed)
        w1 = rng.normal(0.0, np.sqrt(2.0 / max(n_features, 1)), size=(n_features, self.hidden_dim))
        b1 = np.zeros(self.hidden_dim, dtype=np.float64)
        w2 = rng.normal(0.0, np.sqrt(1.0 / self.hidden_dim), size=self.hidden_dim)
        b2 = 0.0

        m = [np.zeros_like(w1), np.zeros_like(b1), np.zeros_like(w2), 0.0]
        v = [np.zeros_like(w1), np.zeros_like(b1), np.zeros_like(w2), 0.0]
        beta1, beta2, eps = 0.9, 0.999, 1e-8

        for t in range(1, self.epochs + 1):
            z1 = x_norm @ w1 + b1
            sig_z1 = _sigmoid(z1)
            h1 = z1 * sig_z1  # SiLU activation
            preds = _sigmoid(h1 @ w2 + b2)

            err = ((preds - y_bin) * sw) / max(n_samples, 1)
            gw2 = h1.T @ err + (self.l2_reg / max(n_samples, 1)) * w2
            gb2 = float(np.sum(err))

            dh1 = np.outer(err, w2)
            dsilu = sig_z1 + z1 * sig_z1 * (1.0 - sig_z1)
            dz1 = dh1 * dsilu
            gw1 = x_norm.T @ dz1 + (self.l2_reg / max(n_samples, 1)) * w1
            gb1 = np.sum(dz1, axis=0)

            grads = [gw1, gb1, gw2, gb2]
            params = [w1, b1, w2, b2]
            for idx in range(4):
                m[idx] = beta1 * m[idx] + (1.0 - beta1) * grads[idx]
                v[idx] = beta2 * v[idx] + (1.0 - beta2) * (grads[idx] * grads[idx])
                mh = m[idx] / (1.0 - beta1**t)
                vh = v[idx] / (1.0 - beta2**t)
                params[idx] = params[idx] - self.lr * mh / (np.sqrt(vh) + eps)
            w1, b1, w2, b2 = params[0], params[1], params[2], float(params[3])

        self._w1, self._b1, self._w2, self._b2 = w1, b1, w2, b2
        return self

    def predict_proba(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        x_mat = X.to_numpy(dtype=np.float64) if isinstance(X, pd.DataFrame) else np.asarray(X, dtype=np.float64)
        if x_mat.ndim == 1:
            x_mat = x_mat[None, :]
        assert self._mean is not None and self._std is not None
        assert self._w1 is not None and self._b1 is not None and self._w2 is not None
        x_norm = np.nan_to_num((x_mat - self._mean) / self._std, nan=0.0, posinf=0.0, neginf=0.0)
        z1 = x_norm @ self._w1 + self._b1
        h1 = z1 * _sigmoid(z1)
        return _sigmoid(h1 @ self._w2 + self._b2)

    def feature_importance(self) -> pd.Series:
        if self._w1 is None or not self.feature_names_:
            return pd.Series(dtype=float)
        imp = np.sum(np.abs(self._w1), axis=1)
        tot = float(np.sum(imp))
        if tot > 0:
            imp /= tot
        return pd.Series(imp, index=self.feature_names_).sort_values(ascending=False)


def _default_ensemble_models() -> list[Any]:
    models: list[Any] = [
        TabularAlphaModel(l2_reg=2.0, lr=0.03, epochs=250),
        GradientBoostedStumps(n_estimators=70, learning_rate=0.08, n_bins=16, l2_reg=2.0),
        MLPAlphaModel(hidden_dim=24, l2_reg=0.05, lr=0.015, epochs=200),
    ]
    try:
        from sklearn.ensemble import (
            ExtraTreesClassifier,
            HistGradientBoostingClassifier,
            RandomForestClassifier,
        )

        models.append(
            TabularAlphaModel(
                estimator=HistGradientBoostingClassifier(
                    max_iter=180,
                    max_depth=5,
                    learning_rate=0.04,
                    min_samples_leaf=30,
                    l2_regularization=3.0,
                    random_state=42,
                )
            )
        )
        models.append(
            TabularAlphaModel(
                estimator=RandomForestClassifier(
                    n_estimators=150,
                    max_depth=6,
                    min_samples_leaf=25,
                    random_state=42,
                    n_jobs=-1,
                )
            )
        )
        models.append(
            TabularAlphaModel(
                estimator=ExtraTreesClassifier(
                    n_estimators=150,
                    max_depth=6,
                    min_samples_leaf=25,
                    random_state=42,
                    n_jobs=-1,
                )
            )
        )
    except ImportError:
        pass
    try:
        from lightgbm import LGBMClassifier

        models.append(
            TabularAlphaModel(
                estimator=LGBMClassifier(
                    n_estimators=160,
                    max_depth=4,
                    num_leaves=15,
                    learning_rate=0.04,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    min_child_samples=40,
                    reg_lambda=5.0,
                    verbose=-1,
                    random_state=42,
                )
            )
        )
    except ImportError:
        pass
    try:
        from catboost import CatBoostClassifier  # type: ignore[import-not-found]

        models.append(
            TabularAlphaModel(
                estimator=CatBoostClassifier(
                    iterations=180,
                    depth=4,
                    learning_rate=0.04,
                    l2_leaf_reg=5.0,
                    verbose=0,
                    random_seed=42,
                )
            )
        )
    except ImportError:
        pass
    return models


class EnsembleAlphaModel:
    """Diverse hybrid ensemble: Linear (Adam) + GBDT Stumps + Neural MLP + sklearn HGB/RF."""

    def __init__(self, models: list[Any] | None = None) -> None:
        self.models = models or _default_ensemble_models()

    def fit(
        self,
        X: pd.DataFrame | np.ndarray,
        y: pd.Series | np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> EnsembleAlphaModel:
        for m in self.models:
            m.fit(X, y, sample_weight=sample_weight)
        return self

    def predict_proba(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        preds = [m.predict_proba(X) for m in self.models]
        return np.mean(np.vstack(preds), axis=0)

    def predict_with_uncertainty(self, X: pd.DataFrame | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (mean_prob, std_across_models) to detect model disagreement."""
        preds = np.vstack([m.predict_proba(X) for m in self.models])
        return np.mean(preds, axis=0), np.std(preds, axis=0)

    def feature_importance(self) -> pd.Series:
        imps = [m.feature_importance() for m in self.models if not m.feature_importance().empty]
        if not imps:
            return pd.Series(dtype=float)
        normed = [s / max(float(s.sum()), 1e-12) for s in imps]
        return pd.concat(normed, axis=1).mean(axis=1).sort_values(ascending=False)

    def save(self, path: str | Path) -> None:
        Path(path).write_bytes(pickle.dumps(self))

    @classmethod
    def load(cls, path: str | Path) -> Any:
        return pickle.loads(Path(path).read_bytes())


def optimize_confidence_threshold(
    oos_probs: pd.Series | np.ndarray,
    realized_returns: pd.Series | np.ndarray,
    candidates: tuple[float, ...] = (0.50, 0.52, 0.54, 0.56, 0.58, 0.60, 0.62),
) -> tuple[float, float]:
    """Select the confidence threshold maximizing out-of-sample risk-adjusted expectancy."""
    p = np.asarray(oos_probs, dtype=np.float64)
    r = np.asarray(realized_returns, dtype=np.float64)
    valid = np.isfinite(p) & np.isfinite(r)
    p, r = p[valid], r[valid]
    if len(p) < 10:
        return 0.55, 0.0

    best_thr = 0.55
    best_score = -np.inf
    for thr in candidates:
        long_mask = p >= thr
        short_mask = p <= (1.0 - thr)
        taken = np.where(long_mask, r, np.where(short_mask, -r, np.nan))
        taken = taken[np.isfinite(taken)]
        if len(taken) < 5:
            continue
        sd = float(np.std(taken, ddof=1))
        score = float(np.mean(taken) / sd * np.sqrt(len(taken))) if sd > 0 else float(np.mean(taken))
        if score > best_score:
            best_score = score
            best_thr = thr
    return best_thr, float(best_score if np.isfinite(best_score) else 0.0)


class MetaLabelingFilter:
    """Combines primary signal with ML confidence + ensemble agreement + volatility regime gate."""

    def __init__(
        self,
        model: Any,
        min_confidence: float = 0.58,
        max_scale: float = 1.0,
        max_disagreement: float = 0.35,
        min_atr_ratio: float = 0.55,
        max_atr_ratio: float = 2.50,
        max_candle_klen: float = 0.008,
        min_expected_r: float | None = 0.0,
    ) -> None:
        self.model = model
        self.min_confidence = min_confidence
        self.max_scale = max_scale
        self.max_disagreement = max_disagreement
        self.min_atr_ratio = min_atr_ratio
        self.max_atr_ratio = max_atr_ratio
        self.max_candle_klen = max_candle_klen
        self.min_expected_r = min_expected_r
        self.last_warning: str | None = None

    def filter_and_size(self, primary_side: int, features: pd.DataFrame | np.ndarray) -> tuple[int, float]:
        """Return ``(filtered_side, size_multiplier_0_to_max_scale)`` or ``(0, 0.0)`` with warning."""
        self.last_warning = None
        if primary_side == 0:
            self.last_warning = "NO_PRIMARY_SIGNAL: Tidak ada sinyal arah utama."
            return 0, 0.0

        # Anti-Chasing & Volatility Anomaly Gates
        if isinstance(features, pd.DataFrame):
            if "KLEN" in features.columns:
                klen = float(features["KLEN"].iloc[-1])
                if np.isfinite(klen) and klen > self.max_candle_klen:
                    self.last_warning = (
                        f"ANTI_CHASING: Candle ekstrem (KLEN={klen:.4f} > {self.max_candle_klen:.4f}), tahan BUY/SELL."
                    )
                    return 0, 0.0
            if "ATR_RATIO" in features.columns:
                atr_r = float(features["ATR_RATIO"].iloc[-1])
                if np.isfinite(atr_r) and (atr_r < self.min_atr_ratio or atr_r > self.max_atr_ratio):
                    self.last_warning = (
                        f"VOLATILITY_ANOMALY: ATR_RATIO={atr_r:.2f} di luar rentang aman [{self.min_atr_ratio:.2f}, {self.max_atr_ratio:.2f}], tahan BUY/SELL."
                    )
                    return 0, 0.0

        if hasattr(self.model, "predict_sides") and isinstance(features, pd.DataFrame):
            p_l, p_s, s_l, s_s = self.model.predict_sides(features)
            conf = float(p_l[-1] if primary_side > 0 else p_s[-1])
            opp_conf = float(p_s[-1] if primary_side > 0 else p_l[-1])
            disagreement = float(s_l[-1] if primary_side > 0 else s_s[-1])
            if disagreement > self.max_disagreement:
                self.last_warning = (
                    f"MODEL_DISAGREEMENT: Model ensemble tidak sepakat (std={disagreement:.3f} > {self.max_disagreement:.3f}), tahan BUY/SELL."
                )
                return 0, 0.0
            if opp_conf >= self.min_confidence:
                self.last_warning = (
                    f"CONFLICTING_SIGNALS: Sinyal berlawanan juga tinggi ({opp_conf:.1%}), tahan BUY/SELL."
                )
                return 0, 0.0
        elif hasattr(self.model, "predict_with_uncertainty"):
            mean_arr, std_arr = self.model.predict_with_uncertainty(features)
            prob = float(mean_arr[-1])
            disagreement = float(std_arr[-1])
            if disagreement > self.max_disagreement:
                self.last_warning = (
                    f"MODEL_DISAGREEMENT: Model ensemble tidak sepakat (std={disagreement:.3f} > {self.max_disagreement:.3f}), tahan BUY/SELL."
                )
                return 0, 0.0
            conf = prob if primary_side > 0 else (1.0 - prob)
        else:
            prob = float(self.model.predict_proba(features)[-1])
            conf = prob if primary_side > 0 else (1.0 - prob)

        if conf < self.min_confidence:
            self.last_warning = (
                f"LOW_CONFIDENCE: Keyakinan ML {conf:.1%} < batas minimal {self.min_confidence:.1%}, tahan BUY/SELL."
            )
            return 0, 0.0

        if self.min_expected_r is not None and hasattr(self.model, "predict_expected_r") and isinstance(features, pd.DataFrame):
            er_pair = self.model.predict_expected_r(features)
            if er_pair is not None:
                er_l, er_s = er_pair
                er = float(er_l[-1] if primary_side > 0 else er_s[-1])
                if np.isfinite(er) and er < self.min_expected_r:
                    self.last_warning = (
                        f"NEGATIVE_EXPECTED_R: Estimasi E[R]={er:+.3f}R < {self.min_expected_r:+.3f}R, tahan BUY/SELL."
                    )
                    return 0, 0.0

        # Edge-based sizing: scale grows over a fixed 0.15 probability range above the threshold,
        # independent of the label base rate (a 2R barrier has break-even near 33%, not 50%).
        edge_scale = (conf - self.min_confidence) / 0.15
        scale = min(self.max_scale, max(0.25 * self.max_scale, edge_scale * self.max_scale))
        return primary_side, scale

    def filter_auto(self, features: pd.DataFrame, min_edge_margin: float = 0.02) -> tuple[int, float]:
        """Auto-select strongest BUY/SELL side directly from calibrated DualSideEnsembleModel."""
        if not hasattr(self.model, "predict_sides"):
            return 0, 0.0
        p_l, p_s, _, _ = self.model.predict_sides(features)
        pl = float(p_l[-1])
        ps = float(p_s[-1])
        if self.min_confidence <= 0.0:
            self.last_warning = None
            return (1 if pl >= ps else -1), 1.0
        if abs(pl - ps) < min_edge_margin:
            self.last_warning = (
                f"NO_CLEAR_EDGE: Peluang BUY ({pl:.1%}) & SELL ({ps:.1%}) terlalu berimbang, tahan entry."
            )
            return 0, 0.0
        auto_side = 1 if pl > ps else -1
        return self.filter_and_size(auto_side, features)


class MLAlphaModel(AlphaModel):
    """Lean-compatible AlphaModel backed by any Tabular/Ensemble/MLP model."""

    def __init__(
        self,
        model: Any,
        feature_fn: Any,
        *,
        period_ns: int = 3_600_000_000_000,
        long_thresh: float = 0.55,
        short_thresh: float = 0.45,
    ) -> None:
        self.model = model
        self.feature_fn = feature_fn
        self.period_ns = period_ns
        self.long_thresh = long_thresh
        self.short_thresh = short_thresh

    def update(self, bars: dict[str, Bar], cache: Cache, clock: Clock) -> list[Insight]:
        insights: list[Insight] = []
        now = clock.timestamp_ns()
        for sym, bar in bars.items():
            hist = cache.bars(sym, bar.timeframe)
            if len(hist) < 30:
                continue
            df = pd.DataFrame(
                [{"Open": b.open, "High": b.high, "Low": b.low, "Close": b.close, "Volume": b.volume} for b in hist]
            )
            feats = self.feature_fn(df)
            if feats.empty:
                continue
            prob = float(self.model.predict_proba(feats.iloc[[-1]])[0])
            if prob >= self.long_thresh:
                insights.append(Insight(sym, Direction.UP, self.period_ns, now, confidence=prob, source_model="MLAlpha"))
            elif prob <= self.short_thresh:
                insights.append(Insight(sym, Direction.DOWN, self.period_ns, now, confidence=1.0 - prob, source_model="MLAlpha"))
        return insights


class PlattCalibrator:
    """Logistic Platt Scaling to calibrate raw ensemble probabilities to true win rates."""

    def __init__(self, lr: float = 0.05, epochs: int = 200) -> None:
        self.lr = lr
        self.epochs = epochs
        self.a: float = 1.0
        self.b: float = 0.0

    @staticmethod
    def _logit(p: np.ndarray) -> np.ndarray:
        clipped = np.clip(p, 1e-5, 1.0 - 1e-5)
        return np.log(clipped / (1.0 - clipped))

    def fit(self, probs: np.ndarray, y: np.ndarray) -> PlattCalibrator:
        p = np.asarray(probs, dtype=np.float64)
        t = (np.asarray(y, dtype=np.float64) > 0).astype(np.float64)
        mask = np.isfinite(p) & np.isfinite(t)
        if np.sum(mask) < 10:
            return self
        x = self._logit(p[mask])
        t = t[mask]
        a, b = 1.0, 0.0
        for _ in range(self.epochs):
            pred = _sigmoid(a * x + b)
            err = pred - t
            a -= self.lr * float(np.mean(err * x))
            b -= self.lr * float(np.mean(err))
        self.a, self.b = a, b
        return self

    def transform(self, probs: np.ndarray) -> np.ndarray:
        return _sigmoid(self.a * self._logit(np.asarray(probs, dtype=np.float64)) + self.b)


def select_top_features(
    X: pd.DataFrame,
    y: pd.Series | np.ndarray,
    *,
    min_abs_corr: float = 0.01,
    top_k: int | None = None,
) -> list[str]:
    """Prune zero-signal/noisy features based on absolute correlation with target."""
    y_s = pd.Series(np.asarray(y, dtype=np.float64), index=X.index)
    scores: dict[str, float] = {}
    for col in X.columns:
        c = X[col].corr(y_s)
        if np.isfinite(c) and abs(float(c)) >= min_abs_corr:
            scores[col] = abs(float(c))
    if not scores:
        return list(X.columns)
    ordered = sorted(scores.keys(), key=lambda k: scores[k], reverse=True)
    return ordered[:top_k] if top_k is not None else ordered


class HybridCalibrator:
    """Blends Logistic Platt Scaling with Isotonic Regression for sharp, calibrated probabilities."""

    def __init__(self) -> None:
        self.platt = PlattCalibrator()
        self._iso: Any | None = None

    def fit(self, probs: np.ndarray, y: np.ndarray) -> HybridCalibrator:
        p = np.asarray(probs, dtype=np.float64)
        t = (np.asarray(y, dtype=np.float64) > 0).astype(np.float64)
        mask = np.isfinite(p) & np.isfinite(t)
        self.platt.fit(p, t)
        if np.sum(mask) >= 200:
            try:
                from sklearn.isotonic import IsotonicRegression

                iso = IsotonicRegression(y_min=0.01, y_max=0.99, out_of_bounds="clip")
                iso.fit(p[mask], t[mask])
                self._iso = iso
            except ImportError:
                self._iso = None
        return self

    def transform(self, probs: np.ndarray) -> np.ndarray:
        p_arr = np.asarray(probs, dtype=np.float64)
        platt_p = self.platt.transform(p_arr)
        if self._iso is not None:
            iso_p = np.asarray(self._iso.transform(p_arr), dtype=np.float64)
            return 0.5 * platt_p + 0.5 * iso_p
        return platt_p


class ConformalPredictor:
    """Inductive Conformal Prediction wrapper for calibrated binary probabilities.

    Computes empirical nonconformity quantiles on OOS probabilities so live signals
    carry a distribution-free lower confidence bound ``p_lower``.
    """

    def __init__(self, alpha: float = 0.20) -> None:
        self.alpha = float(np.clip(alpha, 0.05, 0.45))
        self.q_hat: float = 0.50

    def fit(self, probs: np.ndarray, y: np.ndarray) -> ConformalPredictor:
        p = np.clip(np.asarray(probs, dtype=np.float64), 1e-4, 1.0 - 1e-4)
        yt = np.asarray(y, dtype=np.float64)
        valid = np.isfinite(p) & np.isfinite(yt)
        if valid.sum() < 25:
            return self
        pv, yv = p[valid], (yt[valid] > 0.5).astype(np.float64)
        # Nonconformity score: 1 - P(true_class)
        scores = np.where(yv > 0.5, 1.0 - pv, pv)
        n = len(scores)
        q_level = min(1.0, np.ceil((n + 1) * (1.0 - self.alpha)) / n)
        self.q_hat = float(np.quantile(scores, q_level))
        return self

    def predict_bounds(self, probs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(lower_bound, is_confident_positive)`` for calibrated probs."""
        p = np.clip(np.asarray(probs, dtype=np.float64), 1e-4, 1.0 - 1e-4)
        # Lower bound on P(y=1) consistent with conformal threshold q_hat
        lower = np.clip(p - max(0.0, self.q_hat - 0.5), 0.0, 1.0)
        is_pos = (1.0 - p) <= self.q_hat
        return lower, is_pos


class DualSideEnsembleModel:
    """Trains separate calibrated Ensembles for BUY and SELL Triple-Barrier targets."""

    def __init__(self, top_k_features: int | None = 36) -> None:
        self.top_k_features = top_k_features
        self.long_cols: list[str] = []
        self.short_cols: list[str] = []
        self.long_model = EnsembleAlphaModel()
        self.short_model = EnsembleAlphaModel()
        self.long_cal = HybridCalibrator()
        self.short_cal = HybridCalibrator()
        self.conformal_long = ConformalPredictor(alpha=0.20)
        self.conformal_short = ConformalPredictor(alpha=0.20)
        self.drift_monitor: Any | None = None
        self.hmm_regime: Any | None = None
        self.optimal_long_thr: float = 0.40
        self.optimal_short_thr: float = 0.40
        self.oos_stats: dict[str, float] = {}
        self.er_long_model: ExpectedRModel | None = None
        self.er_short_model: ExpectedRModel | None = None
        self.barrier_tp: float = 2.0
        self.barrier_sl: float = 1.0
        self.barrier_horizon: int = 12
        self.cross_refs: list[str] = []

    def fit(
        self,
        X: pd.DataFrame,
        label_long: pd.Series | np.ndarray,
        label_short: pd.Series | np.ndarray,
        *,
        sample_weight: np.ndarray | None = None,
        r_long: pd.Series | np.ndarray | None = None,
        r_short: pd.Series | np.ndarray | None = None,
        oof_probs_long: np.ndarray | None = None,
        oof_probs_short: np.ndarray | None = None,
        optimal_long_thr: float | None = None,
        optimal_short_thr: float | None = None,
        oos_stats: dict[str, float] | None = None,
        barrier_tp: float = 2.0,
        barrier_sl: float = 1.0,
        barrier_horizon: int = 12,
        cross_refs: list[str] | None = None,
    ) -> DualSideEnsembleModel:
        self.long_cols = select_top_features(X, label_long, top_k=self.top_k_features)
        self.short_cols = select_top_features(X, label_short, top_k=self.top_k_features)
        self.long_model.fit(X[self.long_cols], label_long, sample_weight=sample_weight)
        self.short_model.fit(X[self.short_cols], label_short, sample_weight=sample_weight)
        if r_long is not None and r_short is not None:
            self.er_long_model = ExpectedRModel().fit(X[self.long_cols], r_long, sample_weight=sample_weight)
            self.er_short_model = ExpectedRModel().fit(X[self.short_cols], r_short, sample_weight=sample_weight)
        if oof_probs_long is not None:
            ol = np.asarray(oof_probs_long, dtype=np.float64)
            yl = np.asarray(label_long)
            self.long_cal.fit(ol, yl)
            vl = np.isfinite(ol) & np.isfinite(yl)
            if vl.any():
                self.conformal_long.fit(self.long_cal.transform(ol[vl]), yl[vl])
        if oof_probs_short is not None:
            os_ = np.asarray(oof_probs_short, dtype=np.float64)
            ys = np.asarray(label_short)
            self.short_cal.fit(os_, ys)
            vs = np.isfinite(os_) & np.isfinite(ys)
            if vs.any():
                self.conformal_short.fit(self.short_cal.transform(os_[vs]), ys[vs])
        if optimal_long_thr is not None:
            self.optimal_long_thr = float(optimal_long_thr)
        if optimal_short_thr is not None:
            self.optimal_short_thr = float(optimal_short_thr)
        if oos_stats is not None:
            self.oos_stats = dict(oos_stats)
        self.barrier_tp = float(barrier_tp)
        self.barrier_sl = float(barrier_sl)
        self.barrier_horizon = int(barrier_horizon)
        self.cross_refs = list(cross_refs or [])
        # Fit online drift baseline & causal HMM regime filter on training features
        try:
            from unified_bot.ml.monitoring import FeatureDriftMonitor, OnlineHMMRegimeFilter

            union_cols = list(dict.fromkeys(self.long_cols[:8] + self.short_cols[:8]))
            self.drift_monitor = FeatureDriftMonitor(max_features=12).fit(X, feature_names=union_cols)
            self.hmm_regime = OnlineHMMRegimeFilter().fit(X)
        except Exception:
            pass
        return self

    def predict_expected_r(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray] | None:
        """Return ``(expected_r_long, expected_r_short)`` if the regression heads were trained."""
        if getattr(self, "er_long_model", None) is None or getattr(self, "er_short_model", None) is None:
            return None
        return self.er_long_model.predict(X.reindex(columns=self.long_cols, fill_value=0.0)), self.er_short_model.predict(
            X.reindex(columns=self.short_cols, fill_value=0.0)
        )

    def predict_sides(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(prob_long, prob_short, std_long, std_short)``."""
        p_l, s_l = self.long_model.predict_with_uncertainty(X.reindex(columns=self.long_cols, fill_value=0.0))
        p_s, s_s = self.short_model.predict_with_uncertainty(X.reindex(columns=self.short_cols, fill_value=0.0))
        return self.long_cal.transform(p_l), self.short_cal.transform(p_s), s_l, s_s

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        p_l, p_s, _, _ = self.predict_sides(X)
        denom = np.maximum(p_l + p_s, 1e-6)
        return p_l / denom

    def feature_importance(self) -> pd.Series:
        imp_l = self.long_model.feature_importance()
        imp_s = self.short_model.feature_importance()
        return pd.concat([imp_l, imp_s], axis=1).fillna(0.0).mean(axis=1).sort_values(ascending=False)

    def save(self, path: str | Path) -> None:
        Path(path).write_bytes(pickle.dumps(self))

    @classmethod
    def load(cls, path: str | Path) -> DualSideEnsembleModel:
        return pickle.loads(Path(path).read_bytes())


class ExpectedRModel:
    """Regression head: predicts the net R-multiple (profit in units of risk) of taking a trade now.

    Combines Qlib-inspired DoubleEnsemble (2-stage sample reweighting + feature pruning) across
    LightGBM Regressor (when available), HistGradientBoostingRegressor, and Ridge.
    """

    def __init__(self, r_clip: tuple[float, float] = (-1.5, 2.5), ridge_alpha: float = 200.0, seed: int = 42) -> None:
        self.r_clip = r_clip
        self.ridge_alpha = ridge_alpha
        self.seed = seed
        self.feature_names_: list[str] = []
        self._lo: np.ndarray | None = None
        self._hi: np.ndarray | None = None
        self._mu: np.ndarray | None = None
        self._sd: np.ndarray | None = None
        self._hgb: Any | None = None
        self._ridge: Any | None = None
        self._lgb: Any | None = None
        self._keep_idx: np.ndarray | None = None
        self._hgb2: Any | None = None

    def _prep(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        x = X.to_numpy(dtype=np.float64) if isinstance(X, pd.DataFrame) else np.asarray(X, dtype=np.float64)
        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        if self._lo is not None:
            x = np.clip(x, self._lo, self._hi)
        return x

    def fit(self, X: pd.DataFrame | np.ndarray, r: pd.Series | np.ndarray, sample_weight: np.ndarray | None = None) -> ExpectedRModel:
        from sklearn.ensemble import HistGradientBoostingRegressor
        from sklearn.linear_model import Ridge

        self.feature_names_ = list(X.columns) if isinstance(X, pd.DataFrame) else []
        y = np.clip(np.asarray(r, dtype=np.float64), *self.r_clip)
        x = self._prep(X)
        ok = np.isfinite(y)
        x, y = x[ok], y[ok]
        w = np.ones(len(y)) if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)[ok]
        self._lo, self._hi = np.percentile(x, 0.5, axis=0), np.percentile(x, 99.5, axis=0)
        x = np.clip(x, self._lo, self._hi)
        self._mu = x.mean(axis=0)
        sd = x.std(axis=0)
        self._sd = np.where(sd > 1e-12, sd, 1.0)
        xn = (x - self._mu) / self._sd
        self._hgb = HistGradientBoostingRegressor(
            max_iter=160, max_depth=3, learning_rate=0.04, min_samples_leaf=120, l2_regularization=10.0, random_state=self.seed
        ).fit(x, y, sample_weight=w)
        self._ridge = Ridge(alpha=self.ridge_alpha).fit(xn, y, sample_weight=w)
        try:
            from lightgbm import LGBMRegressor

            self._lgb = LGBMRegressor(
                n_estimators=160,
                max_depth=3,
                num_leaves=10,
                learning_rate=0.035,
                subsample=0.8,
                colsample_bytree=0.8,
                min_child_samples=80,
                reg_lambda=10.0,
                verbose=-1,
                random_state=self.seed,
            ).fit(x, y, sample_weight=w)
        except ImportError:
            self._lgb = None

        # Qlib DoubleEnsemble Round 2: sample reweighting on stage-1 residuals + feature pruning
        if len(y) >= 200 and x.shape[1] >= 5:
            p1 = self._predict_stage1(x, xn)
            abs_err = np.abs(y - p1)
            err_rank = pd.Series(abs_err).rank(pct=True).to_numpy()
            # Upweight mid-to-hard informative samples (0.75 .. 1.35) without exploding on noise
            sr_w = w * (0.75 + 0.60 * err_rank)
            sr_w = sr_w / max(float(np.mean(sr_w)), 1e-12)
            # Prune bottom 20% features with weakest correlation to stage-1 residual/target
            corr_scores = np.array([abs(float(np.corrcoef(xn[:, j], y)[0, 1])) if np.std(xn[:, j]) > 1e-12 else 0.0 for j in range(xn.shape[1])])
            corr_scores = np.nan_to_num(corr_scores, nan=0.0)
            k_keep = max(3, int(np.ceil(0.8 * x.shape[1])))
            self._keep_idx = np.argsort(corr_scores)[-k_keep:]
            self._hgb2 = HistGradientBoostingRegressor(
                max_iter=140, max_depth=3, learning_rate=0.035, min_samples_leaf=100, l2_regularization=12.0, random_state=self.seed + 1
            ).fit(x[:, self._keep_idx], y, sample_weight=sr_w)
        else:
            self._keep_idx = None
            self._hgb2 = None
        return self

    def _predict_stage1(self, x: np.ndarray, xn: np.ndarray) -> np.ndarray:
        if getattr(self, "_lgb", None) is not None:
            return 0.40 * self._lgb.predict(x) + 0.35 * self._hgb.predict(x) + 0.25 * self._ridge.predict(xn)
        return 0.55 * self._hgb.predict(x) + 0.45 * self._ridge.predict(xn)

    def predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        x = self._prep(X)
        xn = (x - self._mu) / self._sd
        p1 = self._predict_stage1(x, xn)
        if getattr(self, "_hgb2", None) is not None and getattr(self, "_keep_idx", None) is not None:
            p2 = self._hgb2.predict(x[:, self._keep_idx])
            return 0.65 * p1 + 0.35 * p2
        return p1
