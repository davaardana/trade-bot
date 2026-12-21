"""Vectorized Volatility-scaled Triple-Barrier Labeling & Purged Walk-Forward CV."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

import numpy as np
import pandas as pd

from unified_bot.indicators.batch import atr


@dataclass(frozen=True, slots=True)
class TripleBarrierConfig:
    """Configuration for ATR-scaled Triple-Barrier labeling."""

    tp_atr_mult: float = 2.0
    sl_atr_mult: float = 1.0
    max_holding_bars: int = 12
    atr_period: int = 14
    min_return_pct: float = 0.0
    cost_pct: float = 0.0


class TripleBarrierLabeler:
    """Vectorized SL/TP/Time-barrier labeler (+1, -1, 0) using NumPy matrix slicing."""

    def __init__(self, config: TripleBarrierConfig | None = None) -> None:
        self.config = config or TripleBarrierConfig()

    def label(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return DataFrame with ``label`` (+1/-1/0), ``barrier_return``, and ``holding_bars``."""
        h = (df["High"] if "High" in df.columns else df["high"]).to_numpy(dtype=np.float64)
        l = (df["Low"] if "Low" in df.columns else df["low"]).to_numpy(dtype=np.float64)
        c = (df["Close"] if "Close" in df.columns else df["close"]).to_numpy(dtype=np.float64)

        vol = np.asarray(atr(h, l, c, timeperiod=self.config.atr_period), dtype=np.float64)
        n = len(c)
        horizon = self.config.max_holding_bars
        labels = np.zeros(n, dtype=np.int8)
        returns = np.zeros(n, dtype=np.float64)
        holds = np.zeros(n, dtype=np.int32)

        if n < 2 or horizon < 1:
            return pd.DataFrame({"label": labels, "barrier_return": returns, "holding_bars": holds}, index=df.index)

        # Pad future horizon so every bar i can slice [i+1 : i+1+horizon] vectorized
        h_pad = np.pad(h, (0, horizon), mode="edge")
        l_pad = np.pad(l, (0, horizon), mode="edge")
        c_pad = np.pad(c, (0, horizon), mode="edge")

        fut_h = np.lib.stride_tricks.sliding_window_view(h_pad[1:], horizon)[:n]
        fut_l = np.lib.stride_tricks.sliding_window_view(l_pad[1:], horizon)[:n]
        end_c = c_pad[horizon : horizon + n]

        upper = (c + self.config.tp_atr_mult * vol)[:, None]
        lower = (c - self.config.sl_atr_mult * vol)[:, None]

        valid = np.isfinite(vol) & (vol > 0) & (c > 0)
        valid[-1] = False

        hit_sl_mat = fut_l <= lower
        hit_tp_mat = fut_h >= upper

        any_sl = np.any(hit_sl_mat, axis=1)
        any_tp = np.any(hit_tp_mat, axis=1)
        first_sl = np.where(any_sl, np.argmax(hit_sl_mat, axis=1), horizon)
        first_tp = np.where(any_tp, np.argmax(hit_tp_mat, axis=1), horizon)

        # Pessimistic tie-break: SL wins if first_sl <= first_tp
        sl_wins = valid & any_sl & (first_sl <= first_tp)
        tp_wins = valid & any_tp & (first_tp < first_sl)
        time_exp = valid & (~sl_wins) & (~tp_wins)

        labels[sl_wins] = -1
        labels[tp_wins] = 1
        exit_p = np.where(sl_wins, lower[:, 0], np.where(tp_wins, upper[:, 0], end_c))
        returns = np.where(valid, (exit_p - c) / c, 0.0)

        if self.config.min_return_pct > 0:
            labels[time_exp & (returns >= self.config.min_return_pct)] = 1
            labels[time_exp & (returns <= -self.config.min_return_pct)] = -1

        raw_holds = np.where(sl_wins, first_sl + 1, np.where(tp_wins, first_tp + 1, horizon))
        max_avail = np.arange(n - 1, -1, -1)
        holds = np.where(valid, np.minimum(raw_holds, max_avail), 0).astype(np.int32)

        return pd.DataFrame(
            {"label": labels, "barrier_return": returns, "holding_bars": holds},
            index=df.index,
        )


class PurgedWalkForwardCV:
    """Walk-forward CV with purge + embargo gap to prevent overlapping-label and autocorrelation leakage."""

    def __init__(
        self,
        n_splits: int = 5,
        purge_bars: int = 12,
        min_train_bars: int = 100,
        embargo_bars: int = 0,
    ) -> None:
        if n_splits < 2:
            raise ValueError("n_splits must be >= 2")
        self.n_splits = n_splits
        self.purge_bars = purge_bars
        self.embargo_bars = max(0, int(embargo_bars))
        self.min_train_bars = min_train_bars

    def split(self, n_samples: int) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        gap = self.purge_bars + self.embargo_bars
        usable = n_samples - self.min_train_bars - gap
        if usable < self.n_splits:
            raise ValueError("Not enough samples for PurgedWalkForwardCV")
        fold_size = usable // self.n_splits
        for k in range(self.n_splits):
            train_end = self.min_train_bars + k * fold_size
            test_start = train_end + gap
            test_end = min(n_samples, test_start + fold_size) if k < self.n_splits - 1 else n_samples
            if test_start >= test_end:
                continue
            yield np.arange(0, train_end), np.arange(test_start, test_end)


def _label_one_side(
    h: np.ndarray,
    l: np.ndarray,
    c: np.ndarray,
    vol: np.ndarray,
    tp_mult: float,
    sl_mult: float,
    horizon: int,
    *,
    is_long: bool,
    cost_pct: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    n = len(c)
    h_pad = np.pad(h, (0, horizon), mode="edge")
    l_pad = np.pad(l, (0, horizon), mode="edge")
    c_pad = np.pad(c, (0, horizon), mode="edge")

    fut_h = np.lib.stride_tricks.sliding_window_view(h_pad[1:], horizon)[:n]
    fut_l = np.lib.stride_tricks.sliding_window_view(l_pad[1:], horizon)[:n]
    end_c = c_pad[horizon : horizon + n]

    valid = np.isfinite(vol) & (vol > 0) & (c > 0)
    valid[-1] = False

    if is_long:
        tp_lvl = (c + tp_mult * vol)[:, None]
        sl_lvl = (c - sl_mult * vol)[:, None]
        hit_tp = fut_h >= tp_lvl
        hit_sl = fut_l <= sl_lvl
    else:
        tp_lvl = (c - tp_mult * vol)[:, None]
        sl_lvl = (c + sl_mult * vol)[:, None]
        hit_tp = fut_l <= tp_lvl
        hit_sl = fut_h >= sl_lvl

    any_tp = np.any(hit_tp, axis=1)
    any_sl = np.any(hit_sl, axis=1)
    first_tp = np.where(any_tp, np.argmax(hit_tp, axis=1), horizon)
    first_sl = np.where(any_sl, np.argmax(hit_sl, axis=1), horizon)

    tp_wins = valid & any_tp & (first_tp < first_sl)
    sl_wins = valid & any_sl & (first_sl <= first_tp)
    exit_p = np.where(tp_wins, tp_lvl[:, 0], np.where(sl_wins, sl_lvl[:, 0], end_c))
    sign = 1.0 if is_long else -1.0
    rets = np.where(valid, sign * (exit_p - c) / c - cost_pct, 0.0)
    labels = tp_wins.astype(np.int8)
    return labels, rets


def compute_time_decay_weights(n_samples: int, half_life_frac: float = 0.35, min_weight: float = 0.20) -> np.ndarray:
    """Exponential time-decay sample weights prioritizing recent market regimes."""
    if n_samples <= 0:
        return np.ones(0, dtype=np.float64)
    half_life = max(1.0, half_life_frac * n_samples)
    age = np.arange(n_samples - 1, -1, -1, dtype=np.float64)
    w = np.exp(-np.log(2.0) * age / half_life)
    w = np.maximum(w, min_weight)
    return w / max(float(np.mean(w)), 1e-12)


def compute_sample_uniqueness_weights(
    n_samples: int,
    horizon_bars: int = 12,
    *,
    half_life_frac: float | None = 0.45,
    min_weight: float = 0.20,
) -> np.ndarray:
    """López de Prado average uniqueness weighting combined with optional time-decay.

    Downweights overlapping triple-barrier labels (and boundary effects) so correlated
    adjacent bars are not double-counted during model training.
    """
    if n_samples <= 0:
        return np.ones(0, dtype=np.float64)
    h = max(1, int(horizon_bars))
    # Concurrency count c[t]: number of active intervals [i, i+h) covering bar t
    starts = np.ones(n_samples, dtype=np.float64)
    diff = np.zeros(n_samples + h + 1, dtype=np.float64)
    diff[:n_samples] += starts
    diff[h : h + n_samples] -= starts
    conc = np.maximum(np.cumsum(diff)[:n_samples], 1.0)
    inv_c = 1.0 / conc
    # Rolling mean of inv_c over [i, i+h)
    cs = np.concatenate(([0.0], np.cumsum(inv_c)))
    ends = np.minimum(np.arange(n_samples) + h, n_samples)
    lens = np.maximum(ends - np.arange(n_samples), 1)
    uniq = (cs[ends] - cs[:n_samples]) / lens
    if half_life_frac is not None:
        w = uniq * compute_time_decay_weights(n_samples, half_life_frac=half_life_frac, min_weight=min_weight)
    else:
        w = uniq
    return w / max(float(np.mean(w)), 1e-12)


def label_dual_side(df: pd.DataFrame, config: TripleBarrierConfig | None = None) -> pd.DataFrame:
    """Symmetric Dual-Side Triple-Barrier labels for BUY (``label_long``) and SELL (``label_short``)."""
    cfg = config or TripleBarrierConfig()
    h = (df["High"] if "High" in df.columns else df["high"]).to_numpy(dtype=np.float64)
    l = (df["Low"] if "Low" in df.columns else df["low"]).to_numpy(dtype=np.float64)
    c = (df["Close"] if "Close" in df.columns else df["close"]).to_numpy(dtype=np.float64)
    vol = np.asarray(atr(h, l, c, timeperiod=cfg.atr_period), dtype=np.float64)

    lbl_l, ret_l = _label_one_side(
        h, l, c, vol, cfg.tp_atr_mult, cfg.sl_atr_mult, cfg.max_holding_bars, is_long=True, cost_pct=cfg.cost_pct
    )
    lbl_s, ret_s = _label_one_side(
        h, l, c, vol, cfg.tp_atr_mult, cfg.sl_atr_mult, cfg.max_holding_bars, is_long=False, cost_pct=cfg.cost_pct
    )
    return pd.DataFrame(
        {"label_long": lbl_l, "label_short": lbl_s, "return_long": ret_l, "return_short": ret_s},
        index=df.index,
    )
