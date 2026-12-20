"""Vectorized batch indicators with optional TA-Lib C acceleration and pure-NumPy fallbacks."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from unified_bot.indicators.registry import IndicatorSpec, register_indicator

try:
    import talib as _talib  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - pure NumPy fallback
    _talib = None


def _as_1d(arr: Any) -> tuple[np.ndarray, pd.Index | None]:
    if isinstance(arr, pd.Series):
        return arr.to_numpy(dtype=np.float64, copy=False), arr.index
    return np.asarray(arr, dtype=np.float64), None


def _wrap(out: np.ndarray, index: pd.Index | None) -> Any:
    if index is not None:
        return pd.Series(out, index=index)
    return out


def sma(close: Any, timeperiod: int = 14) -> Any:
    """Simple Moving Average."""
    arr, idx = _as_1d(close)
    if _talib is not None:
        return _wrap(_talib.SMA(arr, timeperiod=timeperiod), idx)
    out = np.full_like(arr, np.nan, dtype=np.float64)
    if timeperiod <= 0 or len(arr) < timeperiod:
        return _wrap(out, idx)
    csum = np.cumsum(np.insert(arr, 0, 0.0))
    out[timeperiod - 1 :] = (csum[timeperiod:] - csum[:-timeperiod]) / timeperiod
    return _wrap(out, idx)


def ema(close: Any, timeperiod: int = 14) -> Any:
    """Exponential Moving Average (TA-Lib SMA-seeded convention)."""
    arr, idx = _as_1d(close)
    if _talib is not None:
        return _wrap(_talib.EMA(arr, timeperiod=timeperiod), idx)
    out = np.full_like(arr, np.nan, dtype=np.float64)
    if timeperiod <= 0 or len(arr) < timeperiod:
        return _wrap(out, idx)
    k = 2.0 / (timeperiod + 1.0)
    out[timeperiod - 1] = np.mean(arr[:timeperiod])
    for i in range(timeperiod, len(arr)):
        out[i] = arr[i] * k + out[i - 1] * (1.0 - k)
    return _wrap(out, idx)


def rsi(close: Any, timeperiod: int = 14) -> Any:
    """Relative Strength Index (Wilder's smoothing)."""
    arr, idx = _as_1d(close)
    if _talib is not None:
        return _wrap(_talib.RSI(arr, timeperiod=timeperiod), idx)
    out = np.full_like(arr, np.nan, dtype=np.float64)
    if timeperiod <= 0 or len(arr) <= timeperiod:
        return _wrap(out, idx)
    deltas = np.diff(arr)
    gains = np.where(deltas > 0, deltas, 0.0)
    losses = np.where(deltas < 0, -deltas, 0.0)
    avg_gain = np.mean(gains[:timeperiod])
    avg_loss = np.mean(losses[:timeperiod])

    def _rsi_val(g: float, l: float) -> float:
        if l == 0.0:
            return 100.0 if g > 0.0 else 50.0
        rs = g / l
        return 100.0 - (100.0 / (1.0 + rs))

    out[timeperiod] = _rsi_val(avg_gain, avg_loss)
    for i in range(timeperiod + 1, len(arr)):
        avg_gain = (avg_gain * (timeperiod - 1) + gains[i - 1]) / timeperiod
        avg_loss = (avg_loss * (timeperiod - 1) + losses[i - 1]) / timeperiod
        out[i] = _rsi_val(avg_gain, avg_loss)
    return _wrap(out, idx)


def macd(
    close: Any,
    fastperiod: int = 12,
    slowperiod: int = 26,
    signalperiod: int = 9,
) -> tuple[Any, Any, Any]:
    """Moving Average Convergence/Divergence -> (macd_line, signal_line, hist)."""
    arr, idx = _as_1d(close)
    if _talib is not None:
        m, s, h = _talib.MACD(arr, fastperiod, slowperiod, signalperiod)
        return _wrap(m, idx), _wrap(s, idx), _wrap(h, idx)
    fast = ema(arr, fastperiod)
    slow = ema(arr, slowperiod)
    macd_line = fast - slow
    signal_line = np.full_like(arr, np.nan, dtype=np.float64)
    valid_start = slowperiod - 1
    if len(arr) >= valid_start + signalperiod:
        sig_vals = ema(macd_line[valid_start:], signalperiod)
        signal_line[valid_start:] = sig_vals
    hist = macd_line - signal_line
    return _wrap(macd_line, idx), _wrap(signal_line, idx), _wrap(hist, idx)


def atr(high: Any, low: Any, close: Any, timeperiod: int = 14) -> Any:
    """Average True Range (Wilder's smoothing)."""
    h, idx = _as_1d(high)
    l, _ = _as_1d(low)
    c, _ = _as_1d(close)
    if _talib is not None:
        return _wrap(_talib.ATR(h, l, c, timeperiod=timeperiod), idx)
    out = np.full_like(c, np.nan, dtype=np.float64)
    if timeperiod <= 0 or len(c) <= timeperiod:
        return _wrap(out, idx)
    tr = np.empty(len(c), dtype=np.float64)
    tr[0] = h[0] - l[0]
    prev_c = c[:-1]
    tr[1:] = np.maximum(
        h[1:] - l[1:],
        np.maximum(np.abs(h[1:] - prev_c), np.abs(l[1:] - prev_c)),
    )
    out[timeperiod] = np.mean(tr[1 : timeperiod + 1])
    for i in range(timeperiod + 1, len(c)):
        out[i] = (out[i - 1] * (timeperiod - 1) + tr[i]) / timeperiod
    return _wrap(out, idx)


def bbands(
    close: Any,
    timeperiod: int = 20,
    nbdevup: float = 2.0,
    nbdevdn: float = 2.0,
) -> tuple[Any, Any, Any]:
    """Bollinger Bands -> (upper, middle, lower)."""
    arr, idx = _as_1d(close)
    if _talib is not None:
        u, m, l = _talib.BBANDS(arr, timeperiod=timeperiod, nbdevup=nbdevup, nbdevdn=nbdevdn)
        return _wrap(u, idx), _wrap(m, idx), _wrap(l, idx)
    mid = sma(arr, timeperiod)
    std = pd.Series(arr).rolling(timeperiod).std(ddof=0).to_numpy(dtype=np.float64)
    upper = mid + nbdevup * std
    lower = mid - nbdevdn * std
    return _wrap(upper, idx), _wrap(mid, idx), _wrap(lower, idx)


def adx(high: Any, low: Any, close: Any, timeperiod: int = 14) -> Any:
    """Average Directional Movement Index."""
    h, idx = _as_1d(high)
    l, _ = _as_1d(low)
    c, _ = _as_1d(close)
    if _talib is not None:
        return _wrap(_talib.ADX(h, l, c, timeperiod=timeperiod), idx)
    out = np.full_like(c, np.nan, dtype=np.float64)
    n = len(c)
    if n < 2 * timeperiod:
        return _wrap(out, idx)
    up_move = np.diff(h)
    down_move = -np.diff(l)
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)
    tr = np.maximum(
        h[1:] - l[1:],
        np.maximum(np.abs(h[1:] - c[:-1]), np.abs(l[1:] - c[:-1])),
    )
    atr_s = np.sum(tr[:timeperiod])
    pdm_s = np.sum(plus_dm[:timeperiod])
    mdm_s = np.sum(minus_dm[:timeperiod])
    dx = np.full(n - 1, np.nan, dtype=np.float64)
    for i in range(timeperiod - 1, n - 1):
        if i > timeperiod - 1:
            atr_s = atr_s - (atr_s / timeperiod) + tr[i]
            pdm_s = pdm_s - (pdm_s / timeperiod) + plus_dm[i]
            mdm_s = mdm_s - (mdm_s / timeperiod) + minus_dm[i]
        pdi = 100.0 * pdm_s / atr_s if atr_s > 0 else 0.0
        mdi = 100.0 * mdm_s / atr_s if atr_s > 0 else 0.0
        denom = pdi + mdi
        dx[i] = 100.0 * abs(pdi - mdi) / denom if denom > 0 else 0.0
    start_dx = 2 * timeperiod - 2
    if start_dx < len(dx):
        adx_val = np.mean(dx[timeperiod - 1 : start_dx + 1])
        out[start_dx + 1] = adx_val
        for i in range(start_dx + 1, len(dx)):
            adx_val = (adx_val * (timeperiod - 1) + dx[i]) / timeperiod
            out[i + 1] = adx_val
    return _wrap(out, idx)


def stoch(
    high: Any,
    low: Any,
    close: Any,
    fastk_period: int = 14,
    slowk_period: int = 3,
    slowd_period: int = 3,
) -> tuple[Any, Any]:
    """Stochastic Oscillator -> (slowk, slowd)."""
    h, idx = _as_1d(high)
    l, _ = _as_1d(low)
    c, _ = _as_1d(close)
    if _talib is not None:
        sk, sd = _talib.STOCH(
            h, l, c,
            fastk_period=fastk_period,
            slowk_period=slowk_period,
            slowd_period=slowd_period,
        )
        return _wrap(sk, idx), _wrap(sd, idx)
    fastk = np.full_like(c, np.nan, dtype=np.float64)
    n = len(c)
    if n >= fastk_period and fastk_period > 0:
        win_h = np.lib.stride_tricks.sliding_window_view(h, fastk_period)
        win_l = np.lib.stride_tricks.sliding_window_view(l, fastk_period)
        hh = np.max(win_h, axis=1)
        ll = np.min(win_l, axis=1)
        denom = hh - ll
        c_slice = c[fastk_period - 1 :]
        fastk[fastk_period - 1 :] = np.where(denom != 0.0, 100.0 * (c_slice - ll) / denom, 50.0)
    slowk = pd.Series(fastk).rolling(slowk_period).mean().to_numpy()
    slowd = pd.Series(slowk).rolling(slowd_period).mean().to_numpy()
    return _wrap(slowk, idx), _wrap(slowd, idx)


def roc(close: Any, timeperiod: int = 10) -> Any:
    """Rate of Change (%)."""
    arr, idx = _as_1d(close)
    if _talib is not None:
        return _wrap(_talib.ROC(arr, timeperiod=timeperiod), idx)
    out = np.full_like(arr, np.nan, dtype=np.float64)
    if timeperiod > 0 and len(arr) > timeperiod:
        prev = arr[:-timeperiod]
        out[timeperiod:] = np.where(prev != 0.0, (arr[timeperiod:] - prev) / prev * 100.0, np.nan)
    return _wrap(out, idx)


def obv(close: Any, volume: Any) -> Any:
    """On-Balance Volume."""
    c, idx = _as_1d(close)
    v, _ = _as_1d(volume)
    if _talib is not None:
        return _wrap(_talib.OBV(c, v), idx)
    out = np.zeros_like(c, dtype=np.float64)
    if len(c) == 0:
        return _wrap(out, idx)
    out[0] = v[0]
    diff = np.diff(c)
    signed_v = np.where(diff > 0, v[1:], np.where(diff < 0, -v[1:], 0.0))
    out[1:] = v[0] + np.cumsum(signed_v)
    return _wrap(out, idx)


# Register all indicators with TA-Lib-style metadata
register_indicator(IndicatorSpec("SMA", "Overlap Studies", sma, ("close",), {"timeperiod": 14}, overlay=True))
register_indicator(IndicatorSpec("EMA", "Overlap Studies", ema, ("close",), {"timeperiod": 14}, overlay=True))
register_indicator(IndicatorSpec("BBANDS", "Overlap Studies", bbands, ("close",), {"timeperiod": 20, "nbdevup": 2.0, "nbdevdn": 2.0}, ("upperband", "middleband", "lowerband"), overlay=True))
register_indicator(IndicatorSpec("RSI", "Momentum Indicators", rsi, ("close",), {"timeperiod": 14}))
register_indicator(IndicatorSpec("MACD", "Momentum Indicators", macd, ("close",), {"fastperiod": 12, "slowperiod": 26, "signalperiod": 9}, ("macd", "macdsignal", "macdhist")))
register_indicator(IndicatorSpec("ADX", "Momentum Indicators", adx, ("high", "low", "close"), {"timeperiod": 14}))
register_indicator(IndicatorSpec("STOCH", "Momentum Indicators", stoch, ("high", "low", "close"), {"fastk_period": 14, "slowk_period": 3, "slowd_period": 3}, ("slowk", "slowd")))
register_indicator(IndicatorSpec("ROC", "Momentum Indicators", roc, ("close",), {"timeperiod": 10}))
register_indicator(IndicatorSpec("ATR", "Volatility Indicators", atr, ("high", "low", "close"), {"timeperiod": 14}))
register_indicator(IndicatorSpec("OBV", "Volume Indicators", obv, ("close", "volume"), {}))
