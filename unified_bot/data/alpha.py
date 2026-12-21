"""Alpha158-style factor expressions & FinRL Mahalanobis turbulence index."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd


from unified_bot.indicators.batch import atr, bbands, ema, macd, rsi


class AlphaFeatureGenerator:
    """Generates Qlib Alpha158 + Volatility Regime + Session + Indicator features."""

    def __init__(self, windows: Sequence[int] = (5, 10, 20, 60)) -> None:
        self.windows = tuple(windows)

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute rich quantitative features on an OHLCV DataFrame."""
        o = (df["Open"] if "Open" in df.columns else df["open"]).astype(np.float64)
        h = (df["High"] if "High" in df.columns else df["high"]).astype(np.float64)
        l = (df["Low"] if "Low" in df.columns else df["low"]).astype(np.float64)
        c = (df["Close"] if "Close" in df.columns else df["close"]).astype(np.float64)
        v = (df["Volume"] if "Volume" in df.columns else df.get("volume", pd.Series(1.0, index=df.index))).astype(np.float64)

        eps = 1e-12
        rng = (h - l) + eps
        kup = (h - np.maximum(o, c)) / (o + eps)
        klow = (np.minimum(o, c) - l) / (o + eps)

        # Parkinson & Garman-Klass intrabar volatility estimators
        log_hl = np.log(np.maximum(h, eps) / np.maximum(l, eps))
        log_co = np.log(np.maximum(c, eps) / np.maximum(o, eps))
        gk_var = 0.5 * (log_hl**2) - (2.0 * np.log(2.0) - 1.0) * (log_co**2)

        feats: dict[str, pd.Series | np.ndarray] = {
            "KMID": (c - o) / (o + eps),
            "KLEN": (h - l) / (o + eps),
            "KUP": kup,
            "KLOW": klow,
            "WICK_IMB": kup - klow,
            "BODY_RATIO": (c - o).abs() / rng,
            "KSFT": (2 * c - h - l) / (o + eps),
            "KMID2": (c - o) / rng,
            "PARKINSON_VOL": np.sqrt(np.maximum(0.0, (log_hl**2) / (4.0 * np.log(2.0)))),
            "GK_VOL": np.sqrt(np.maximum(0.0, gk_var)),
        }

        # Technical indicator regime features
        rsi14 = pd.Series(rsi(c.to_numpy(), 14), index=df.index)
        _, _, macd_hist = macd(c.to_numpy(), 12, 26, 9)
        bb_u, bb_m, bb_l = bbands(c.to_numpy(), 20, 2.0, 2.0)
        atr_fast = pd.Series(atr(h.to_numpy(), l.to_numpy(), c.to_numpy(), 7), index=df.index)
        atr_slow = pd.Series(atr(h.to_numpy(), l.to_numpy(), c.to_numpy(), 28), index=df.index)
        ema12 = pd.Series(ema(c.to_numpy(), 12), index=df.index)
        ema26 = pd.Series(ema(c.to_numpy(), 26), index=df.index)

        feats["RSI_14"] = (rsi14 - 50.0) / 50.0
        feats["MACD_HIST_NORM"] = pd.Series(macd_hist, index=df.index) / (c + eps)
        feats["BB_PCT_B"] = (c - bb_l) / ((bb_u - bb_l) + eps)
        feats["BB_WIDTH"] = (bb_u - bb_l) / (bb_m + eps)
        feats["ATR_RATIO"] = atr_fast / (atr_slow + eps)
        feats["EMA_SPREAD"] = (ema12 - ema26) / (c + eps)

        # Market Regime & Trend Efficiency features (ADX, Choppiness, Kaufman Efficiency, Volume Flow)
        up_move = h.diff()
        down_move = -l.diff()
        plus_dm = pd.Series(np.where((up_move > down_move) & (up_move > 0), up_move, 0.0), index=df.index)
        minus_dm = pd.Series(np.where((down_move > up_move) & (down_move > 0), down_move, 0.0), index=df.index)
        tr = pd.concat([h - l, (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1).max(axis=1)
        tr_14 = tr.ewm(alpha=1.0 / 14.0, adjust=False).mean() + eps
        plus_di = 100.0 * plus_dm.ewm(alpha=1.0 / 14.0, adjust=False).mean() / tr_14
        minus_di = 100.0 * minus_dm.ewm(alpha=1.0 / 14.0, adjust=False).mean() / tr_14
        dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di + eps)
        adx_14 = dx.ewm(alpha=1.0 / 14.0, adjust=False).mean()
        feats["ADX_14"] = adx_14 / 100.0
        feats["DI_SPREAD"] = (plus_di - minus_di) / 100.0

        sum_tr_14 = tr.rolling(14).sum() + eps
        hl_range_14 = (h.rolling(14).max() - l.rolling(14).min()) + eps
        feats["CHOP_14"] = np.log10(np.maximum(sum_tr_14 / hl_range_14, 1.0)) / np.log10(14.0)

        abs_diff = c.diff().abs()
        for ew in (10, 20):
            net_chg = (c - c.shift(ew)).abs()
            sum_chg = abs_diff.rolling(ew).sum() + eps
            feats[f"EFFICIENCY_{ew}"] = net_chg / sum_chg

        tp = (h + l + c) / 3.0
        vwap_20 = (tp * v).rolling(20).sum() / (v.rolling(20).sum() + eps)
        feats["VWAP_DIST_20"] = (c - vwap_20) / (c + eps)
        obv = (np.sign(c.diff().fillna(0.0)) * v).cumsum()
        feats["OBV_SLOPE_10"] = (obv - obv.shift(10)) / (v.rolling(10).sum() + eps)
        feats["VOL_REGIME_PCT"] = atr_fast.rolling(60, min_periods=10).rank(pct=True)

        for w in self.windows:
            ma = c.rolling(w).mean()
            sd = c.rolling(w).std()
            rmax = h.rolling(w).max()
            rmin = l.rolling(w).min()
            vma = v.rolling(w).mean()
            vsd = v.rolling(w).std()

            feats[f"ROC_{w}"] = c.pct_change(w)
            feats[f"MA_{w}"] = ma / (c + eps)
            feats[f"STD_{w}"] = sd / (c + eps)
            feats[f"ZSCORE_{w}"] = (c - ma) / (sd + eps)
            feats[f"MAX_{w}"] = rmax / (c + eps)
            feats[f"MIN_{w}"] = rmin / (c + eps)
            feats[f"RSV_{w}"] = (c - rmin) / ((rmax - rmin) + eps)
            feats[f"VMA_{w}"] = vma / (v + eps)
            feats[f"VOL_Z_{w}"] = (v - vma) / (vsd + eps)

        # Cyclical session time-of-day features (captures London/NY/Asia sessions)
        if isinstance(df.index, pd.DatetimeIndex):
            hour = df.index.hour + df.index.minute / 60.0
            dow = df.index.day_of_week
            feats["HOUR_SIN"] = np.sin(2.0 * np.pi * hour / 24.0)
            feats["HOUR_COS"] = np.cos(2.0 * np.pi * hour / 24.0)
            feats["DOW_SIN"] = np.sin(2.0 * np.pi * dow / 5.0)
            feats["DOW_COS"] = np.cos(2.0 * np.pi * dow / 5.0)

        return pd.DataFrame(feats, index=df.index)


def _add_htf_features_legacy(df: pd.DataFrame, feats: pd.DataFrame, rule: str = "4h") -> pd.DataFrame:
    """Zero-lookahead Multi-Timeframe Fusion: adds HTF trend/RSI/ATR onto LTF features."""
    from unified_bot.data.handler import resample_ohlcv

    if not isinstance(df.index, pd.DatetimeIndex):
        return feats
    htf = resample_ohlcv(df, rule)
    h_h = htf["High"]
    h_l = htf["Low"]
    c = htf["Close"]
    eps = 1e-12
    htf_ema12 = pd.Series(ema(c.to_numpy(), 12), index=htf.index)
    htf_ema26 = pd.Series(ema(c.to_numpy(), 26), index=htf.index)
    htf_rsi14 = pd.Series(rsi(c.to_numpy(), 14), index=htf.index)
    htf_bb_u, _, htf_bb_l = bbands(c.to_numpy(), 20, 2.0, 2.0)

    up_m = h_h.diff()
    dn_m = -h_l.diff()
    p_dm = pd.Series(np.where((up_m > dn_m) & (up_m > 0), up_m, 0.0), index=htf.index)
    m_dm = pd.Series(np.where((dn_m > up_m) & (dn_m > 0), dn_m, 0.0), index=htf.index)
    htf_tr = pd.concat([h_h - h_l, (h_h - c.shift(1)).abs(), (h_l - c.shift(1)).abs()], axis=1).max(axis=1)
    tr_14 = htf_tr.ewm(alpha=1.0 / 14.0, adjust=False).mean() + eps
    p_di = 100.0 * p_dm.ewm(alpha=1.0 / 14.0, adjust=False).mean() / tr_14
    m_di = 100.0 * m_dm.ewm(alpha=1.0 / 14.0, adjust=False).mean() / tr_14
    htf_dx = 100.0 * (p_di - m_di).abs() / (p_di + m_di + eps)
    htf_adx = htf_dx.ewm(alpha=1.0 / 14.0, adjust=False).mean() / 100.0

    out = feats.copy()
    out[f"HTF_{rule}_TREND"] = ((htf_ema12 - htf_ema26) / (c + eps)).ffill().fillna(0.0)
    out[f"HTF_{rule}_RSI"] = ((htf_rsi14 - 50.0) / 50.0).ffill().fillna(0.0)
    out[f"HTF_{rule}_RET"] = c.pct_change().ffill().fillna(0.0)
    out[f"HTF_{rule}_ADX"] = htf_adx.ffill().fillna(0.0)
    out[f"HTF_{rule}_BB_PCT_B"] = ((c - htf_bb_l) / ((htf_bb_u - htf_bb_l) + eps)).ffill().fillna(0.5)
    return out


def add_intermarket_features(
    target_df: pd.DataFrame,
    feats: pd.DataFrame,
    ref_dfs: dict[str, pd.DataFrame],
    corr_window: int = 24,
) -> pd.DataFrame:
    """Add intermarket correlation & relative-strength features (e.g. EURUSD/USDJPY for XAUUSD)."""
    out = feats.copy()
    target_c = target_df["Close"] if "Close" in target_df.columns else target_df["close"]
    target_ret = target_c.pct_change()
    for name, rdf in ref_dfs.items():
        rc = (rdf["Close"] if "Close" in rdf.columns else rdf["close"]).reindex(target_df.index, method="ffill")
        r_ret = rc.pct_change()
        out[f"IM_{name}_ROC5"] = rc.pct_change(5)
        out[f"IM_{name}_CORR"] = target_ret.rolling(corr_window).corr(r_ret)
    return out


def calculate_turbulence(returns_df: pd.DataFrame, lookback: int = 252) -> pd.Series:
    """Rolling Mahalanobis distance turbulence index (from FinRL).

    Measures multi-asset correlation/volatility regime stress.
    """
    n_rows, n_assets = returns_df.shape
    vals = returns_df.to_numpy(dtype=np.float64)
    turb = np.zeros(n_rows, dtype=np.float64)
    if n_rows <= lookback or n_assets == 0:
        return pd.Series(turb, index=returns_df.index, name="turbulence")

    for i in range(lookback, n_rows):
        hist = vals[i - lookback : i]
        mu = np.nanmean(hist, axis=0)
        diff = vals[i] - mu
        cov = np.cov(hist, rowvar=False)
        if cov.ndim == 0:
            cov = np.array([[float(cov)]])
        cov_pinv = np.linalg.pinv(cov)
        t_val = float(diff @ cov_pinv @ diff.T)
        turb[i] = max(0.0, t_val)
    return pd.Series(turb, index=returns_df.index, name="turbulence")


def _spearman_corr(a: pd.Series, b: pd.Series) -> float:
    return float(a.rank().corr(b.rank()))


def evaluate_signal_ic(pred: pd.Series, label: pd.Series) -> dict[str, float]:
    """Compute Pearson IC, Spearman RankIC, and ICIR (from Qlib SigAnaRecord)."""
    aligned = pd.concat([pred.rename("pred"), label.rename("label")], axis=1).dropna()
    if len(aligned) < 3:
        return {"IC": np.nan, "RankIC": np.nan, "ICIR": np.nan, "RankICIR": np.nan}

    if isinstance(aligned.index, pd.MultiIndex):
        ic_by_dt = aligned.groupby(level=0).apply(lambda g: g["pred"].corr(g["label"]))
        ric_by_dt = aligned.groupby(level=0).apply(lambda g: _spearman_corr(g["pred"], g["label"]))
        ic_mean = float(ic_by_dt.mean())
        ric_mean = float(ric_by_dt.mean())
        ic_std = float(ic_by_dt.std())
        ric_std = float(ric_by_dt.std())
        return {
            "IC": ic_mean,
            "RankIC": ric_mean,
            "ICIR": ic_mean / ic_std if ic_std > 0 else np.nan,
            "RankICIR": ric_mean / ric_std if ric_std > 0 else np.nan,
        }

    ic = float(aligned["pred"].corr(aligned["label"]))
    ric = _spearman_corr(aligned["pred"], aligned["label"])
    return {"IC": ic, "RankIC": ric, "ICIR": np.nan, "RankICIR": np.nan}


def add_htf_features(df: pd.DataFrame, feats: pd.DataFrame, rule: str = "4h") -> pd.DataFrame:
    """Zero-lookahead higher-timeframe features computed on TRUE HTF bars.

    HTF candles are built with ``[t, t+rule)`` buckets and only become visible to a lower-timeframe row
    once they are fully closed (visible from ``t+rule`` onwards). Indicators (EMA trend, RSI, ADX, Bollinger %B,
    last-bar return) are computed on the genuine HTF series, then forward-filled onto the LTF index.
    (The previous version ran indicators on an already forward-filled series, which zeroed the trend
    feature and leaked/blanked the return feature.)
    """
    if not isinstance(df.index, pd.DatetimeIndex):
        return feats

    def col(name: str) -> pd.Series:
        return (df[name] if name in df.columns else df[name.lower()]).astype(np.float64)

    ohlc = pd.DataFrame({"Open": col("Open"), "High": col("High"), "Low": col("Low"), "Close": col("Close")})
    htf = ohlc.resample(rule, label="left", closed="left").agg(
        {"Open": "first", "High": "max", "Low": "min", "Close": "last"}
    ).dropna()
    if len(htf) < 3:
        return feats

    eps = 1e-12
    h, l, c = htf["High"], htf["Low"], htf["Close"]
    ema12 = pd.Series(ema(c.to_numpy(), 12), index=htf.index)
    ema26 = pd.Series(ema(c.to_numpy(), 26), index=htf.index)
    rsi14 = pd.Series(rsi(c.to_numpy(), 14), index=htf.index)
    bb_u, _, bb_l = bbands(c.to_numpy(), 20, 2.0, 2.0)

    up_m, dn_m = h.diff(), -l.diff()
    p_dm = pd.Series(np.where((up_m > dn_m) & (up_m > 0), up_m, 0.0), index=htf.index)
    m_dm = pd.Series(np.where((dn_m > up_m) & (dn_m > 0), dn_m, 0.0), index=htf.index)
    tr = pd.concat([h - l, (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1).max(axis=1)
    tr14 = tr.ewm(alpha=1.0 / 14.0, adjust=False).mean() + eps
    p_di = 100.0 * p_dm.ewm(alpha=1.0 / 14.0, adjust=False).mean() / tr14
    m_di = 100.0 * m_dm.ewm(alpha=1.0 / 14.0, adjust=False).mean() / tr14
    dx = 100.0 * (p_di - m_di).abs() / (p_di + m_di + eps)
    adx = dx.ewm(alpha=1.0 / 14.0, adjust=False).mean() / 100.0

    hf = pd.DataFrame(
        {
            f"HTF_{rule}_TREND": (ema12 - ema26) / (c + eps),
            f"HTF_{rule}_RSI": (rsi14 - 50.0) / 50.0,
            f"HTF_{rule}_RET": c.pct_change(),
            f"HTF_{rule}_ADX": adx,
            f"HTF_{rule}_BB_PCT_B": (c - bb_l) / ((bb_u - bb_l) + eps),
        },
        index=htf.index,
    )
    # visible only after the HTF bar has fully closed
    hf.index = hf.index + pd.Timedelta(rule)
    hf = hf[~hf.index.duplicated(keep="last")].sort_index()
    aligned = hf.reindex(df.index, method="ffill")

    out = feats.copy()
    for name in hf.columns:
        out[name] = aligned[name].replace([np.inf, -np.inf], np.nan).fillna(0.5 if name.endswith("BB_PCT_B") else 0.0)
    return out


def add_cross_asset_features(
    target_df: pd.DataFrame,
    feats: pd.DataFrame,
    refs: dict[str, pd.DataFrame],
    *,
    windows: Sequence[int] = (1, 4, 12),
    usd_sign: dict[str, float] | None = None,
) -> pd.DataFrame:
    """Cross-asset context (USD strength, relative value vs correlated pairs).

    ``refs`` are completed-bar OHLC frames of other markets on the same UTC clock. Every feature at row t only
    uses bars <= t of both markets (as-of forward fill), so there is no lookahead.
    ``usd_sign[name]`` = +1 if the instrument rises when USD strengthens (USDJPY), -1 if it falls (GBPUSD).
    """
    eps = 1e-12
    usd_sign = usd_sign or {"GBPUSD": -1.0, "USDJPY": 1.0, "GOLD": -1.0}
    tc = (target_df["Close"] if "Close" in target_df.columns else target_df["close"]).astype(np.float64)
    t_lr = np.log(tc).diff()
    out = feats.copy()
    usd_parts: list[pd.Series] = []
    for name, rdf in refs.items():
        rc = (rdf["Close"] if "Close" in rdf.columns else rdf["close"]).astype(np.float64)
        rc = rc[~rc.index.duplicated(keep="last")].sort_index().reindex(target_df.index, method="ffill")
        r_log = np.log(rc)
        r_lr = r_log.diff()
        for w in windows:
            out[f"X_{name}_RET{w}"] = r_log.diff(w)
        out[f"X_{name}_Z12"] = r_log.diff(12) / (r_lr.rolling(100).std() * np.sqrt(12.0) + eps)
        out[f"X_{name}_CORR48"] = t_lr.rolling(48).corr(r_lr)
        beta = t_lr.rolling(100).cov(r_lr) / (r_lr.rolling(100).var() + eps)
        out[f"X_{name}_RESID12"] = t_lr.rolling(12).sum() - beta * r_lr.rolling(12).sum()
        usd_parts.append(usd_sign.get(name, 0.0) * r_log.diff(12) / (r_lr.rolling(100).std() * np.sqrt(12.0) + eps))
    if usd_parts:
        usd = pd.concat(usd_parts, axis=1).mean(axis=1)
        out["X_USD_STRENGTH12"] = usd
        t_z = t_lr.rolling(12).sum() / (t_lr.rolling(100).std() * np.sqrt(12.0) + eps)
        out["X_EUR_VS_USD12"] = t_z + usd  # backward-compat name
        out["X_TARGET_VS_USD12"] = t_z + usd
        # Cross-pair dispersion (mean absolute z-score divergence across refs)
        out["X_USD_DISPERSION12"] = pd.concat(usd_parts, axis=1).std(axis=1).fillna(0.0)
    return out.replace([np.inf, -np.inf], np.nan)


def build_volume_bars(
    df: pd.DataFrame,
    bar_volume: float | None = None,
    *,
    target_bars: int | None = None,
) -> pd.DataFrame:
    """Aggregate time-based OHLCV bars into information-driven Volume/Tick Bars.

    Normalizes market activity across quiet Asian hours and active London/NY overlaps.
    """
    o = (df["Open"] if "Open" in df.columns else df["open"]).to_numpy(dtype=np.float64)
    h = (df["High"] if "High" in df.columns else df["high"]).to_numpy(dtype=np.float64)
    l = (df["Low"] if "Low" in df.columns else df["low"]).to_numpy(dtype=np.float64)
    c = (df["Close"] if "Close" in df.columns else df["close"]).to_numpy(dtype=np.float64)
    v = (
        (df["Volume"] if "Volume" in df.columns else df["volume"]).to_numpy(dtype=np.float64)
        if ("Volume" in df.columns or "volume" in df.columns)
        else np.ones(len(df), dtype=np.float64)
    )
    v = np.where(np.isfinite(v) & (v > 0), v, 1.0)
    if bar_volume is None:
        tb = target_bars or max(1, len(df) // 2)
        bar_volume = max(1.0, float(np.sum(v)) / tb)

    rows = []
    idx = []
    acc_v = 0.0
    b_o = b_h = b_l = b_c = 0.0
    in_bar = False
    for i in range(len(df)):
        if not in_bar:
            b_o, b_h, b_l, b_c = o[i], h[i], l[i], c[i]
            acc_v = v[i]
            in_bar = True
        else:
            b_h = max(b_h, h[i])
            b_l = min(b_l, l[i])
            b_c = c[i]
            acc_v += v[i]
        if acc_v >= bar_volume:
            rows.append((b_o, b_h, b_l, b_c, acc_v))
            idx.append(df.index[i])
            in_bar = False
    return pd.DataFrame(rows, columns=["Open", "High", "Low", "Close", "Volume"], index=pd.Index(idx, name=df.index.name))
