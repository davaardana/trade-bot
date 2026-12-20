"""Strict out-of-sample walk-forward evaluation (expanding window, purged, with baselines).

Every prediction is made by a model trained ONLY on data strictly before the test window.
Trades are scored with the same triple-barrier outcome used for labels, in R-multiples
(+tp/sl on a win, -1 on a loss, time-exit scaled otherwise), net of an estimated cost.
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from unified_bot.data import AlphaFeatureGenerator, add_htf_features, add_intermarket_features
from unified_bot.indicators import atr, ema, rsi
from unified_bot.ml import EnsembleAlphaModel, TripleBarrierConfig, compute_time_decay_weights, label_dual_side


def load(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    dt = pd.to_datetime(df["Datetime"], utc=True).dt.tz_localize(None)
    out = df[["Open", "High", "Low", "Close", "Volume"]].copy()
    out.index = pd.DatetimeIndex(dt, name="Datetime")
    out = out[~out.index.duplicated(keep="last")].sort_index()
    return out.dropna(subset=["Open", "High", "Low", "Close"])


def to_r(ret_pct: np.ndarray, close: np.ndarray, atr_v: np.ndarray, sl_mult: float, cost_pct: float) -> np.ndarray:
    risk_pct = sl_mult * atr_v / close
    with np.errstate(divide="ignore", invalid="ignore"):
        return (ret_pct - cost_pct) / risk_pct


def simulate(
    p_long: np.ndarray,
    p_short: np.ndarray,
    r_long: np.ndarray,
    r_short: np.ndarray,
    thr: float,
    lockout: int,
    *,
    require_no_conflict: bool = True,
) -> np.ndarray:
    """Take at most one trade at a time; return per-trade R."""
    taken: list[float] = []
    i, n = 0, len(p_long)
    while i < n:
        go_long = p_long[i] >= thr and (not require_no_conflict or p_short[i] < thr)
        go_short = p_short[i] >= thr and (not require_no_conflict or p_long[i] < thr)
        if go_long and go_short:
            go_long, go_short = p_long[i] >= p_short[i], p_short[i] > p_long[i]
        if go_long and np.isfinite(r_long[i]):
            taken.append(r_long[i]); i += lockout; continue
        if go_short and np.isfinite(r_short[i]):
            taken.append(r_short[i]); i += lockout; continue
        i += 1
    return np.asarray(taken, dtype=float)


def summarize(r: np.ndarray) -> dict[str, float]:
    if len(r) == 0:
        return {"n": 0, "win%": np.nan, "avgR": np.nan, "PF": np.nan, "totR": 0.0, "t": np.nan}
    wins, losses = r[r > 0], r[r < 0]
    pf = wins.sum() / abs(losses.sum()) if len(losses) and losses.sum() != 0 else np.inf
    sd = r.std(ddof=1) if len(r) > 1 else np.nan
    t = r.mean() / (sd / np.sqrt(len(r))) if sd and np.isfinite(sd) and sd > 0 else np.nan
    return {"n": len(r), "win%": 100 * (r > 0).mean(), "avgR": r.mean(), "PF": pf, "totR": r.sum(), "t": t}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--min-train", type=int, default=5000)
    ap.add_argument("--test-len", type=int, default=1400)
    ap.add_argument("--purge", type=int, default=12)
    ap.add_argument("--tp", type=float, default=2.0)
    ap.add_argument("--sl", type=float, default=1.0)
    ap.add_argument("--horizon", type=int, default=12)
    ap.add_argument("--cost-pct", type=float, default=0.0001)
    ap.add_argument("--htf-rule", default="4h")
    ap.add_argument("--intermarket", nargs="*", default=[], help="Optional intermarket CSV paths (e.g. GBPUSD_YF_H1.csv USDJPY_YF_H1.csv)")
    args = ap.parse_args()

    df = load(args.csv)
    print(f"Data: {len(df)} bars  {df.index[0]} -> {df.index[-1]}")
    feats = AlphaFeatureGenerator(windows=(5, 10, 20, 40)).transform(df)
    for rule in [r.strip() for r in args.htf_rule.split(",") if r.strip()]:
        feats = add_htf_features(df, feats, rule=rule)
    if args.intermarket:
        from pathlib import Path
        refs = {Path(p).stem.split("_")[0]: load(p) for p in args.intermarket}
        feats = add_intermarket_features(df, feats, refs)
        print(f"Added intermarket features from: {list(refs.keys())} -> total {feats.shape[1]} features")
    cfg = TripleBarrierConfig(tp_atr_mult=args.tp, sl_atr_mult=args.sl, max_holding_bars=args.horizon)
    lab = label_dual_side(df, cfg)

    c = df["Close"].to_numpy()
    atr_v = np.asarray(atr(df["High"].to_numpy(), df["Low"].to_numpy(), c, 14), dtype=float)
    r_long = to_r(lab["return_long"].to_numpy(), c, atr_v, args.sl, args.cost_pct)
    r_short = to_r(lab["return_short"].to_numpy(), c, atr_v, args.sl, args.cost_pct)
    # the last `horizon` bars have unresolved outcomes
    r_long[-args.horizon:] = np.nan
    r_short[-args.horizon:] = np.nan

    n = len(df)
    p_l = np.full(n, np.nan)
    p_s = np.full(n, np.nan)
    start = args.min_train
    fold = 0
    while start + args.purge + args.test_len <= n + args.test_len // 2:
        tr_end = start
        te_s = start + args.purge
        te_e = min(n, te_s + args.test_len)
        if te_s >= te_e:
            break
        # drop train rows whose label window reaches into the test period
        tr_idx = np.arange(0, tr_end - args.horizon)
        te_idx = np.arange(te_s, te_e)
        sw = compute_time_decay_weights(len(tr_idx), half_life_frac=0.35)
        m_l = EnsembleAlphaModel().fit(feats.iloc[tr_idx], lab["label_long"].iloc[tr_idx], sample_weight=sw)
        m_s = EnsembleAlphaModel().fit(feats.iloc[tr_idx], lab["label_short"].iloc[tr_idx], sample_weight=sw)
        p_l[te_idx] = m_l.predict_proba(feats.iloc[te_idx])
        p_s[te_idx] = m_s.predict_proba(feats.iloc[te_idx])
        fold += 1
        print(f"fold {fold}: train {len(tr_idx)}  test {df.index[te_s]} -> {df.index[te_e - 1]}")
        start += args.test_len

    oos = np.isfinite(p_l) & np.isfinite(p_s)
    idx = np.where(oos)[0]
    print(f"OOS bars: {len(idx)} ({df.index[idx[0]]} -> {df.index[idx[-1]]})")
    pl, ps, rl, rs = p_l[idx], p_s[idx], r_long[idx], r_short[idx]

    be = args.sl / (args.sl + args.tp)
    print(f"\nBreak-even win prob for {args.tp}:{args.sl} barrier = {be:.3f}")
    print(f"Base rate TP-first (OOS)  long {np.nanmean(lab['label_long'].to_numpy()[idx]):.3f}  short {np.nanmean(lab['label_short'].to_numpy()[idx]):.3f}")

    rows = []
    for thr in (0.30, 0.34, 0.38, 0.42, 0.46, 0.50, 0.55):
        s = summarize(simulate(pl, ps, rl, rs, thr, args.horizon))
        rows.append({"model_thr": thr, **s})
    print("\n=== ML (out-of-sample, net of cost) ===")
    print(pd.DataFrame(rows).round(3).to_string(index=False))

    # Baselines on the identical OOS bars
    fast, slow, r14 = ema(df["Close"], 12).to_numpy()[idx], ema(df["Close"], 26).to_numpy()[idx], rsi(df["Close"], 14).to_numpy()[idx]
    prim_l = (fast > slow) & (r14 < 70)
    prim_s = (fast < slow) & (r14 > 30)
    base_rows = []
    for name, pL, pS in (
        ("EMA-cross only (no ML)", prim_l.astype(float), prim_s.astype(float)),
        ("Always LONG", np.ones(len(idx)), np.zeros(len(idx))),
        ("Always SHORT", np.zeros(len(idx)), np.ones(len(idx))),
    ):
        base_rows.append({"baseline": name, **summarize(simulate(pL, pS, rl, rs, 0.5, args.horizon, require_no_conflict=False))})
    rng = np.random.default_rng(0)
    rnd_l = rng.random(len(idx)) < 0.08
    base_rows.append({"baseline": "Random entries (8%)", **summarize(simulate(rnd_l.astype(float), np.zeros(len(idx)), rl, rs, 0.5, args.horizon, require_no_conflict=False))})
    print("\n=== Baselines (same OOS bars, no model) ===")
    print(pd.DataFrame(base_rows).round(3).to_string(index=False))

    # Honest threshold selection: pick on first half of OOS, report on the second half
    half = len(idx) // 2
    best_thr, best = None, -np.inf
    for thr in (0.34, 0.38, 0.42, 0.46, 0.50):
        r = simulate(pl[:half], ps[:half], rl[:half], rs[:half], thr, args.horizon)
        if len(r) >= 15 and r.mean() > best:
            best, best_thr = r.mean(), thr
    if best_thr is None:
        print("\nNo threshold had >=15 trades in the first OOS half.")
        return
    held = summarize(simulate(pl[half:], ps[half:], rl[half:], rs[half:], best_thr, args.horizon))
    print(f"\n=== Threshold picked on OOS half 1 = {best_thr:.2f}; result on untouched OOS half 2 ===")
    print(pd.DataFrame([held]).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
