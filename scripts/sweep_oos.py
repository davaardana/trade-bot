"""Honest multi-config sweep: target definition x pair, selected on OOS half 1, reported on OOS half 2.

Every configuration tried is printed (no cherry-picking). Thresholds are expressed as
break-even probability + margin so they are comparable across barrier ratios.
"""

from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_oos import load, simulate, summarize, to_r  # noqa: E402

from unified_bot.data import AlphaFeatureGenerator, add_htf_features  # noqa: E402
from unified_bot.indicators import atr, ema, rsi  # noqa: E402
from unified_bot.ml import EnsembleAlphaModel, TripleBarrierConfig, label_dual_side  # noqa: E402

CONFIGS = [
    # (tp_atr, sl_atr, horizon_bars)
    (1.0, 1.0, 8),
    (1.0, 1.0, 24),
    (1.5, 1.0, 12),
    (2.0, 1.0, 12),
    (1.5, 1.5, 24),
    (3.0, 1.0, 24),
]
MARGINS = (0.02, 0.05, 0.08)


def walk_forward(feats, lab, horizon, min_train, test_len, purge):
    n = len(feats)
    p_l, p_s = np.full(n, np.nan), np.full(n, np.nan)
    start = min_train
    while start + purge < n:
        te_s, te_e = start + purge, min(n, start + purge + test_len)
        if te_e - te_s < 50:
            break
        tr = np.arange(0, start - horizon)
        te = np.arange(te_s, te_e)
        p_l[te] = EnsembleAlphaModel().fit(feats.iloc[tr], lab["label_long"].iloc[tr]).predict_proba(feats.iloc[te])
        p_s[te] = EnsembleAlphaModel().fit(feats.iloc[tr], lab["label_short"].iloc[tr]).predict_proba(feats.iloc[te])
        start += test_len
    return p_l, p_s


def run_pair(name: str, df: pd.DataFrame, args) -> list[dict]:
    feats = add_htf_features(df, AlphaFeatureGenerator(windows=(5, 10, 20)).transform(df), rule="4h")
    c = df["Close"].to_numpy()
    atr_v = np.asarray(atr(df["High"].to_numpy(), df["Low"].to_numpy(), c, 14), dtype=float)
    fast, slow, r14 = ema(df["Close"], 12).to_numpy(), ema(df["Close"], 26).to_numpy(), rsi(df["Close"], 14).to_numpy()
    results: list[dict] = []

    for tp, sl, hz in CONFIGS:
        lab = label_dual_side(df, TripleBarrierConfig(tp_atr_mult=tp, sl_atr_mult=sl, max_holding_bars=hz))
        rl = to_r(lab["return_long"].to_numpy(), c, atr_v, sl, args.cost_pct)
        rs = to_r(lab["return_short"].to_numpy(), c, atr_v, sl, args.cost_pct)
        rl[-hz:], rs[-hz:] = np.nan, np.nan
        p_l, p_s = walk_forward(feats, lab, hz, args.min_train, args.test_len, hz)
        idx = np.where(np.isfinite(p_l) & np.isfinite(p_s))[0]
        pl, ps, rL, rS = p_l[idx], p_s[idx], rl[idx], rs[idx]
        half = len(idx) // 2
        be = sl / (sl + tp)

        # baseline on identical bars
        pL = ((fast[idx] > slow[idx]) & (r14[idx] < 70)).astype(float)
        pS = ((fast[idx] < slow[idx]) & (r14[idx] > 30)).astype(float)
        base_all = summarize(simulate(pL, pS, rL, rS, 0.5, hz, require_no_conflict=False))
        base_h2 = summarize(simulate(pL[half:], pS[half:], rL[half:], rS[half:], 0.5, hz, require_no_conflict=False))

        # choose margin on OOS half 1
        best_m, best_v = None, -np.inf
        for m in MARGINS:
            r1 = simulate(pl[:half], ps[:half], rL[:half], rS[:half], be + m, hz)
            if len(r1) >= 30 and r1.mean() > best_v:
                best_v, best_m = r1.mean(), m
        row = {
            "pair": name, "tp:sl": f"{tp}:{sl}", "hz": hz, "be": round(be, 3),
            "base_all_avgR": base_all["avgR"], "base_h2_avgR": base_h2["avgR"], "base_n": base_all["n"],
        }
        if best_m is None:
            row.update({"margin": None, "h1_avgR": np.nan, "h2_n": 0, "h2_win%": np.nan, "h2_avgR": np.nan, "h2_PF": np.nan, "h2_t": np.nan})
        else:
            h2 = summarize(simulate(pl[half:], ps[half:], rL[half:], rS[half:], be + best_m, hz))
            row.update({"margin": best_m, "h1_avgR": best_v, "h2_n": h2["n"], "h2_win%": h2["win%"],
                        "h2_avgR": h2["avgR"], "h2_PF": h2["PF"], "h2_t": h2["t"]})
        results.append(row)
        print(f"  [{name}] tp:sl={tp}:{sl} hz={hz} done -> h2_avgR={row['h2_avgR']}", flush=True)
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", nargs="+", required=True)
    ap.add_argument("--min-train", type=int, default=5000)
    ap.add_argument("--test-len", type=int, default=1800)
    ap.add_argument("--cost-pct", type=float, default=0.00015)
    args = ap.parse_args()

    all_rows: list[dict] = []
    for path in args.csv:
        name = Path(path).stem
        df = load(path)
        print(f"{name}: {len(df)} bars {df.index[0]} -> {df.index[-1]}", flush=True)
        all_rows += run_pair(name, df, args)

    res = pd.DataFrame(all_rows)
    pd.set_option("display.width", 200)
    print(f"\n=== ALL {len(res)} configurations tried (selected on OOS half 1, scored on untouched half 2) ===")
    print(res.round(3).to_string(index=False))
    n_pos = int((res["h2_avgR"] > 0).sum())
    print(f"\nConfigs with positive avgR on held-out half: {n_pos}/{len(res)}")
    sig = res[(res["h2_t"] > 2.0) & (res["h2_avgR"] > 0)]
    print(f"Configs with t>2 on held-out half (roughly p<0.05, BEFORE multiple-testing correction): {len(sig)}")
    print(f"With {len(res)} tries, ~{0.025 * len(res):.1f} would pass t>2 by luck alone.")


if __name__ == "__main__":
    main()
