"""Rigorous out-of-sample research harness (expanding walk-forward, purged, nested selection).

What is compared (all net of trading cost, all scored with the SAME triple-barrier outcomes the bot trades):
  * label geometry       : TP/SL (ATR multiples) + horizon
  * model head           : 'clf' (P[TP first])  vs  'reg' (expected R-multiple)
  * feature set          : 'base' (price/vol/regime/HTF)  vs  'cross' (+ USD-strength / correlated pairs)
  * session filter       : all hours / London+NY / London-NY overlap  (UTC)
  * decision threshold   : grid

Honesty protocol: every combo is scored on OOS half A and OOS half B separately. The winner is SELECTED on half A
only and REPORTED on half B (never seen during selection). Because many combos are tried, half-B numbers of the
winner are still optimistic; the full half-B table is printed so the spread of luck is visible.
"""

from __future__ import annotations

import argparse
import itertools
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_oos import load, to_r  # noqa: E402

from unified_bot.data import AlphaFeatureGenerator, add_cross_asset_features, add_htf_features  # noqa: E402
from unified_bot.indicators import atr  # noqa: E402
from unified_bot.ml import (  # noqa: E402
    ExpectedRModel,
    TabularAlphaModel,
    TripleBarrierConfig,
    compute_time_decay_weights,
    label_dual_side,
)

DATA = Path(__file__).resolve().parents[1] / "data"


class FastClf:
    """Logistic (Adam) + shallow HistGradientBoosting, averaged. Fast enough for a big grid."""

    def __init__(self) -> None:
        from sklearn.ensemble import HistGradientBoostingClassifier

        self.models = [
            TabularAlphaModel(l2_reg=2.0, lr=0.03, epochs=200),
            TabularAlphaModel(
                estimator=HistGradientBoostingClassifier(
                    max_iter=140, max_depth=3, learning_rate=0.04, min_samples_leaf=100, l2_regularization=8.0, random_state=42
                )
            ),
        ]

    def fit(self, X, y, sample_weight=None):
        for m in self.models:
            m.fit(X, y, sample_weight=sample_weight)
        return self

    def predict(self, X) -> np.ndarray:
        return np.mean(np.vstack([m.predict_proba(X) for m in self.models]), axis=0)


def build_features(df: pd.DataFrame, refs: dict[str, pd.DataFrame], cross: bool, htf: str) -> pd.DataFrame:
    feats = AlphaFeatureGenerator(windows=(5, 10, 20, 40)).transform(df)
    for rule in [r.strip() for r in htf.split(",") if r.strip()]:
        feats = add_htf_features(df, feats, rule=rule)
    if cross and refs:
        feats = add_cross_asset_features(df, feats, refs)
    return feats


def walk_forward(
    feats: pd.DataFrame,
    lab: pd.DataFrame,
    r_long: np.ndarray,
    r_short: np.ndarray,
    model: str,
    *,
    min_train: int,
    test_len: int,
    horizon: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(feats)
    s_l, s_s = np.full(n, np.nan), np.full(n, np.nan)
    fold = np.full(n, -1)
    start, k = min_train, 0
    while start + horizon < n:
        te_s, te_e = start + horizon, min(n, start + horizon + test_len)
        tr = np.arange(0, start - horizon)
        te = np.arange(te_s, te_e)
        sw = compute_time_decay_weights(len(tr), half_life_frac=0.5)
        if model == "clf":
            s_l[te] = FastClf().fit(feats.iloc[tr], lab["label_long"].iloc[tr], sw).predict(feats.iloc[te])
            s_s[te] = FastClf().fit(feats.iloc[tr], lab["label_short"].iloc[tr], sw).predict(feats.iloc[te])
        else:
            s_l[te] = ExpectedRModel().fit(feats.iloc[tr], r_long[tr], sw).predict(feats.iloc[te])
            s_s[te] = ExpectedRModel().fit(feats.iloc[tr], r_short[tr], sw).predict(feats.iloc[te])
        fold[te] = k
        k += 1
        start += test_len
    return s_l, s_s, fold


def simulate_idx(s_l, s_s, r_l, r_s, thr: float, lockout: int, allowed: np.ndarray) -> list[tuple[int, float]]:
    out: list[tuple[int, float]] = []
    i, n = 0, len(s_l)
    while i < n:
        if not allowed[i]:
            i += 1
            continue
        gl = s_l[i] >= thr and np.isfinite(r_l[i])
        gs = s_s[i] >= thr and np.isfinite(r_s[i])
        if gl and gs:
            gl, gs = s_l[i] >= s_s[i], s_s[i] > s_l[i]
        if gl:
            out.append((i, r_l[i]))
            i += lockout
        elif gs:
            out.append((i, r_s[i]))
            i += lockout
        else:
            i += 1
    return out


def stats(trades: list[tuple[int, float]], fold: np.ndarray, rng: np.random.Generator) -> dict[str, float]:
    if not trades:
        return {"n": 0, "win%": np.nan, "avgR": np.nan, "PF": np.nan, "t": np.nan, "ci_lo": np.nan, "ci_hi": np.nan, "folds+": 0, "folds": 0}
    idx = np.array([t[0] for t in trades])
    r = np.array([t[1] for t in trades], dtype=float)
    wins, losses = r[r > 0].sum(), abs(r[r < 0].sum())
    sd = r.std(ddof=1) if len(r) > 1 else np.nan
    t = r.mean() / (sd / np.sqrt(len(r))) if sd and np.isfinite(sd) and sd > 0 else np.nan
    boots = rng.choice(r, size=(1500, len(r)), replace=True).mean(axis=1)
    fp, ft = 0, 0
    for f in np.unique(fold[idx]):
        rf = r[fold[idx] == f]
        if len(rf) >= 5:
            ft += 1
            fp += int(rf.mean() > 0)
    return {
        "n": len(r),
        "win%": 100 * (r > 0).mean(),
        "avgR": r.mean(),
        "PF": wins / losses if losses > 0 else np.inf,
        "t": t,
        "ci_lo": float(np.percentile(boots, 2.5)),
        "ci_hi": float(np.percentile(boots, 97.5)),
        "folds+": fp,
        "folds": ft,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(DATA / "EURUSD_UTC_H1.csv"))
    ap.add_argument("--refs", nargs="*", default=["GBPUSD_YF_H1.csv", "USDJPY_YF_H1.csv", "GOLD_YF_H1.csv"])
    ap.add_argument("--htf", default="4h")
    ap.add_argument("--resample", default=None, help="Resample H1 data to a slower bar, e.g. 4h (lower cost drag per trade)")
    ap.add_argument("--min-train", type=int, default=6000)
    ap.add_argument("--test-len", type=int, default=1500)
    ap.add_argument("--cost-pct", type=float, default=0.0001)
    ap.add_argument("--configs", default="2:1:12,1.5:1:8,3:1:24")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "logs" / "research_results.csv"))
    args = ap.parse_args()

    df = load(args.csv)
    refs = {Path(p).stem.split("_")[0]: load(str(DATA / p)) for p in args.refs}
    if args.resample:
        agg = {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}
        df = df.resample(args.resample, label="left", closed="left").agg(agg).dropna(subset=["Open", "Close"])
        refs = {k: v.resample(args.resample, label="left", closed="left").agg(agg).dropna(subset=["Open", "Close"]) for k, v in refs.items()}
    print(f"EURUSD {len(df)} bars {df.index[0]} -> {df.index[-1]} | refs: {list(refs)}", flush=True)
    c = df["Close"].to_numpy()
    atr_v = np.asarray(atr(df["High"].to_numpy(), df["Low"].to_numpy(), c, 14), dtype=float)
    hours = df.index.hour.to_numpy()
    sessions = {"all": np.ones(len(df), bool), "7-17": (hours >= 7) & (hours < 17), "12-17": (hours >= 12) & (hours < 17)}
    rng = np.random.default_rng(0)
    rows: list[dict] = []

    for cfg_s in args.configs.split(","):
        tp, sl, hz = cfg_s.split(":")
        tp, sl, hz = float(tp), float(sl), int(hz)
        lab = label_dual_side(df, TripleBarrierConfig(tp_atr_mult=tp, sl_atr_mult=sl, max_holding_bars=hz))
        r_l = to_r(lab["return_long"].to_numpy(), c, atr_v, sl, args.cost_pct)
        r_s = to_r(lab["return_short"].to_numpy(), c, atr_v, sl, args.cost_pct)
        r_l[-hz:] = np.nan
        r_s[-hz:] = np.nan
        for fset in ("base", "cross"):
            feats = build_features(df, refs, fset == "cross", args.htf)
            for model in ("clf", "reg"):
                t0 = time.time()
                s_l, s_s, fold = walk_forward(feats, lab, r_l, r_s, model, min_train=args.min_train, test_len=args.test_len, horizon=hz)
                oos = np.where(np.isfinite(s_l) & np.isfinite(s_s))[0]
                half = len(oos) // 2
                A, B = oos[:half], oos[half:]
                thrs = (0.34, 0.38, 0.42, 0.46, 0.50) if model == "clf" else (0.0, 0.05, 0.10, 0.15, 0.20)
                if model == "clf":  # break-even probability for this geometry
                    be = sl / (sl + tp)
                    thrs = tuple(round(be + d, 3) for d in (0.0, 0.03, 0.06, 0.09, 0.12))
                for sname, smask in sessions.items():
                    for thr in thrs:
                        for part, ids in (("A", A), ("B", B)):
                            mask = np.zeros(len(df), bool)
                            mask[ids] = True
                            tr = simulate_idx(s_l, s_s, r_l, r_s, thr, hz, mask & smask)
                            rows.append({"cfg": cfg_s, "feat": fset, "model": model, "sess": sname, "thr": thr, "half": part, **stats(tr, fold, rng)})
                print(f"done cfg={cfg_s} feat={fset} model={model} ({time.time() - t0:.0f}s, OOS bars {len(oos)})", flush=True)

    res = pd.DataFrame(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(args.out, index=False)
    keys = ["cfg", "feat", "model", "sess", "thr"]
    a = res[res.half == "A"].set_index(keys)
    b = res[res.half == "B"].set_index(keys)
    j = a.join(b, lsuffix="_A", rsuffix="_B")
    ok = j[(j.n_A >= 30)]
    print(f"\ncombos tried: {len(j)}; with >=30 trades in half A: {len(ok)}")
    best = ok.sort_values("avgR_A", ascending=False).head(10)
    cols = ["n_A", "avgR_A", "PF_A", "n_B", "win%_B", "avgR_B", "PF_B", "t_B", "ci_lo_B", "ci_hi_B", "folds+_B", "folds_B"]
    print("\n=== Top 10 selected on half A; columns *_B are UNSEEN half B ===")
    print(best[cols].round(3).to_string())
    print("\n=== Half-B distribution over ALL combos with >=30 trades in B (luck spread) ===")
    bb = j[j.n_B >= 30]
    print(bb["avgR_B"].describe().round(3).to_string())
    print(f"share of combos with avgR_B>0: {(bb['avgR_B'] > 0).mean():.2%}")


if __name__ == "__main__":
    main()
