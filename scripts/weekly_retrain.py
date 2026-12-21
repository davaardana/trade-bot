"""Weekly Champion-Challenger Walk-Forward Retraining & OOS Promotion Gate.

Trains a Challenger DualSideEnsembleModel (with PSI DriftMonitor + OnlineHMMRegimeFilter +
ConformalPredictor + ExpectedRModel) on the latest dataset, evaluates it with Purged
Walk-Forward CV, and promotes it over the Champion model only if OOS metrics pass.
"""

from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.evaluate_oos import load as load_csv_df
from scripts.evaluate_oos import simulate, summarize, to_r
from unified_bot.data import (
    AlphaFeatureGenerator,
    add_cross_asset_features,
    add_htf_features,
    evaluate_signal_ic,
)
from unified_bot.indicators import atr
from unified_bot.ml import (
    DualSideEnsembleModel,
    EnsembleAlphaModel,
    PurgedWalkForwardCV,
    TripleBarrierConfig,
    label_dual_side,
    optimize_confidence_threshold,
)
from unified_bot.ml.labeling import compute_sample_uniqueness_weights
from unified_bot.research.metrics import deflated_sharpe_ratio


def run_champion_challenger(
    *,
    symbol: str,
    csv_path: Path,
    model_path: Path,
    cross_csvs: dict[str, Path] | None = None,
    htf_rule: str = "1h,4h",
    tp_atr: float = 2.0,
    sl_atr: float = 1.0,
    horizon: int = 12,
    cost_pct: float = 0.0001,
    thr: float = 0.35,
    force: bool = False,
) -> dict:
    df = load_csv_df(str(csv_path))
    feats = AlphaFeatureGenerator(windows=(5, 10, 20, 40)).transform(df)
    for rule in [r.strip() for r in htf_rule.split(",") if r.strip()]:
        feats = add_htf_features(df, feats, rule=rule)

    cross_refs: dict[str, pd.DataFrame] = {}
    if cross_csvs:
        for name, p in cross_csvs.items():
            if p.exists() and name.upper() != symbol.upper():
                cross_refs[name.upper()] = load_csv_df(str(p))
        if cross_refs:
            feats = add_cross_asset_features(df, feats, cross_refs)

    labels = label_dual_side(
        df,
        TripleBarrierConfig(tp_atr_mult=tp_atr, sl_atr_mult=sl_atr, max_holding_bars=horizon, cost_pct=cost_pct),
    )
    atr_v = atr(df["High"].to_numpy(), df["Low"].to_numpy(), df["Close"].to_numpy(), 14)
    r_long = to_r(labels["return_long"].to_numpy(), df["Close"].to_numpy(), atr_v, sl_atr, cost_pct)
    r_short = to_r(labels["return_short"].to_numpy(), df["Close"].to_numpy(), atr_v, sl_atr, cost_pct)
    r_long[-horizon:] = np.nan
    r_short[-horizon:] = np.nan
    sw = compute_sample_uniqueness_weights(len(df), horizon_bars=horizon, half_life_frac=0.45)

    min_tr = min(max(300, len(df) // 3), max(200, len(df) // 2))
    cv = PurgedWalkForwardCV(n_splits=5, purge_bars=horizon, embargo_bars=horizon, min_train_bars=min_tr)
    oof_l = pd.Series(index=df.index, dtype=float)
    oof_s = pd.Series(index=df.index, dtype=float)
    for tr, te in cv.split(len(df)):
        m_l = EnsembleAlphaModel().fit(feats.iloc[tr], labels["label_long"].iloc[tr], sample_weight=sw[tr])
        m_s = EnsembleAlphaModel().fit(feats.iloc[tr], labels["label_short"].iloc[tr], sample_weight=sw[tr])
        oof_l.iloc[te] = m_l.predict_proba(feats.iloc[te])
        oof_s.iloc[te] = m_s.predict_proba(feats.iloc[te])

    ic_l = evaluate_signal_ic(oof_l, labels["return_long"])
    ic_s = evaluate_signal_ic(oof_s, labels["return_short"])
    be = sl_atr / (sl_atr + tp_atr)
    cands = tuple(round(be + d, 3) for d in (0.0, 0.03, 0.06, 0.09, 0.12, 0.15, 0.18))
    thr_l, sc_l = optimize_confidence_threshold(oof_l, labels["return_long"], candidates=cands)
    thr_s, sc_s = optimize_confidence_threshold(oof_s, labels["return_short"], candidates=cands)

    # Simulate OOS on valid CV rows during active trading session (07:00-20:00 UTC)
    in_sess = (df.index.hour >= 7) & (df.index.hour < 20)
    mask = oof_l.notna().to_numpy() & oof_s.notna().to_numpy() & in_sess
    sim_r = simulate(oof_l.to_numpy()[mask], oof_s.to_numpy()[mask], r_long[mask], r_short[mask], thr=thr, lockout=horizon)
    oos_sim = summarize(sim_r)
    dsr = deflated_sharpe_ratio(sim_r, n_trials=8)

    challenger_stats = {
        "long_ic": float(ic_l["IC"]),
        "short_ic": float(ic_s["IC"]),
        "long_score": float(sc_l),
        "short_score": float(sc_s),
        "oos_n": int(oos_sim["n"]),
        "oos_win_pct": float(oos_sim["win%"]) if np.isfinite(oos_sim["win%"]) else 0.0,
        "oos_avg_r": float(oos_sim["avgR"]) if np.isfinite(oos_sim["avgR"]) else 0.0,
        "oos_pf": float(oos_sim["PF"]) if np.isfinite(oos_sim["PF"]) else 0.0,
        "oos_t": float(oos_sim["t"]) if np.isfinite(oos_sim["t"]) else 0.0,
        "oos_dsr": float(dsr),
    }

    champion_stats: dict = {}
    if model_path.exists():
        try:
            champ = DualSideEnsembleModel.load(model_path)
            champion_stats = dict(getattr(champ, "oos_stats", {}) or {})
        except Exception:
            champion_stats = {}

    champ_pf = float(champion_stats.get("oos_pf", 0.0))
    champ_t = float(champion_stats.get("oos_t", 0.0))
    passes_floor = challenger_stats["oos_pf"] >= 1.25 and challenger_stats["oos_t"] >= 1.5
    beats_champ = (
        not champion_stats
        or champ_pf == 0.0
        or (challenger_stats["oos_pf"] >= champ_pf * 0.98 and challenger_stats["oos_t"] >= champ_t * 0.95)
    )
    promoted = bool(force or (passes_floor and beats_champ))

    if promoted:
        challenger = DualSideEnsembleModel(top_k_features=16).fit(
            feats,
            labels["label_long"],
            labels["label_short"],
            sample_weight=sw,
            r_long=r_long,
            r_short=r_short,
            oof_probs_long=oof_l.to_numpy(),
            oof_probs_short=oof_s.to_numpy(),
            optimal_long_thr=thr_l,
            optimal_short_thr=thr_s,
            oos_stats=challenger_stats,
            barrier_tp=tp_atr,
            barrier_sl=sl_atr,
            barrier_horizon=horizon,
            cross_refs=list(cross_refs),
        )
        model_path.parent.mkdir(parents=True, exist_ok=True)
        if model_path.exists():
            shutil.copy2(model_path, model_path.with_suffix(".pkl.bak"))
        challenger.save(model_path)

    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "symbol": symbol,
        "bars": int(len(df)),
        "features": int(feats.shape[1]),
        "challenger": challenger_stats,
        "champion": champion_stats,
        "promoted": promoted,
        "model_path": str(model_path),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Weekly Champion-Challenger Retrain & OOS Gate")
    ap.add_argument("--symbol", default="EURUSD")
    ap.add_argument("--csv", default="data/EURUSD_UTC_M10.csv")
    ap.add_argument("--model-path", default="models/eurusd_utc_m10_fx_dual.pkl")
    ap.add_argument("--force", action="store_true", help="Promote even if Champion OOS score is higher")
    ap.add_argument("--report", default="logs/weekly_retrain_report.json")
    args = ap.parse_args()

    peers = {
        "EURUSD": Path("data/EURUSD_UTC_M10.csv"),
        "GBPUSD": Path("data/GBPUSD_UTC_M10.csv"),
        "USDJPY": Path("data/USDJPY_UTC_M10.csv"),
    }
    res = run_champion_challenger(
        symbol=args.symbol,
        csv_path=Path(args.csv),
        model_path=Path(args.model_path),
        cross_csvs=peers,
        force=args.force,
    )
    rep = Path(args.report)
    rep.parent.mkdir(parents=True, exist_ok=True)
    rep.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
