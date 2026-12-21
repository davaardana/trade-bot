"""CLI Launcher for MT5 Dual-Side Calibrated ML Training, Dynamic-Lot Backtesting, and Live Trading."""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import shutil
import subprocess
import sys
import time
from contextlib import contextmanager
from logging.handlers import RotatingFileHandler
from pathlib import Path

import numpy as np
import pandas as pd
from open_mt5_gateway import GatewayConfig

from unified_bot.adapters import (
    MT5BotConfig,
    MT5BotRunner,
    MT5DirectAdapter,
    MT5GatewayAdapter,
    calculate_mt5_lot_size,
    get_mt5_symbol_profile,
    load_mt5_csv,
)
from unified_bot.core import TradingState
from unified_bot.data import AlphaFeatureGenerator, EconomicCalendarFilter, add_cross_asset_features, add_htf_features, evaluate_signal_ic
from unified_bot.engine import BacktestEngine, Strategy
from unified_bot.indicators import atr, ema, rsi
from unified_bot.ml import (
    DualSideEnsembleModel,
    EnsembleAlphaModel,
    MetaLabelingFilter,
    PurgedWalkForwardCV,
    TripleBarrierConfig,
    compute_time_decay_weights,
    label_dual_side,
    optimize_confidence_threshold,
)
from unified_bot.research import MonteCarloValidator
from unified_bot.risk import RiskConfig


def _demo_data(symbol: str, n: int = 600) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    base = 2650.0 if "XAU" in symbol.upper() else (150.0 if "JPY" in symbol.upper() else 1.0850)
    idx = pd.date_range("2025-01-01", periods=n, freq="15min")
    close = base * np.cumprod(1.0 + rng.normal(0.00004, 0.0012, size=n))
    open_ = np.roll(close, 1)
    open_[0] = base
    high = np.maximum(open_, close) * (1.0 + rng.uniform(0.0002, 0.0008, size=n))
    low = np.minimum(open_, close) * (1.0 - rng.uniform(0.0002, 0.0008, size=n))
    return pd.DataFrame(
        {"Open": open_, "High": high, "Low": low, "Close": close, "Volume": rng.uniform(300, 2000, size=n)},
        index=idx,
    )


def _resample_ohlcv(df: pd.DataFrame, rule: str | None) -> pd.DataFrame:
    if not rule:
        return df
    agg = {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}
    return df.resample(rule, label="left", closed="left").agg(agg).dropna(subset=["Open", "Close"])


def _load_cross_csvs(paths: list[str], resample_rule: str | None = None) -> dict[str, pd.DataFrame]:
    refs: dict[str, pd.DataFrame] = {}
    for p in paths:
        name = Path(p).stem.split("_")[0].upper()
        refs[name] = _resample_ohlcv(load_mt5_csv(p), resample_rule)
    return refs


def _build_features(
    df: pd.DataFrame,
    htf_rule: str | None = "4h",
    cross_refs: dict[str, pd.DataFrame] | None = None,
) -> pd.DataFrame:
    feats = AlphaFeatureGenerator(windows=(5, 10, 20, 40)).transform(df)
    if htf_rule:
        for rule in [r.strip() for r in htf_rule.split(",") if r.strip()]:
            feats = add_htf_features(df, feats, rule=rule)
    if cross_refs:
        feats = add_cross_asset_features(df, feats, cross_refs)
    return feats


def _to_r(ret_pct: np.ndarray, df: pd.DataFrame, sl_mult: float, cost_pct: float) -> np.ndarray:
    c = df["Close"].to_numpy(dtype=np.float64)
    av = np.asarray(atr(df["High"].to_numpy(dtype=np.float64), df["Low"].to_numpy(dtype=np.float64), c, 14), dtype=np.float64)
    risk_pct = sl_mult * av / np.maximum(c, 1e-12)
    with np.errstate(divide="ignore", invalid="ignore"):
        return (ret_pct - cost_pct) / risk_pct


def cmd_train(args: argparse.Namespace) -> None:
    df = _resample_ohlcv(load_mt5_csv(args.csv) if args.csv else _demo_data(args.symbol), args.resample)
    cross_refs = _load_cross_csvs(args.cross_csvs, args.resample) if args.cross_csvs else {}
    feats = _build_features(df, htf_rule=args.htf_rule, cross_refs=cross_refs or None)
    labels = label_dual_side(
        df,
        TripleBarrierConfig(tp_atr_mult=args.tp_atr, sl_atr_mult=args.sl_atr, max_holding_bars=args.max_hold_bars, cost_pct=args.cost_pct),
    )
    r_long = _to_r(labels["return_long"].to_numpy(), df, args.sl_atr, args.cost_pct)
    r_short = _to_r(labels["return_short"].to_numpy(), df, args.sl_atr, args.cost_pct)
    hz = max(1, int(args.max_hold_bars))
    r_long[-hz:] = np.nan
    r_short[-hz:] = np.nan
    sw = compute_time_decay_weights(len(df), half_life_frac=0.45)

    min_tr = min(max(200, len(df) // 4), max(150, len(df) // 2))
    cv = PurgedWalkForwardCV(n_splits=5, purge_bars=hz, min_train_bars=min_tr)
    oof_l = pd.Series(index=df.index, dtype=float)
    oof_s = pd.Series(index=df.index, dtype=float)
    for tr, te in cv.split(len(df)):
        m_l = EnsembleAlphaModel().fit(feats.iloc[tr], labels["label_long"].iloc[tr], sample_weight=sw[tr])
        m_s = EnsembleAlphaModel().fit(feats.iloc[tr], labels["label_short"].iloc[tr], sample_weight=sw[tr])
        oof_l.iloc[te] = m_l.predict_proba(feats.iloc[te])
        oof_s.iloc[te] = m_s.predict_proba(feats.iloc[te])

    ic_l = evaluate_signal_ic(oof_l, labels["return_long"])
    ic_s = evaluate_signal_ic(oof_s, labels["return_short"])
    print("Purged WFO Long IC:", ic_l)
    print("Purged WFO Short IC:", ic_s)
    be = args.sl_atr / (args.sl_atr + args.tp_atr)
    cands = tuple(round(be + d, 3) for d in (0.0, 0.03, 0.06, 0.09, 0.12, 0.15, 0.18))
    thr_l, sc_l = optimize_confidence_threshold(oof_l, labels["return_long"], candidates=cands)
    thr_s, sc_s = optimize_confidence_threshold(oof_s, labels["return_short"], candidates=cands)
    print(f"Optimal OOS Thresholds (break-even={be:.3f}) -> BUY: {thr_l:.3f} (score {sc_l:.2f}) | SELL: {thr_s:.3f} (score {sc_s:.2f})")

    model = DualSideEnsembleModel(top_k_features=36).fit(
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
        oos_stats={"long_ic": ic_l["IC"], "short_ic": ic_s["IC"], "long_score": sc_l, "short_score": sc_s},
        barrier_tp=args.tp_atr,
        barrier_sl=args.sl_atr,
        barrier_horizon=hz,
        cross_refs=list(cross_refs),
    )
    out_path = Path(args.model_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(out_path)
    print(f"Dual-Side Calibrated Ensemble + ExpectedR saved to {out_path} ({feats.shape[1]} features, {len(df)} bars)")
    print("Top features:\n", model.feature_importance().head(10))


def cmd_backtest(args: argparse.Namespace) -> None:
    df = _resample_ohlcv(load_mt5_csv(args.csv) if args.csv else _demo_data(args.symbol), args.resample)
    cross_refs = _load_cross_csvs(args.cross_csvs, args.resample) if args.cross_csvs else {}
    feats = _build_features(df, htf_rule=args.htf_rule, cross_refs=cross_refs or None)
    model_path = Path(args.model_path)
    model = DualSideEnsembleModel.load(model_path) if model_path.exists() else None
    if model is None:
        labels = label_dual_side(df)
        model = DualSideEnsembleModel(top_k_features=28).fit(feats, labels["label_long"], labels["label_short"])

    meta = MetaLabelingFilter(model, min_confidence=args.min_conf, min_expected_r=args.min_expected_r)
    profile = get_mt5_symbol_profile(args.symbol)
    inst = profile.to_instrument(margin_rate=args.margin_rate)

    class CLIStrategy(Strategy):
        def init(self) -> None:
            self.fast = self.I(ema, self.data.Close, 12, name="EMA12")
            self.slow = self.I(ema, self.data.Close, 26, name="EMA26")
            self.rsi = self.I(rsi, self.data.Close, 14, name="RSI14")
            self.atr = self.I(atr, self.data.High, self.data.Low, self.data.Close, 14, name="ATR14")

        def next(self) -> None:
            idx = len(self.data) - 1
            cur_atr = float(self.atr[-1])
            if not np.isfinite(cur_atr) or cur_atr <= 0:
                return
            if args.signal_mode == "auto":
                side, scale = meta.filter_auto(feats.iloc[[idx]])
            else:
                primary = 1 if (self.fast[-1] > self.slow[-1] and self.rsi[-1] < 70) else (
                    -1 if (self.fast[-1] < self.slow[-1] and self.rsi[-1] > 30) else 0
                )
                side, scale = meta.filter_and_size(primary, feats.iloc[[idx]])
            if self.position.is_flat and side != 0:
                px = float(self.data.Close[-1])
                sl_dist = args.sl_atr * cur_atr
                tp_dist = args.tp_atr * cur_atr
                sl = round(px - sl_dist if side > 0 else px + sl_dist, profile.digits)
                tp = round(px + tp_dist if side > 0 else px - tp_dist, profile.digits)
                lots = calculate_mt5_lot_size(self.equity, args.risk_pct * scale, px, sl, profile)
                if lots < profile.volume_min:
                    return
                if side > 0:
                    self.buy(lots, sl=sl, tp=tp, tag="ml_buy")
                else:
                    self.sell(lots, sl=sl, tp=tp, tag="ml_sell")

    res = BacktestEngine(
        initial_cash=args.initial_cash,
        spread_pct=0.00012,
        commission_pct=0.00005,
        risk_config=RiskConfig(max_position_size=100.0, max_notional_per_order=10_000_000.0),
    ).run(df, CLIStrategy(), symbol=args.symbol, instrument=inst)
    print(res.stats().round(3))
    print("\n=== Keuntungan BUY vs SELL ===")
    print(res.side_summary())
    print("\n=== 5 Transaksi Terakhir ===")
    print(res.trades_df().tail(5).round(4))
    if res.trades:
        print("\nMonte Carlo:", MonteCarloValidator(n_simulations=300).run([t.return_pct for t in res.trades], initial_equity=args.initial_cash))


def _setup_live_logging(log_path: str | Path = "logs/mt5_live.log") -> None:
    p = Path(log_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    root.handlers.clear()

    ch = logging.StreamHandler()
    ch.setFormatter(fmt)
    fh = RotatingFileHandler(p, maxBytes=5_000_000, backupCount=5, encoding="utf-8")
    fh.setFormatter(fmt)
    root.addHandler(ch)
    root.addHandler(fh)


@contextmanager
def _keep_awake_macos(enabled: bool = True):
    """Run ``caffeinate -dims -w <pid>`` on macOS so display/system stay awake while the bot runs."""
    proc: subprocess.Popen | None = None
    if enabled and sys.platform == "darwin" and shutil.which("caffeinate"):
        try:
            proc = subprocess.Popen(
                ["caffeinate", "-dims", "-w", str(os.getpid())],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
            time.sleep(0.15)
            if proc.poll() is not None:
                err = (proc.stderr.read() or b"").decode("utf-8", errors="ignore").strip() if proc.stderr else ""
                logging.getLogger("unified_bot.mt5").warning(
                    "[WARNING] caffeinate tidak aktif (%s). Jalankan dari Terminal MacBook langsung agar anti-sleep bekerja.",
                    err or f"exit {proc.returncode}",
                )
                proc = None
            else:
                logging.getLogger("unified_bot.mt5").info(
                    "[KEEP-AWAKE] Mode anti-tidur macOS aktif (caffeinate PID=%d) — MacBook tetap menyala selama bot berjalan.",
                    proc.pid,
                )
        except Exception as exc:
            logging.getLogger("unified_bot.mt5").warning("[WARNING] Gagal mengaktifkan caffeinate: %s", exc)
            proc = None
    try:
        yield proc
    finally:
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                proc.kill()


def _build_calendar_filter(args: argparse.Namespace) -> EconomicCalendarFilter | None:
    if not getattr(args, "news_blackout", True):
        return None
    cal = EconomicCalendarFilter(before_minutes=args.news_mins, after_minutes=args.news_mins)
    now_utc = pd.Timestamp.now(tz="UTC")
    for offset_m in (0, 1):
        m = ((now_utc.month - 1 + offset_m) % 12) + 1
        y = now_utc.year + ((now_utc.month - 1 + offset_m) // 12)
        cal.add_major_macro_blackouts(y, m)
    if getattr(args, "news_csv", None):
        cal.load_csv(args.news_csv)
    return cal


def _make_live_runner(args: argparse.Namespace) -> MT5BotRunner:
    if args.adapter == "gateway":
        adapter = MT5GatewayAdapter(GatewayConfig(host=args.host, port=args.port, auth_token=args.token))
    else:
        adapter = MT5DirectAdapter(args.login, args.password, args.server)

    cfg = MT5BotConfig(
        symbol=args.symbol,
        timeframe_seconds=args.tf_seconds,
        timeframe_label=args.tf_label,
        risk_per_trade_pct=args.risk_pct,
        max_spread_pips=args.max_spread,
        session_start_utc_hour=args.session_start_utc,
        session_end_utc_hour=args.session_end_utc,
        daily_loss_limit_pct=args.daily_loss_pct,
        profit_target_usd=args.profit_target_usd,
        profit_target_pct=args.profit_target_pct,
        per_trade_tp_usd=args.per_trade_tp_usd,
        max_trades=args.max_trades,
        eval_forming_every_s=None,  # closed candles only: identical to how the model was trained
        fixed_lot=args.fixed_lot,
        max_risk_usd=args.max_risk_usd,
        sl_atr_mult=args.sl_atr,
        tp_atr_mult=args.tp_atr,
        partial_rr=args.partial_rr if args.partial_rr > 0 else None,
        max_hold_bars=args.max_hold_bars if args.max_hold_bars > 0 else None,
        history_bars=args.warmup_bars,
        server_utc_offset_hours=args.server_utc_offset,
        poll_interval_s=args.poll_s,
        tca_log_path=args.tca_log,
        use_kelly_sizing=args.kelly_sizing,
        kelly_fraction=args.kelly_fraction,
        max_usd_exposure=args.max_usd_exposure if args.max_usd_exposure > 0 else None,
    )
    return MT5BotRunner(adapter, adapter, config=cfg, calendar_filter=_build_calendar_filter(args))


def cmd_live(args: argparse.Namespace) -> None:
    _setup_live_logging(args.log_file)
    log = logging.getLogger("unified_bot.mt5")
    log.info(
        "Memulai live bot: symbol=%s tf=%s model=%s min_conf=%.2f risk_pct=%.2f profit_target=%s keep_awake=%s auto_reconnect=%s",
        args.symbol,
        args.tf_label,
        args.model_path,
        args.min_conf,
        args.risk_pct,
        args.profit_target_usd,
        args.keep_awake,
        args.auto_reconnect,
    )
    model_path = Path(args.model_path)
    model = DualSideEnsembleModel.load(model_path) if model_path.exists() else None
    min_er = None if (args.min_expected_r is not None and args.min_expected_r <= -99.0) else args.min_expected_r
    meta = MetaLabelingFilter(model, min_confidence=args.min_conf, min_expected_r=min_er) if model else None

    def _fetch_live_cross_refs(bot: MT5BotRunner, n_bars: int) -> dict[str, pd.DataFrame] | None:
        needed = list(getattr(model, "cross_refs", []) or [])
        if not needed and not args.cross_symbols:
            return None
        aliases = {
            "GBPUSD": ("GBPUSD",),
            "USDJPY": ("USDJPY",),
            "GOLD": ("XAUUSD", "GOLD", "XAUUSDm", "XAUUSD.f"),
        }
        if args.cross_symbols:
            for item in args.cross_symbols.split(","):
                if ":" in item:
                    k, v = item.split(":", 1)
                    aliases[k.strip().upper()] = (v.strip(),)
                elif item.strip():
                    aliases[item.strip().upper()] = (item.strip(),)
        client = bot._history_client()
        if client is None:
            return None
        refs_out: dict[str, pd.DataFrame] = {}
        for ref_name in (needed or list(aliases)):
            for mt5_sym in aliases.get(ref_name, (ref_name,)):
                try:
                    rates = client.get_rates(mt5_sym, timeframe=bot.cfg.timeframe_label, count=min(n_bars, 400))
                    if rates:
                        rows = [
                            {
                                "Datetime": pd.Timestamp(int(r["time"]) - bot._server_offset_s, unit="s"),
                                "Open": float(r["open"]),
                                "High": float(r["high"]),
                                "Low": float(r["low"]),
                                "Close": float(r["close"]),
                                "Volume": float(r.get("volume", 0.0)),
                            }
                            for r in rates[:-1]
                        ]
                        refs_out[ref_name] = pd.DataFrame(rows).set_index("Datetime").sort_index()
                        break
                except Exception:
                    continue
        return refs_out or None

    def on_bar(bar, tick, bot: MT5BotRunner) -> tuple[int, float, str | None]:
        t0 = time.perf_counter()
        if bot._has_history_source():
            df = bot.history_frame()
        else:
            hist = list(bot.engine.cache.bars(bar.symbol, bar.timeframe))
            if not hist or hist[-1].timestamp_ns != bar.timestamp_ns:
                hist.append(bar)
            df = pd.DataFrame(
                [{"Datetime": pd.Timestamp(b.timestamp_ns, unit="ns"), "Open": b.open, "High": b.high, "Low": b.low, "Close": b.close, "Volume": b.volume} for b in hist]
            ).set_index("Datetime")
        if len(df) < 150:
            return 0, 1.0, f"WARMUP: Baru ada {len(df)}/150 bar, menunggu data cukup."
        if meta is None:
            return 0, 1.0, "NO_MODEL: Model ML belum dimuat."
        df_tail = df.tail(args.warmup_bars)
        live_refs = _fetch_live_cross_refs(bot, len(df_tail))
        feats = _build_features(df_tail, htf_rule=args.htf_rule, cross_refs=live_refs)

        # 1. Rolling live performance degradation guard
        perf_st = bot.perf_monitor.status()
        if perf_st.degraded:
            return 0, 1.0, f"CONCEPT_DRIFT_GUARD: {perf_st.reason}"

        # 2. PSI Feature Drift guard
        psi_max = 0.0
        drift_mon = getattr(model, "drift_monitor", None)
        if getattr(args, "drift_guard", True) and drift_mon is not None:
            dst = drift_mon.check_drift(feats.tail(300))
            psi_max = dst.max_psi
            if dst.action == "pause":
                return 0, 1.0, f"PSI_DRIFT_CRITICAL: mean_psi={dst.mean_psi:.3f} max_psi={dst.max_psi:.3f} ({dst.worst_feature}), tahan BUY/SELL."
            if dst.action == "tighten_conf":
                logging.getLogger("unified_bot.mt5").warning(
                    "[DRIFT WARN] mean_psi=%.3f max_psi=%.3f (%s) — hati-hati.", dst.mean_psi, dst.max_psi, dst.worst_feature
                )

        # 3. Causal Online HMM Regime guard
        regime_label = "unknown"
        hmm = getattr(model, "hmm_regime", None)
        if getattr(args, "regime_guard", True) and hmm is not None:
            rst = hmm.current_regime(feats.tail(120))
            regime_label = rst.label
            if not rst.allow_trade:
                return 0, 1.0, f"REGIME_CHOPPY: P(choppy)={rst.p_choppy:.1%}, tahan BUY/SELL."

        if args.signal_mode == "auto":
            side, scale = meta.filter_auto(feats.iloc[[-1]])
        else:
            c = df["Close"]
            primary = 1 if ema(c, 12).iloc[-1] > ema(c, 26).iloc[-1] and rsi(c, 14).iloc[-1] < 70 else (
                -1 if ema(c, 12).iloc[-1] < ema(c, 26).iloc[-1] and rsi(c, 14).iloc[-1] > 30 else 0
            )
            if primary == 0:
                return 0, 1.0, "NO_PRIMARY_SIGNAL: Tidak ada sinyal arah utama."
            side, scale = meta.filter_and_size(primary, feats.iloc[[-1]])

        # Store telemetry metadata for TCA & Kelly sizing
        bot._last_signal_meta = {
            "regime": regime_label,
            "psi_max": psi_max,
            "win_prob": float(getattr(meta, "last_confidence", 0.55)),
            "expected_r": float(getattr(meta, "last_expected_r", 0.0) or 0.0),
        }
        logging.getLogger("unified_bot.mt5").info(
            "[CANDLE] %s UTC close=%.5f | regime=%s psi=%.3f | analisis %.0f ms",
            df.index[-1],
            float(df["Close"].iloc[-1]),
            regime_label,
            psi_max,
            (time.perf_counter() - t0) * 1000.0,
        )
        if side != 0:
            logging.getLogger("unified_bot.mt5").info(
                "[SINYAL YAKIN] %s %s @ %.5f (scale=%.2f)",
                "BUY" if side > 0 else "SELL",
                bar.symbol,
                tick.ask if side > 0 else tick.bid,
                scale,
            )
        return side, scale, meta.last_warning

    session_start_eq: float | None = None
    trades_done = 0
    with _keep_awake_macos(args.keep_awake):
        while True:
            runner = _make_live_runner(args)
            if session_start_eq is not None:
                runner._session_start_equity = session_start_eq
            if trades_done > 0:
                runner._trades_executed = trades_done
            try:
                asyncio.run(runner.start(on_bar, warmup_bars=args.warmup_bars))
            except KeyboardInterrupt:
                log.info("Bot dihentikan oleh pengguna (Ctrl+C).")
                break
            except Exception as exc:
                log.warning("[WARNING] Loop bot terhenti: %s", exc)
            if runner._session_start_equity is not None and session_start_eq is None:
                session_start_eq = runner._session_start_equity
            trades_done = runner._trades_executed
            if runner.engine.risk_engine.trading_state is TradingState.HALTED or not args.auto_reconnect:
                break
            log.info("[WATCHDOG] Koneksi MT5 terhenti — menyambung ulang dalam 5 detik...")
            time.sleep(5.0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Unified Bot MT5 CLI Launcher")
    parser.add_argument("--mode", choices=("train", "backtest", "live"), required=True)
    parser.add_argument("--symbol", default="EURUSD")
    parser.add_argument("--csv", default=None, help="Path to MT5 exported CSV/TSV")
    parser.add_argument("--model-path", default="models/mt5_alpha.pkl")
    parser.add_argument("--htf-rule", default="4h")
    parser.add_argument(
        "--min-conf",
        type=float,
        default=0.38,
        help="Min calibrated P(TP before SL). Break-even for the 2:1 barrier is ~0.333; use break-even + margin.",
    )
    parser.add_argument("--initial-cash", type=float, default=10_000.0)
    parser.add_argument("--margin-rate", type=float, default=0.005)
    parser.add_argument("--adapter", choices=("gateway", "direct"), default="gateway")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=18812)
    parser.add_argument("--token", default="")
    parser.add_argument("--login", type=int, default=0)
    parser.add_argument("--password", default="")
    parser.add_argument("--server", default="")
    parser.add_argument("--tf-seconds", type=int, default=300)
    parser.add_argument("--tf-label", default="M5")
    parser.add_argument("--risk-pct", type=float, default=0.01)
    parser.add_argument("--max-spread", type=float, default=2.5)
    parser.add_argument("--profit-target-usd", type=float, default=None, help="Auto close-all & stop when profit reaches this account-currency amount")
    parser.add_argument("--profit-target-pct", type=float, default=None, help="Auto close-all & stop when profit reaches this fraction (e.g. 0.05 = 5%%)")
    parser.add_argument("--per-trade-tp-usd", type=float, default=None, help="Auto close open trade at +USD profit and keep bot running continuously")
    parser.add_argument("--max-trades", type=int, default=None, help="Auto stop after N executed trades")
    parser.add_argument("--eval-every-s", type=float, default=None, help="Also evaluate live forming candle every N seconds")
    parser.add_argument("--signal-mode", choices=("auto", "ema"), default="auto", help="auto=Direct DualSide ML, ema=EMA12/26+RSI primary gate")
    parser.add_argument("--cost-pct", type=float, default=0.00007, help="Round-trip spread/cost fraction for barrier labeling")
    parser.add_argument("--log-file", default="logs/mt5_live.log", help="Path to live rotating log file")
    parser.add_argument("--fixed-lot", type=float, default=None, help="Always trade this exact lot (e.g. 0.01); disables percent sizing")
    parser.add_argument("--max-risk-usd", type=float, default=None, help="Skip entry if SL distance x lot would lose more than this many account USD")
    parser.add_argument("--sl-atr", type=float, default=1.0, help="SL in ATR multiples (must match training label: 1.0)")
    parser.add_argument("--tp-atr", type=float, default=2.0, help="TP in ATR multiples (must match training label: 2.0)")
    parser.add_argument("--partial-rr", type=float, default=1.0, help="Close half of the lot at +N R (0=off; needs lot >= 0.02)")
    parser.add_argument("--max-hold-bars", type=int, default=12, help="Time-stop: close after N bars (0=off). 12 = training horizon")
    parser.add_argument("--warmup-bars", type=int, default=1500, help="Closed MT5 bars kept for features (HTF indicators need history)")
    parser.add_argument("--server-utc-offset", type=int, default=None, help="Broker server clock offset vs UTC in hours (default: auto-detect)")
    parser.add_argument("--poll-s", type=float, default=0.5, help="Tick polling interval in seconds")
    parser.add_argument("--allow-high-risk", action="store_true", help="Allow --risk-pct above 0.10 (10%% of equity per trade)")
    parser.add_argument("--resample", default=None, help="Resample training/backtest CSV (e.g. 4h)")
    parser.add_argument("--cross-csvs", nargs="*", default=[], help="Cross-asset CSVs for training/backtest")
    parser.add_argument("--cross-symbols", default="", help="Optional live MT5 ref mapping (e.g. GBPUSD:GBPUSD,USDJPY:USDJPY,GOLD:XAUUSD)")
    parser.add_argument("--min-expected-r", type=float, default=0.0, help="Require E[R] >= N when ExpectedR head is present (-100=off)")
    parser.add_argument("--keep-awake", action=argparse.BooleanOptionalAction, default=True, help="Keep macOS awake via caffeinate while live bot runs")
    parser.add_argument("--auto-reconnect", action=argparse.BooleanOptionalAction, default=True, help="Auto-reconnect if MT5 disconnects before target/max-trades")
    parser.add_argument("--daily-loss-pct", type=float, default=0.03, help="Daily drawdown limit fraction before REDUCING state")
    parser.add_argument("--session-start-utc", type=int, default=7, help="Trading session start hour (UTC)")
    parser.add_argument("--session-end-utc", type=int, default=20, help="Trading session end hour (UTC; 24 with start=0 for 24h)")
    parser.add_argument("--news-blackout", action=argparse.BooleanOptionalAction, default=True, help="Block entries around recurring NFP/CPI/FOMC/ECB/BoE / CSV news events")
    parser.add_argument("--news-mins", type=int, default=20, help="Minutes before/after news event to block new entries")
    parser.add_argument("--news-csv", default=None, help="Optional CSV of high-impact news timestamps")
    parser.add_argument("--tca-log", default="logs/tca_trades.csv", help="CSV path for live TCA execution/slippage telemetry")
    parser.add_argument("--drift-guard", action=argparse.BooleanOptionalAction, default=True, help="Enable online PSI feature drift guard")
    parser.add_argument("--regime-guard", action=argparse.BooleanOptionalAction, default=True, help="Enable causal Online HMM regime guard")
    parser.add_argument("--kelly-sizing", action=argparse.BooleanOptionalAction, default=False, help="Enable Fractional Kelly + Volatility-Targeted sizing when fixed-lot is unset")
    parser.add_argument("--kelly-fraction", type=float, default=0.25, help="Fraction of full Kelly criterion (default 0.25)")
    parser.add_argument("--max-usd-exposure", type=float, default=1.5, help="Max combined directional USD exposure across pairs (0=off)")
    args = parser.parse_args()
    if args.mode == "live" and args.fixed_lot is None and args.risk_pct > 0.10 and not args.allow_high_risk:
        parser.error(
            f"--risk-pct {args.risk_pct} = {args.risk_pct:.0%} of equity lost per trade if SL hits. "
            "Use --fixed-lot 0.01 (recommended for small accounts) or a value <= 0.10, or add --allow-high-risk."
        )

    if args.mode == "train":
        cmd_train(args)
    elif args.mode == "backtest":
        cmd_backtest(args)
    else:
        cmd_live(args)


if __name__ == "__main__":
    main()
