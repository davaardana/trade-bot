"""Production MT5BotRunner combining LiveEngine, MT5BarBuilder, StreamIndicators,
ML/Meta-Labeling filter, spread/session guards, breakeven, and ATR trailing stops.
"""

from __future__ import annotations

import asyncio
import logging
import math
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import pandas as pd

logger = logging.getLogger("unified_bot.mt5")

from unified_bot.adapters.base import DataClient, ExecutionClient
from unified_bot.adapters.mt5_specs import (
    MT5BarBuilder,
    MT5SymbolProfile,
    calculate_mt5_lot_size,
    get_mt5_symbol_profile,
    validate_mt5_stops,
)
from unified_bot.core.events import Bar, Order, OrderSide, OrderType, Tick, TradingState
from unified_bot.core.result import Ok
from unified_bot.data.connectors import EconomicCalendarFilter
from unified_bot.engine.live import LiveEngine
from unified_bot.indicators.stream import ATRStream
from unified_bot.ml.monitoring import RollingPerformanceMonitor
from unified_bot.risk.engine import RiskConfig
from unified_bot.risk.portfolio import (
    CrossPairExposureGuard,
    LiveTCALogger,
    TCARecord,
    fractional_kelly_lot,
)


@dataclass(frozen=True, slots=True)
class MT5BotConfig:
    symbol: str = "EURUSD"
    timeframe_seconds: int = 300  # M5
    timeframe_label: str = "M5"
    risk_per_trade_pct: float = 0.01
    max_spread_pips: float = 2.5
    session_start_utc_hour: int = 7   # London open
    session_end_utc_hour: int = 20    # NY afternoon
    daily_loss_limit_pct: float = 0.03
    profit_target_usd: float | None = None
    profit_target_pct: float | None = None
    per_trade_tp_usd: float | None = None
    max_trades: int | None = None
    # SL/TP multiples MUST match the Triple-Barrier labels used in training (TP 2.0 ATR : SL 1.0 ATR)
    # so the model's calibrated probability refers to the same trade that is actually opened.
    sl_atr_mult: float = 1.0
    tp_atr_mult: float = 2.0
    breakeven_rr: float = 0.55
    trail_atr_mult: float = 1.5
    atr_period: int = 14
    poll_interval_s: float = 1.0
    eval_forming_every_s: float | None = None
    state_path: str | Path = "mt5_bot_state.json"
    # --- small-account protections ---
    fixed_lot: float | None = None          # e.g. 0.01 -> ignore percent sizing completely
    max_risk_usd: float | None = None       # skip entry if SL distance x lot would lose more than this
    # --- smarter exits ---
    partial_rr: float | None = 1.0          # close part of the position at +1R (needs lot >= 2x min lot)
    partial_fraction: float = 0.5
    max_hold_bars: int | None = 12          # time-stop = label horizon used in training
    # --- candle source ---
    history_bars: int = 1500                # closed MT5 bars kept for feature computation
    server_utc_offset_hours: int | None = None  # None = auto-detect broker server clock offset
    # --- modern telemetry, Kelly sizing & cross-pair exposure ---
    tca_log_path: str | Path | None = "logs/tca_trades.csv"
    use_kelly_sizing: bool = False
    kelly_fraction: float = 0.25
    max_usd_exposure: float | None = 1.5
    exposure_state_path: str | Path = "logs/usd_exposure_state.json"


class MT5BotRunner:
    """High-level MetaTrader 5 live trading bot with built-in institutional guards."""

    def __init__(
        self,
        data_client: DataClient,
        exec_client: ExecutionClient,
        config: MT5BotConfig | None = None,
        *,
        risk_config: RiskConfig | None = None,
        profile: MT5SymbolProfile | None = None,
        calendar_filter: EconomicCalendarFilter | None = None,
    ) -> None:
        self.cfg = config or MT5BotConfig()
        self.profile = profile or get_mt5_symbol_profile(self.cfg.symbol)
        self.calendar_filter = calendar_filter
        self.engine = LiveEngine(
            data_client,
            exec_client,
            risk_config=risk_config or RiskConfig(max_drawdown_pct=self.cfg.daily_loss_limit_pct),
            state_path=self.cfg.state_path,
            poll_interval_s=self.cfg.poll_interval_s,
        )
        self.bar_builder = MT5BarBuilder(
            self.cfg.symbol,
            timeframe_seconds=self.cfg.timeframe_seconds,
            timeframe_label=self.cfg.timeframe_label,
        )
        self.atr_stream = ATRStream(timeperiod=self.cfg.atr_period)
        self._day_start_equity: float | None = None
        self._session_start_equity: float | None = None
        self._current_day: int | None = None
        self._trades_executed: int = 0
        self._last_forming_eval_ns: int = 0
        # ticket -> (side, entry_price, current_sl, current_tp, initial_risk)
        self._active_ticket_stops: dict[str, tuple[OrderSide, float, float, float, float]] = {}
        # ticket -> {open_ns, lots, partial_done}
        self._ticket_meta: dict[str, dict] = {}
        # closed MT5 bars keyed by true-UTC epoch seconds (exactly what the model was trained on)
        self._hist: dict[int, dict] = {}
        self._server_offset_s: int = 0
        self._last_closed_utc: int = 0
        self._pending_close_since: float | None = None
        self._stop_when_flat: bool = False
        self._last_profit_log_ts: float = 0.0
        self.tca_logger: LiveTCALogger | None = (
            LiveTCALogger(self.cfg.tca_log_path) if self.cfg.tca_log_path else None
        )
        self.perf_monitor = RollingPerformanceMonitor()
        self.exposure_guard: CrossPairExposureGuard | None = (
            CrossPairExposureGuard(
                state_path=self.cfg.exposure_state_path,
                max_abs_usd_exposure=self.cfg.max_usd_exposure,
            )
            if self.cfg.max_usd_exposure is not None
            else None
        )
        self._last_signal_meta: dict[str, Any] = {}

    def _refresh_account_equity(self) -> float | None:
        """Fetch latest equity from cache/telemetry or exec_client when available."""
        acc_res = self.engine.exec_client.get_account()
        if isinstance(acc_res, Ok):
            self.engine.cache.update_account(acc_res.value)
            return acc_res.value.equity
        acc = self.engine.cache.account()
        return acc.equity if acc is not None else None

    def _close_all_positions(self, reason: str = "profit_target_reached") -> None:
        """Close all open positions on MT5 and halt further trading."""
        self.engine.risk_engine.set_trading_state(TradingState.HALTED)
        client = getattr(self.engine.exec_client, "client", None)
        if client is not None and hasattr(client, "close_all"):
            try:
                client.close_all(reason=reason)
            except Exception as exc:
                logger.warning("[WARNING] Gagal close_all via gateway: %s", exc)
        else:
            pos_res = self.engine.exec_client.get_positions(self.cfg.symbol)
            if isinstance(pos_res, Ok) and pos_res.value:
                for ticket in list(self._active_ticket_stops):
                    self.engine.exec_client.close_position(ticket)
        self._active_ticket_stops.clear()

    def _check_profit_target(self) -> bool:
        """Return True and stop bot if profit target (USD/Cent or %) is reached."""
        if self.cfg.profit_target_usd is None and self.cfg.profit_target_pct is None and self.cfg.per_trade_tp_usd is None:
            return False
        if self._session_start_equity is None:
            cached_acc = self.engine.cache.account()
            if cached_acc is not None:
                self._session_start_equity = cached_acc.cash if abs(cached_acc.equity - cached_acc.cash) > 1e-6 else cached_acc.equity
        equity = self._refresh_account_equity()
        if equity is None:
            return False
        acc_now = self.engine.cache.account()
        balance = acc_now.cash if acc_now is not None else equity
        floating = equity - balance
        if self._session_start_equity is None:
            self._session_start_equity = balance if abs(floating) > 1e-6 else equity
            return False
        profit = equity - self._session_start_equity
        now_m = time.monotonic()
        srv = getattr(self.engine.exec_client, "server", None)
        telem = getattr(srv, "latest_telemetry", None) if srv is not None else None
        has_open = bool(self._active_ticket_stops) or abs(floating) > 1e-6 or (telem is not None and getattr(telem, "open_positions", 0) > 0)
        if has_open and (now_m - self._last_profit_log_ts) >= 1.0:
            self._last_profit_log_ts = now_m
            if self.cfg.per_trade_tp_usd is not None and self.cfg.profit_target_usd is None:
                tgt_s = f"+${self.cfg.per_trade_tp_usd:.2f}/trade"
            elif self.cfg.profit_target_usd is not None:
                tgt_s = f"+${self.cfg.profit_target_usd:.2f}"
            else:
                tgt_s = "-"
            logger.info(
                "[PROFIT LIVE] Saldo=$%.2f | Ekuitas=$%.2f | Floating=%+.2f USD | Profit Sesi=%+.2f USD (Target=%s)",
                balance,
                equity,
                floating,
                profit,
                tgt_s,
            )
        hit_usd = self.cfg.profit_target_usd is not None and profit >= self.cfg.profit_target_usd
        hit_pct = (
            self.cfg.profit_target_pct is not None
            and self._session_start_equity > 0
            and (profit / self._session_start_equity) >= self.cfg.profit_target_pct
        )
        if hit_usd or hit_pct:
            logger.info(
                "[PROFIT TARGET TERCAPAI] Start=%.4f Equity=%.4f Profit=+%.4f — menutup semua posisi dan menghentikan bot.",
                self._session_start_equity,
                equity,
                profit,
            )
            self._close_all_positions()
            self.engine.stop()
            return True
        return False

    def _apply_exit_rules(self, ticket: str, tick: Tick, profit_dist: float, init_risk: float, meta: dict) -> bool:
        """Time-stop (label horizon) and partial take-profit. Returns True if the ticket was fully closed."""
        if self.cfg.max_hold_bars is not None:
            held_s = (tick.timestamp_ns - meta["open_ns"]) / 1_000_000_000
            if held_s >= self.cfg.max_hold_bars * self.cfg.timeframe_seconds:
                res = self.engine.exec_client.close_position(ticket)
                logger.info(
                    "[TIME STOP] Posisi %s ditutup setelah %d bar tanpa mencapai TP/SL (profit_dist=%.5f) -> %s",
                    ticket,
                    self.cfg.max_hold_bars,
                    profit_dist,
                    "OK" if isinstance(res, Ok) else "GAGAL",
                )
                if isinstance(res, Ok):
                    self._active_ticket_stops.pop(ticket, None)
                    self._ticket_meta.pop(ticket, None)
                    self.engine.cache.position(self.cfg.symbol).size = 0.0
                    return True
        if self.cfg.partial_rr is not None and not meta["partial_done"] and profit_dist >= self.cfg.partial_rr * init_risk:
            meta["partial_done"] = True
            step = self.profile.volume_step
            lots = float(meta["lots"])
            close_vol = round(math.floor(lots * self.cfg.partial_fraction / step + 1e-9) * step, 8)
            if close_vol >= self.profile.volume_min - 1e-12 and (lots - close_vol) >= self.profile.volume_min - 1e-12:
                res = self.engine.exec_client.close_position(ticket, volume=close_vol)
                if isinstance(res, Ok):
                    meta["lots"] = round(lots - close_vol, 8)
                    logger.info("[PARTIAL TP] Tutup %.2f dari %.2f lot @ +1R; sisa %.2f lot jalan terus.", close_vol, lots, meta["lots"])
                else:
                    logger.warning("[WARNING] Partial TP gagal: %s", getattr(res, "error", res))
            else:
                logger.info("[PARTIAL TP] Dilewati: lot %.2f terlalu kecil untuk dibagi (min %.2f).", lots, self.profile.volume_min)
        return False

    def _record_tca_close(self, ticket: str, exit_price: float, reason: str) -> None:
        """Record closed-trade TCA telemetry, update rolling performance, and release USD exposure."""
        stop_info = self._active_ticket_stops.get(ticket)
        meta = self._ticket_meta.get(ticket, {})
        if self.exposure_guard is not None:
            self.exposure_guard.register_close(ticket)
        if stop_info is None:
            return
        side, fill_px, _sl, _tp, init_risk = stop_info
        sig_px = float(meta.get("signal_price", fill_px))
        pip = self.profile.pip_size
        slip_pips = ((fill_px - sig_px) if side is OrderSide.BUY else (sig_px - fill_px)) / max(pip, 1e-9)
        diff = (exit_price - fill_px) if side is OrderSide.BUY else (fill_px - exit_price)
        realized_r = diff / max(init_risk, 1e-9)
        lots = float(meta.get("lots", 0.01))
        pnl_usd = diff * self.profile.contract_size * lots
        expected_r = float(meta.get("expected_r", 0.0))
        self.perf_monitor.record(expected_r, realized_r)
        if self.tca_logger is not None:
            self.tca_logger.log_trade(
                TCARecord(
                    timestamp_utc=datetime.now(timezone.utc).isoformat(),
                    ticket=str(ticket),
                    symbol=self.cfg.symbol,
                    side=side.value,
                    lot=lots,
                    signal_price=sig_px,
                    fill_price=fill_px,
                    slippage_pips=slip_pips,
                    spread_pips=float(meta.get("spread_pips", 0.0)),
                    exit_price=exit_price,
                    expected_r=expected_r,
                    realized_r=realized_r,
                    pnl_usd=pnl_usd,
                    regime=str(meta.get("regime", "unknown")),
                    psi_max=float(meta.get("psi_max", 0.0)),
                    exit_reason=reason,
                )
            )

    def _manage_open_trades(self, tick: Tick) -> None:
        """Auto-breakeven, live ATR trailing stop, per-trade USD take-profit, and closed-ticket cleanup."""
        if not self._active_ticket_stops:
            return
        pos = self.engine.cache.position(self.cfg.symbol)
        if pos.is_flat:
            for t, stop_info in list(self._active_ticket_stops.items()):
                exit_px = tick.bid if stop_info[0] is OrderSide.BUY else tick.ask
                self._record_tca_close(t, exit_px, "sl_tp_or_manual")
            self._active_ticket_stops.clear()
            self._ticket_meta.clear()
            return
        if self.cfg.per_trade_tp_usd is not None:
            acc = self.engine.cache.account()
            if acc is not None and (acc.equity - acc.cash) >= self.cfg.per_trade_tp_usd:
                fl = acc.equity - acc.cash
                logger.info(
                    "[TAKE PROFIT TERCAPAI] Floating=%+.2f USD >= target +$%.2f — tutup posisi dan lanjut cari sinyal berikutnya.",
                    fl,
                    self.cfg.per_trade_tp_usd,
                )
                for t, stop_info in list(self._active_ticket_stops.items()):
                    exit_px = tick.bid if stop_info[0] is OrderSide.BUY else tick.ask
                    self._record_tca_close(t, exit_px, "per_trade_tp_usd")
                client = getattr(self.engine.exec_client, "client", None)
                if client is not None and hasattr(client, "close_all"):
                    client.close_all(reason="per_trade_tp_usd")
                else:
                    for t in list(self._active_ticket_stops):
                        self.engine.exec_client.close_position(t)
                self._active_ticket_stops.clear()
                self._ticket_meta.clear()
                self.engine.cache.position(self.cfg.symbol).size = 0.0
                return
        cur_atr = self.atr_stream.value
        for ticket in list(self._active_ticket_stops):
            side, entry, sl, tp, init_risk = self._active_ticket_stops[ticket]
            if init_risk <= 0:
                continue
            cur_px = tick.bid if side is OrderSide.BUY else tick.ask
            profit_dist = (cur_px - entry) if side is OrderSide.BUY else (entry - cur_px)
            meta = self._ticket_meta.get(ticket)
            if meta is not None and self._apply_exit_rules(ticket, tick, profit_dist, init_risk, meta):
                continue
            new_sl = sl

            if profit_dist >= self.cfg.breakeven_rr * init_risk:
                be_level = round(entry + self.profile.point if side is OrderSide.BUY else entry - self.profile.point, self.profile.digits)
                if (side is OrderSide.BUY and be_level > new_sl) or (side is OrderSide.SELL and be_level < new_sl):
                    new_sl = be_level

            if cur_atr is not None and cur_atr > 0 and profit_dist > 0:
                trail_dist = self.cfg.trail_atr_mult * cur_atr
                cand = round(cur_px - trail_dist if side is OrderSide.BUY else cur_px + trail_dist, self.profile.digits)
                if (side is OrderSide.BUY and cand > new_sl) or (side is OrderSide.SELL and cand < new_sl):
                    new_sl = cand

            if abs(new_sl - sl) >= self.profile.point and isinstance(
                validate_mt5_stops(side, tick.bid, tick.ask, new_sl, tp, self.profile.point, self.profile.stops_level_points),
                Ok,
            ):
                res = self.engine.exec_client.modify_sl_tp(ticket, sl=new_sl, tp=tp)
                if isinstance(res, Ok):
                    self._active_ticket_stops[ticket] = (side, entry, new_sl, tp, init_risk)

    def _history_client(self):
        client = getattr(self.engine.data_client, "client", None)
        return client if client is not None and hasattr(client, "get_rates") else None

    def _has_history_source(self) -> bool:
        return self._history_client() is not None and bool(self._hist)

    def _detect_server_offset_s(self, client) -> int:
        """Broker server clock offset vs true UTC (seconds, whole hours) — MT5 candles use server time."""
        if self.cfg.server_utc_offset_hours is not None:
            return int(self.cfg.server_utc_offset_hours) * 3600
        try:
            r = client.get_rates(self.cfg.symbol, timeframe="M1", count=1)
            t_server = int(r[-1]["time"])
            offset_h = int(round((t_server - time.time()) / 3600.0))
            if abs(offset_h) > 6:
                logger.warning("[WARNING] Offset jam server terdeteksi %+d jam (kemungkinan akhir pekan / pasar tutup) — pakai UTC+2 default.", offset_h)
                return 7200
            return offset_h * 3600
        except Exception as exc:
            logger.warning("[WARNING] Gagal deteksi offset jam server MT5 (%s) — dianggap UTC.", exc)
            return 0

    def _store_rate(self, r: dict) -> Bar | None:
        """Store one CLOSED MT5 bar (converted to true UTC). Returns a Bar only if it is new."""
        key = int(r["time"]) - self._server_offset_s
        is_new = key > self._last_closed_utc
        self._hist[key] = {
            "Open": float(r["open"]),
            "High": float(r["high"]),
            "Low": float(r["low"]),
            "Close": float(r["close"]),
            "Volume": float(r.get("volume", r.get("tick_volume", 0.0))),
        }
        if not is_new:
            return None
        self._last_closed_utc = key
        bar = Bar(
            symbol=self.cfg.symbol,
            timestamp_ns=key * 1_000_000_000,
            open=self._hist[key]["Open"],
            high=self._hist[key]["High"],
            low=self._hist[key]["Low"],
            close=self._hist[key]["Close"],
            volume=self._hist[key]["Volume"],
            timeframe=self.cfg.timeframe_label,
        )
        self.engine.cache.add_bar(bar)
        self.atr_stream.update(bar.high, bar.low, bar.close)
        return bar

    def _trim_history(self) -> None:
        extra = len(self._hist) - self.cfg.history_bars
        if extra > 0:
            for k in sorted(self._hist)[:extra]:
                del self._hist[k]

    def _source_tf(self) -> tuple[str, int]:
        """Return (native_mt5_tf, pull_count) for refresh; aggregates non-standard TFs like M3/M10."""
        tf = self.cfg.timeframe_label.upper()
        if tf in {"M2", "M3", "M4"}:
            return "M1", 12
        if tf in {"M10", "M20"}:
            return "M5", 8
        return self.cfg.timeframe_label, 4

    def _uses_m1_aggregation(self) -> bool:
        return self.cfg.timeframe_label.upper() in {"M2", "M3", "M4", "M10", "M20"}

    def _aggregate_m1_rates(self, rates: list[dict]) -> list[dict]:
        """Aggregate native MT5 M1 bars into closed sub-5m (e.g. M3) OHLCV bars."""
        if len(rates) < 2:
            return []
        tf_s = self.cfg.timeframe_seconds
        t_forming = int(rates[-1]["time"])
        buckets: dict[int, dict] = {}
        for r in rates[:-1]:
            t = int(r["time"])
            b = (t // tf_s) * tf_s
            if b + tf_s > t_forming:
                continue
            o, h, l, c = float(r["open"]), float(r["high"]), float(r["low"]), float(r["close"])
            v = float(r.get("volume", r.get("tick_volume", 0.0)))
            if b not in buckets:
                buckets[b] = {"time": b, "open": o, "high": h, "low": l, "close": c, "volume": v}
            else:
                cur = buckets[b]
                cur["high"] = max(cur["high"], h)
                cur["low"] = min(cur["low"], l)
                cur["close"] = c
                cur["volume"] += v
        return [buckets[b] for b in sorted(buckets)]

    def warmup_history(self, count: int = 1500) -> int:
        """Pre-load CLOSED MT5 bars (true UTC, real OHLCV) so ML features match training exactly."""
        client = self._history_client()
        if client is None:
            return 0
        self._server_offset_s = self._detect_server_offset_s(client)
        src_tf, _ = self._source_tf()
        agg_count = count * (2 if src_tf == "M5" and self._uses_m1_aggregation() else 1)
        rates = None
        for n in (agg_count, min(agg_count, 1000), 800, 400, 200):
            try:
                rates = client.get_rates(self.cfg.symbol, timeframe=src_tf, count=n)
                break
            except Exception as exc:
                logger.warning("[WARNING] Gagal tarik %d bar history MT5: %s — coba jumlah lebih kecil.", n, exc)
        if not rates:
            return 0
        closed_rates = self._aggregate_m1_rates(rates) if self._uses_m1_aggregation() else rates[:-1]
        loaded = 0
        for r in closed_rates:  # forming candle is already excluded
            self._store_rate(r)
            loaded += 1
        self._trim_history()
        logger.info(
            "Warmup selesai: %d bar tertutup %s %s dimuat (offset jam server MT5 = UTC%+d%s).",
            loaded,
            self.cfg.symbol,
            self.cfg.timeframe_label,
            self._server_offset_s // 3600,
            ", agregasi dari " + src_tf if self._uses_m1_aggregation() else "",
        )
        return loaded

    def refresh_history(self) -> Bar | None:
        """Pull the newest CLOSED bar from MT5. Returns it only when a brand-new bar appeared."""
        client = self._history_client()
        if client is None:
            return None
        src_tf, pull_n = self._source_tf()
        try:
            rates = client.get_rates(self.cfg.symbol, timeframe=src_tf, count=pull_n)
        except Exception as exc:
            logger.warning("[WARNING] Gagal refresh candle MT5: %s", exc)
            return None
        closed_rates = self._aggregate_m1_rates(rates) if self._uses_m1_aggregation() else rates[:-1]
        newest: Bar | None = None
        for r in closed_rates:
            b = self._store_rate(r)
            if b is not None:
                newest = b
        self._trim_history()
        return newest

    def history_frame(self) -> pd.DataFrame:
        """Closed bars as a UTC-indexed OHLCV DataFrame (same schema/clock as the training CSVs)."""
        keys = sorted(self._hist)
        df = pd.DataFrame([self._hist[k] for k in keys])
        df.index = pd.DatetimeIndex(pd.to_datetime(keys, unit="s"), name="Datetime")
        return df

    def _in_session(self, ts_ns: int) -> bool:
        dt = datetime.fromtimestamp(ts_ns / 1_000_000_000, tz=timezone.utc)
        if self.cfg.session_start_utc_hour <= self.cfg.session_end_utc_hour:
            return self.cfg.session_start_utc_hour <= dt.hour < self.cfg.session_end_utc_hour
        return dt.hour >= self.cfg.session_start_utc_hour or dt.hour < self.cfg.session_end_utc_hour

    def _check_daily_loss(self, ts_ns: int) -> None:
        acc = self.engine.cache.account()
        if acc is None:
            return
        day = datetime.fromtimestamp(ts_ns / 1_000_000_000, tz=timezone.utc).timetuple().tm_yday
        if self._current_day != day:
            self._current_day = day
            self._day_start_equity = acc.equity
            if self.engine.risk_engine.trading_state is TradingState.REDUCING:
                self.engine.risk_engine.set_trading_state(TradingState.ACTIVE)
        if self._day_start_equity and self._day_start_equity > 0:
            dd = (self._day_start_equity - acc.equity) / self._day_start_equity
            if dd >= self.cfg.daily_loss_limit_pct:
                self.engine.risk_engine.set_trading_state(TradingState.REDUCING)

    def submit_signal(
        self,
        direction: int,
        tick: Tick,
        *,
        size_scale: float = 1.0,
        tag: str = "mt5_bot",
    ) -> Order | None:
        """Submit an MT5 order only if all strict safety, spread, session, and stop checks pass."""
        if direction == 0:
            return None
        if self.calendar_filter is not None:
            blk, reason = self.calendar_filter.is_blackout(tick.timestamp_ns)
            if blk:
                logger.warning("[WARNING] %s — tahan BUY/SELL.", reason)
                return None
        if self.engine.risk_engine.trading_state is not TradingState.ACTIVE:
            logger.warning("[WARNING] TradingState=%s — menahan entry BUY/SELL baru.", self.engine.risk_engine.trading_state.value)
            return None
        if not self._in_session(tick.timestamp_ns):
            logger.warning("[WARNING] Di luar jam sesi (%02d:00-%02d:00 UTC) — tahan BUY/SELL.", self.cfg.session_start_utc_hour, self.cfg.session_end_utc_hour)
            return None
        spread = self.profile.spread_pips(tick.bid, tick.ask)
        if spread > self.cfg.max_spread_pips:
            logger.warning("[WARNING] Spread %.2f pips > batas %.2f pips — tahan BUY/SELL.", spread, self.cfg.max_spread_pips)
            return None
        cur_atr = self.atr_stream.value
        if cur_atr is None or cur_atr <= 0:
            logger.warning("[WARNING] ATR belum siap (masih warmup) — tahan BUY/SELL.")
            return None

        acc = self.engine.cache.account()
        equity = acc.equity if acc is not None else 0.0
        side = OrderSide.BUY if direction > 0 else OrderSide.SELL
        if self.exposure_guard is not None:
            allowed, proj_usd = self.exposure_guard.can_open(self.cfg.symbol, side.value)
            if not allowed:
                logger.warning(
                    "[WARNING] USD_EXPOSURE_GUARD: eksposur USD gabungan=%.2f > batas %.2f — tahan %s %s.",
                    proj_usd,
                    self.cfg.max_usd_exposure,
                    side.value,
                    self.cfg.symbol,
                )
                return None
        entry = tick.ask if side is OrderSide.BUY else tick.bid
        sl_dist = self.cfg.sl_atr_mult * cur_atr
        tp_dist = self.cfg.tp_atr_mult * cur_atr
        sl = round(entry - sl_dist if side is OrderSide.BUY else entry + sl_dist, self.profile.digits)
        tp = round(entry + tp_dist if side is OrderSide.BUY else entry - tp_dist, self.profile.digits)

        stop_chk = validate_mt5_stops(side, tick.bid, tick.ask, sl, tp, self.profile.point, self.profile.stops_level_points)
        if not isinstance(stop_chk, Ok):
            logger.warning("[WARNING] Jarak SL/TP ditolak broker (%s) — tahan BUY/SELL.", stop_chk.error.message)
            return None

        if self.cfg.fixed_lot is not None:
            lots = round(min(max(self.cfg.fixed_lot, self.profile.volume_min), self.profile.volume_max), 8)
        elif self.cfg.use_kelly_sizing:
            win_prob = float(self._last_signal_meta.get("win_prob", 0.55))
            payoff_ratio = self.cfg.tp_atr_mult / max(self.cfg.sl_atr_mult, 1e-6)
            tick_val = self.profile.contract_size * self.profile.point
            lots = fractional_kelly_lot(
                equity,
                win_prob,
                payoff_ratio,
                sl_dist,
                self.profile.point,
                tick_val,
                kelly_fraction=self.cfg.kelly_fraction,
                max_risk_pct=self.cfg.risk_per_trade_pct,
                min_lot=self.profile.volume_min,
                max_lot=self.profile.volume_max,
                lot_step=self.profile.volume_step,
            )
        else:
            lots = calculate_mt5_lot_size(
                equity,
                self.cfg.risk_per_trade_pct * max(0.1, min(1.0, size_scale)),
                entry,
                sl,
                self.profile,
            )
        if lots <= 0:
            logger.warning("[WARNING] Lot terhitung < volume_min (%.2f) untuk ekuitas %.2f — tahan BUY/SELL.", self.profile.volume_min, equity)
            return None

        risk_usd = abs(entry - sl) * self.profile.contract_size * lots
        if self.cfg.max_risk_usd is not None and risk_usd > self.cfg.max_risk_usd + 1e-9:
            logger.warning(
                "[WARNING] RISIKO_TERLALU_BESAR: rugi jika SL kena = $%.2f (lot %.2f) > batas $%.2f — tahan BUY/SELL.",
                risk_usd,
                lots,
                self.cfg.max_risk_usd,
            )
            return None
        logger.info("[RISIKO] lot=%.2f | rugi maks jika SL kena = $%.2f | ekuitas=%.2f", lots, risk_usd, equity)

        order = Order(
            symbol=self.cfg.symbol,
            side=side,
            size=lots,
            order_type=OrderType.MARKET,
            sl=sl,
            tp=tp,
            tag=tag,
        )
        self.engine.bus.send("broker.submit", order)
        self.engine.bus.drain_commands()
        if order.broker_ticket is not None:
            self._trades_executed += 1
            fill_px = order.filled_price if order.filled_price is not None else entry
            self._active_ticket_stops[order.broker_ticket] = (side, fill_px, sl, tp, sl_dist)
            self._ticket_meta[order.broker_ticket] = {
                "open_ns": tick.timestamp_ns,
                "lots": lots,
                "partial_done": False,
                "signal_price": entry,
                "spread_pips": spread,
                "expected_r": float(self._last_signal_meta.get("expected_r", 0.0)),
                "regime": str(self._last_signal_meta.get("regime", "unknown")),
                "psi_max": float(self._last_signal_meta.get("psi_max", 0.0)),
            }
            if self.exposure_guard is not None:
                self.exposure_guard.register_open(order.broker_ticket, self.cfg.symbol, side.value)
            logger.info(
                "[ORDER EXECUTED] (%d/%s) %s %s %.2f lot @ %.5f | SL=%.5f TP=%.5f | ticket=%s",
                self._trades_executed,
                self.cfg.max_trades if self.cfg.max_trades is not None else "inf",
                side.value,
                self.cfg.symbol,
                lots,
                fill_px,
                sl,
                tp,
                order.broker_ticket,
            )
            if self.cfg.max_trades is not None and self._trades_executed >= self.cfg.max_trades:
                logger.info(
                    "[MAX TRADES TERCAPAI] %d/%d transaksi dieksekusi — tidak ada entry baru; bot tetap menjaga posisi (SL/TP/break-even/time-stop/target profit) sampai posisi tertutup, lalu berhenti.",
                    self._trades_executed,
                    self.cfg.max_trades,
                )
                self.engine.risk_engine.set_trading_state(TradingState.HALTED)
                self._stop_when_flat = True
        return order

    async def start(
        self,
        on_closed_bar: Callable[[Bar, Tick, MT5BotRunner], int | tuple[int, float, str | None]],
        *,
        max_cycles: int | None = None,
        warmup_bars: int = 1500,
    ) -> None:
        """Run the MT5 live loop with automatic historical warmup.

        ``on_closed_bar(bar, tick, runner)`` returns ``int`` or ``(direction, size_scale, warning)``.
        """
        warmed = False

        def _on_tick(tick: Tick, _streams: object, _eng: LiveEngine) -> None:
            nonlocal warmed
            if not warmed:
                self.warmup_history(warmup_bars)
                warmed = True
            self._check_daily_loss(tick.timestamp_ns)
            if self._check_profit_target():
                return
            self._manage_open_trades(tick)
            if self._stop_when_flat and self.engine.cache.position(self.cfg.symbol).is_flat and not self._active_ticket_stops:
                logger.info("[SELESAI] Semua posisi sudah tertutup setelah batas transaksi tercapai — bot berhenti.")
                self.engine.stop()
                return
            closed_bar = self.bar_builder.on_tick(tick)
            if self._has_history_source():
                # Candle source of truth = MT5's own closed bar (bid-based, real tick volume, UTC-normalised).
                if closed_bar is not None and self._pending_close_since is None:
                    self._pending_close_since = time.monotonic()
                if self._pending_close_since is not None:
                    new_bar = self.refresh_history()
                    if new_bar is not None:
                        self._pending_close_since = None
                        self._last_forming_eval_ns = tick.timestamp_ns
                        self._evaluate_and_trade(new_bar, tick, on_closed_bar)
                    elif time.monotonic() - self._pending_close_since > 45.0:
                        logger.warning("[WARNING] Candle tertutup dari MT5 belum tersedia setelah 45 detik — lewati candle ini.")
                        self._pending_close_since = None
                return
            if closed_bar is not None:
                self.engine.cache.add_bar(closed_bar)
                self.atr_stream.update(closed_bar.high, closed_bar.low, closed_bar.close)
                self._last_forming_eval_ns = tick.timestamp_ns
                self._evaluate_and_trade(closed_bar, tick, on_closed_bar)
            elif self.cfg.eval_forming_every_s is not None:
                forming = self.bar_builder.forming_bar
                elapsed_s = (tick.timestamp_ns - self._last_forming_eval_ns) / 1_000_000_000
                if forming is not None and elapsed_s >= self.cfg.eval_forming_every_s:
                    self._last_forming_eval_ns = tick.timestamp_ns
                    self._evaluate_and_trade(forming, tick, on_closed_bar)

        await self.engine.run([self.cfg.symbol], _on_tick, max_cycles=max_cycles)

    def _evaluate_and_trade(
        self,
        bar: Bar,
        tick: Tick,
        on_bar_fn: Callable[[Bar, Tick, MT5BotRunner], int | tuple[int, float, str | None]],
    ) -> None:
        pos = self.engine.cache.position(self.cfg.symbol)
        if not pos.is_flat:
            return
        res = on_bar_fn(bar, tick, self)
        if isinstance(res, tuple):
            signal, scale, warning = res
        else:
            signal, scale, warning = res, 1.0, None
        if signal == 0 and warning:
            logger.warning("[WARNING] %s", warning)
        elif signal != 0:
            self.submit_signal(signal, tick, size_scale=scale)
