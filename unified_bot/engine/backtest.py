"""BacktestEngine, MultiAssetBacktestEngine, and BarConsolidator
(from Backtesting.py, Lean TimeSlice/Consolidator, and NautilusTrader).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import pandas as pd

from unified_bot.core.bus import MessageBus
from unified_bot.core.cache import Cache
from unified_bot.core.clock import VirtualClock
from unified_bot.core.events import Bar, Instrument, Trade
from unified_bot.engine.broker import SimulatedBroker
from unified_bot.engine.strategy import DataView, Strategy
from unified_bot.framework.models import FrameworkRunner
from unified_bot.research.metrics import compute_metrics
from unified_bot.risk.engine import RiskConfig, RiskEngine


@dataclass
class BacktestResult:
    equity_curve: pd.Series
    trades: list[Trade]
    close: pd.Series | None
    cache: Cache

    def stats(self, periods_per_year: float = 252.0) -> pd.Series:
        return compute_metrics(
            self.equity_curve,
            self.trades,
            close=self.close,
            periods_per_year=periods_per_year,
        )

    def trades_df(self) -> pd.DataFrame:
        """Return per-trade BUY/SELL profit & details as a DataFrame."""
        rows = [
            {
                "symbol": t.symbol,
                "side": t.side.value,
                "size": t.size,
                "entry_bar": t.entry_bar,
                "exit_bar": t.exit_bar,
                "entry_price": t.entry_price,
                "exit_price": t.exit_price,
                "commission": t.commission,
                "pnl": t.pnl,
                "return_pct": t.return_pct * 100.0,
                "tag": t.tag,
            }
            for t in self.trades
            if not t.is_open
        ]
        return pd.DataFrame(rows)

    def side_summary(self) -> pd.DataFrame:
        """Return profit breakdown grouped by BUY vs SELL."""
        df = self.trades_df()
        if df.empty:
            return pd.DataFrame(columns=["trades", "win_rate_pct", "total_pnl", "avg_pnl", "total_return_pct"])
        return (
            df.groupby("side")
            .agg(
                trades=("pnl", "count"),
                win_rate_pct=("pnl", lambda s: float((s > 0).mean() * 100.0)),
                total_pnl=("pnl", "sum"),
                avg_pnl=("pnl", "mean"),
                total_return_pct=("return_pct", "sum"),
            )
            .round(4)
        )


class BarConsolidator:
    """Aggregates N lower-timeframe Bars into higher-timeframe Bars (from Lean Consolidator)."""

    def __init__(
        self,
        period_bars: int,
        target_timeframe: str = "HTF",
        on_consolidated: Callable[[Bar], None] | None = None,
    ) -> None:
        if period_bars <= 0:
            raise ValueError("period_bars must be positive")
        self.period_bars = period_bars
        self.target_timeframe = target_timeframe
        self.on_consolidated = on_consolidated
        self._buf: dict[str, list[Bar]] = {}

    def update(self, bar: Bar) -> Bar | None:
        buf = self._buf.setdefault(bar.symbol, [])
        buf.append(bar)
        if len(buf) < self.period_bars:
            return None
        consolidated = Bar(
            symbol=bar.symbol,
            timestamp_ns=buf[-1].timestamp_ns,
            open=buf[0].open,
            high=max(b.high for b in buf),
            low=min(b.low for b in buf),
            close=buf[-1].close,
            volume=sum(b.volume for b in buf),
            timeframe=self.target_timeframe,
        )
        buf.clear()
        if self.on_consolidated is not None:
            self.on_consolidated(consolidated)
        return consolidated


class BacktestEngine:
    """Deterministic event-driven backtester with Nautilus-style queued command drain."""

    def __init__(
        self,
        *,
        initial_cash: float = 10_000.0,
        commission_pct: float = 0.001,
        spread_pct: float = 0.0,
        slippage_pct: float = 0.0,
        volume_impact: float = 0.0,
        hedging: bool = False,
        trade_on_close: bool = False,
        risk_config: RiskConfig | None = None,
    ) -> None:
        self.clock = VirtualClock()
        self.cache = Cache()
        self.bus = MessageBus()
        self.risk_engine = RiskEngine(self.cache, self.clock, config=risk_config)
        self.broker = SimulatedBroker(
            self.cache,
            self.bus,
            self.clock,
            self.risk_engine,
            initial_cash=initial_cash,
            commission_pct=commission_pct,
            spread_pct=spread_pct,
            slippage_pct=slippage_pct,
            volume_impact=volume_impact,
            hedging=hedging,
            trade_on_close=trade_on_close,
        )
        self.bus.register("broker.submit", self._handle_submit)

    def _handle_submit(self, order: object) -> None:
        from unified_bot.core.events import Order

        if isinstance(order, Order):
            self.broker.submit_order(order)

    def run(
        self,
        data: pd.DataFrame,
        strategy: Strategy,
        *,
        symbol: str = "ASSET",
        instrument: Instrument | None = None,
        finalize_trades: bool = True,
    ) -> BacktestResult:
        inst = instrument or Instrument(symbol=symbol)
        self.cache.add_instrument(inst)

        df = data.copy()
        view = DataView(df)
        strategy._bind(self, symbol, view)
        strategy.init()

        warmup = strategy._warmup_bars()
        start = max(1, warmup)
        equity_vals: list[float] = []
        equity_idx: list[object] = []

        o_col = "Open" if "Open" in df.columns else "open"
        h_col = "High" if "High" in df.columns else "high"
        l_col = "Low" if "Low" in df.columns else "low"
        c_col = "Close" if "Close" in df.columns else "close"
        v_col = "Volume" if "Volume" in df.columns else ("volume" if "volume" in df.columns else None)

        for i in range(len(df)):
            row = df.iloc[i]
            ts_ns = int(pd.Timestamp(df.index[i]).value) if isinstance(df.index, pd.DatetimeIndex) else i * 1_000_000_000
            self.clock.advance_time(ts_ns)
            bar = Bar(
                symbol=symbol,
                timestamp_ns=ts_ns,
                open=float(row[o_col]),
                high=float(row[h_col]),
                low=float(row[l_col]),
                close=float(row[c_col]),
                volume=float(row[v_col]) if v_col else 0.0,
            )
            self.cache.add_bar(bar)
            self.broker.process_bar(bar, i)

            if i >= start:
                view._set_length(i + 1)
                strategy._slice_indicators(i + 1)
                strategy.next()
                self.bus.drain_commands()
                if self.broker.trade_on_close:
                    self.broker.process_bar(bar, i)

            acc = self.cache.account()
            equity_vals.append(acc.equity if acc is not None else self.broker.cash)
            equity_idx.append(df.index[i])

        if finalize_trades and len(df) > 0:
            last_close = float(df.iloc[-1][c_col])
            for t in list(self.cache.open_trades(symbol)):
                self.broker._close_trade(t, t.size, last_close, 0.0, len(df) - 1)
            last_bar = self.cache.last_bar(symbol)
            if last_bar is not None:
                self.broker._update_account(last_bar)
                acc = self.cache.account()
                if acc is not None:
                    equity_vals[-1] = acc.equity

        equity_series = pd.Series(equity_vals, index=equity_idx, name="Equity")
        all_trades = self.cache.closed_trades(symbol) + self.cache.open_trades(symbol)
        return BacktestResult(
            equity_curve=equity_series,
            trades=all_trades,
            close=df[c_col],
            cache=self.cache,
        )


class MultiAssetBacktestEngine:
    """Synchronized TimeSlice multi-asset backtester driving Lean's FrameworkRunner."""

    def __init__(
        self,
        *,
        initial_cash: float = 100_000.0,
        commission_pct: float = 0.001,
        spread_pct: float = 0.0,
        slippage_pct: float = 0.0,
        risk_config: RiskConfig | None = None,
    ) -> None:
        self.clock = VirtualClock()
        self.cache = Cache()
        self.bus = MessageBus()
        self.risk_engine = RiskEngine(self.cache, self.clock, config=risk_config)
        self.broker = SimulatedBroker(
            self.cache,
            self.bus,
            self.clock,
            self.risk_engine,
            initial_cash=initial_cash,
            commission_pct=commission_pct,
            spread_pct=spread_pct,
            slippage_pct=slippage_pct,
        )
        self.bus.register("broker.submit", self._handle_submit)

    def _handle_submit(self, order: object) -> None:
        from unified_bot.core.events import Order

        if isinstance(order, Order):
            self.broker.submit_order(order)

    def run(
        self,
        data_by_symbol: dict[str, pd.DataFrame],
        runner: FrameworkRunner,
        *,
        instruments: dict[str, Instrument] | None = None,
        finalize_trades: bool = True,
    ) -> BacktestResult:
        for sym in data_by_symbol:
            inst = instruments[sym] if (instruments and sym in instruments) else Instrument(symbol=sym)
            self.cache.add_instrument(inst)

        all_timestamps = sorted(set().union(*(df.index for df in data_by_symbol.values())))
        equity_vals: list[float] = []

        for step_idx, ts in enumerate(all_timestamps):
            ts_ns = int(pd.Timestamp(ts).value) if isinstance(ts, pd.Timestamp) else step_idx * 1_000_000_000
            self.clock.advance_time(ts_ns)
            slice_bars: dict[str, Bar] = {}

            for sym, df in data_by_symbol.items():
                if ts not in df.index:
                    continue
                row = df.loc[ts]
                o_col = "Open" if "Open" in df.columns else "open"
                h_col = "High" if "High" in df.columns else "high"
                l_col = "Low" if "Low" in df.columns else "low"
                c_col = "Close" if "Close" in df.columns else "close"
                v_col = "Volume" if "Volume" in df.columns else ("volume" if "volume" in df.columns else None)
                bar = Bar(
                    symbol=sym,
                    timestamp_ns=ts_ns,
                    open=float(row[o_col]),
                    high=float(row[h_col]),
                    low=float(row[l_col]),
                    close=float(row[c_col]),
                    volume=float(row[v_col]) if v_col else 0.0,
                )
                self.cache.add_bar(bar)
                self.broker.process_bar(bar, step_idx)
                slice_bars[sym] = bar

            if slice_bars:
                runner.step(slice_bars, self.cache, self.bus, self.clock)
                self.bus.drain_commands()

            acc = self.cache.account()
            equity_vals.append(acc.equity if acc is not None else self.broker.cash)

        if finalize_trades and all_timestamps:
            for t in list(self.cache.open_trades()):
                last_p = self.cache.last_price(t.symbol) or t.entry_price
                self.broker._close_trade(t, t.size, last_p, 0.0, len(all_timestamps) - 1)
            acc = self.cache.account()
            if acc is not None and equity_vals:
                equity_vals[-1] = acc.equity

        equity_series = pd.Series(equity_vals, index=all_timestamps, name="Equity")
        all_trades = self.cache.closed_trades() + self.cache.open_trades()
        return BacktestResult(equity_curve=equity_series, trades=all_trades, close=None, cache=self.cache)
