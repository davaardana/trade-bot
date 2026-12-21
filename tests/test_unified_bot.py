"""Comprehensive test suite for unified_bot verifying all 10 synthesized components."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from unified_bot.adapters import MT5DirectAdapter, MT5GatewayAdapter
from unified_bot.core import (
    Bar,
    Cache,
    Direction,
    Err,
    Instrument,
    MessageBus,
    Ok,
    Order,
    OrderSide,
    TradingState,
    VirtualClock,
)
from unified_bot.data import (
    AlphaFeatureGenerator,
    CSZScoreNorm,
    DataHandler,
    DataKey,
    Fillna,
    ZScoreNorm,
    calculate_turbulence,
    resample_ohlcv,
)
from unified_bot.engine import BacktestEngine, SignalStrategy, Strategy, TrailingStrategy
from unified_bot.framework import (
    AlphaModel,
    EqualWeightingPortfolioModel,
    FrameworkRunner,
    Insight,
    MaxDrawdownRiskModel,
)
from unified_bot.indicators import (
    ATRStream,
    EMAStream,
    MACDStream,
    RSIStream,
    SMAStream,
    atr,
    ema,
    get_function_groups,
    get_functions,
    macd,
    rsi,
    sma,
)
from unified_bot.research import VectorizedBacktester
from unified_bot.risk import RiskConfig, RiskEngine, RiskPerTradeSizer
from unified_bot.rl import RLPolicyStrategy, TradingEnv


def _make_ohlcv(n: int = 120, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2025-01-01", periods=n, freq="1h")
    rets = rng.normal(0.0005, 0.01, size=n)
    close = 100.0 * np.cumprod(1.0 + rets)
    open_ = np.roll(close, 1)
    open_[0] = 100.0
    high = np.maximum(open_, close) * (1.0 + rng.uniform(0.001, 0.01, size=n))
    low = np.minimum(open_, close) * (1.0 - rng.uniform(0.001, 0.01, size=n))
    vol = rng.uniform(1000.0, 5000.0, size=n)
    return pd.DataFrame(
        {"Open": open_, "High": high, "Low": low, "Close": close, "Volume": vol},
        index=idx,
    )


def test_core_clock_bus_cache_result() -> None:
    clock = VirtualClock(0)
    fired = []
    clock.set_timer_ns("hb", 1_000, lambda ev: fired.append(ev.trigger_ns))
    clock.advance_time(3_500)
    assert fired == [1_000, 2_000, 3_000]

    bus = MessageBus()
    seen = []
    bus.subscribe("order.*", lambda o: seen.append(o))
    bus.register("exec", lambda cmd: bus.publish("order.done", cmd))
    bus.send("exec", "ord-1")
    assert seen == []  # queued, not re-entrant
    bus.drain_commands()
    assert seen == ["ord-1"]

    res_ok = Ok(42).map(lambda x: x + 1)
    res_err = Err("fail").map(lambda x: x + 1)
    assert isinstance(res_ok, Ok) and res_ok.unwrap() == 43
    assert isinstance(res_err, Err) and res_err.error == "fail"


def test_indicators_batch_streaming_parity() -> None:
    df = _make_ohlcv(80)
    c = df["Close"].to_numpy()
    h = df["High"].to_numpy()
    l = df["Low"].to_numpy()

    assert "RSI" in get_functions()
    assert "Momentum Indicators" in get_function_groups()

    sma_s, sma_b = SMAStream.open_and_fill(c, 10)
    assert np.isclose(sma_s.value, sma_b[-1])
    assert np.isclose(sma_s.peek(c[-1] + 5.0), sma(np.append(c, c[-1] + 5.0), 10)[-1])

    ema_s, ema_b = EMAStream.open_and_fill(c, 10)
    assert np.isclose(ema_s.value, ema_b[-1])

    rsi_s, rsi_b = RSIStream.open_and_fill(c, 14)
    assert np.isclose(rsi_s.value, rsi_b[-1])

    atr_s, atr_b = ATRStream.open_and_fill(h, l, c, 14)
    assert np.isclose(atr_s.value, atr_b[-1])

    m_b, s_b, h_b = macd(c)
    m_stream = MACDStream()
    for val in c:
        m_stream.update(float(val))
    assert m_stream.value is not None
    assert np.isclose(m_stream.value[0], m_b[-1])
    assert np.isclose(m_stream.value[1], s_b[-1])
    assert np.isclose(m_stream.value[2], h_b[-1])


def test_data_handler_alpha_and_resample() -> None:
    df = _make_ohlcv(100)
    alpha = AlphaFeatureGenerator(windows=(5, 10)).transform(df)
    assert "KMID" in alpha.columns and "RSV_10" in alpha.columns

    handler = DataHandler(
        alpha,
        infer_processors=[Fillna(0.0), ZScoreNorm()],
        learn_processors=[CSZScoreNorm()],
        fit_end=df.index[60],
    )
    infer_df = handler.fetch(DataKey.INFER)
    assert not infer_df.isna().any().any()

    resampled = resample_ohlcv(df, "4h")
    assert len(resampled) == len(df)

    rets = pd.DataFrame({"A": df["Close"].pct_change().fillna(0.0), "B": df["Open"].pct_change().fillna(0.0)})
    turb = calculate_turbulence(rets, lookback=30)
    assert len(turb) == len(df)


def test_risk_engine_and_sizer() -> None:
    cache = Cache()
    clock = VirtualClock()
    cache.add_instrument(Instrument(symbol="EURUSD", volume_min=0.01, volume_max=10.0, volume_step=0.01))
    risk = RiskEngine(
        cache,
        clock,
        RiskConfig(max_notional_per_order=5_000.0, max_position_size=2.0, turbulence_threshold=10.0),
    )

    ok_ord = Order(symbol="EURUSD", side=OrderSide.BUY, size=1.0)
    assert isinstance(risk.check_order(ok_ord, ref_price=1.1), Ok)

    risk.update_turbulence(15.0)
    assert risk.trading_state is TradingState.REDUCING
    blocked = Order(symbol="EURUSD", side=OrderSide.BUY, size=0.5)
    assert isinstance(risk.check_order(blocked, ref_price=1.1), Err)

    sizer = RiskPerTradeSizer(risk_pct=0.01)
    qty = sizer.get_size(equity=10_000.0, price=100.0, stop_price=95.0)
    assert np.isclose(qty, 20.0)


def test_vectorized_backtester_sweep() -> None:
    df = _make_ohlcv(120)
    close = df["Close"]
    entries = pd.DataFrame(
        {
            "fast_5": sma(close, 5) > sma(close, 20),
            "fast_10": sma(close, 10) > sma(close, 30),
        },
        index=df.index,
    )
    exits = ~entries
    res = VectorizedBacktester.from_signals(close, entries, exits, sl_stop=0.03, tp_stop=0.06, sl_trail=True)
    stats_df = res.stats()
    assert "fast_5" in stats_df.columns and "Sharpe Ratio" in stats_df.index


def test_event_driven_backtest_engine_and_trailing() -> None:
    df = _make_ohlcv(120)

    class SmaCrossTrailing(TrailingStrategy):
        def init(self) -> None:
            self.fast = self.I(sma, self.data.Close, 5, name="SMA5")
            self.slow = self.I(sma, self.data.Close, 20, name="SMA20")
            self.set_trailing_sl(n_atr=2.0, period=14)

        def next(self) -> None:
            self.update_trailing_stops()
            if self.fast[-1] > self.slow[-1] and self.position.is_flat:
                self.buy(10.0, sl=float(self.data.Close[-1]) * 0.95)
            elif self.fast[-1] < self.slow[-1] and self.position.is_long:
                self.close()

    engine = BacktestEngine(initial_cash=10_000.0, commission_pct=0.001)
    result = engine.run(df, SmaCrossTrailing(), symbol="BTCUSD")
    st = result.stats()
    assert st["# Trades"] >= 1
    assert len(result.equity_curve) == len(df)


def test_lean_five_stage_framework() -> None:
    class MomentumAlpha(AlphaModel):
        def update(self, bars: dict[str, Bar], cache: Cache, clock: VirtualClock) -> list[Insight]:
            out = []
            for sym, bar in bars.items():
                direction = Direction.UP if bar.close >= bar.open else Direction.DOWN
                out.append(Insight(sym, direction, period_ns=10_000, created_ns=clock.timestamp_ns(), source_model="mom"))
            return out

    cache = Cache()
    bus = MessageBus()
    clock = VirtualClock(100)
    submitted: list[Order] = []
    bus.register("broker.submit", lambda o: submitted.append(o))

    from unified_bot.core import AccountState

    cache.update_account(AccountState(cash=10_000.0, initial_cash=10_000.0, equity=10_000.0))
    bar = Bar("AAPL", 100, 100.0, 102.0, 99.0, 101.0)
    cache.add_bar(bar)

    runner = FrameworkRunner(
        alpha=MomentumAlpha(),
        portfolio=EqualWeightingPortfolioModel(),
        risk=MaxDrawdownRiskModel(0.05),
    )
    orders = runner.step({"AAPL": bar}, cache, bus, clock)
    bus.drain_commands()
    assert len(orders) == 1 and len(submitted) == 1
    assert submitted[0].symbol == "AAPL"


def test_finrl_trading_env_and_strategy_bridge() -> None:
    df = _make_ohlcv(60)
    prices = df["Close"].to_numpy()[:, None]
    tech = AlphaFeatureGenerator(windows=(5,)).transform(df).fillna(0.0).to_numpy()
    turb = np.zeros(len(df))
    turb[30:] = 999.0  # trigger circuit breaker from day 30 onward

    env = TradingEnv(prices, tech, turb, turbulence_threshold=50.0)
    obs, _ = env.reset()
    assert obs.ndim == 1
    for _ in range(35):
        obs, reward, done, _, info = env.step(np.array([1.0]))
    assert env.stocks[0] == 0.0  # liquidated at turbulence spike

    strat = RLPolicyStrategy(lambda o: 0.5, tech, max_position=5.0)
    res = BacktestEngine(initial_cash=10_000.0).run(df, strat, symbol="SPY")
    assert len(res.equity_curve) == len(df)


def test_mt5_adapters_boundary_results() -> None:
    gw = MT5GatewayAdapter()
    assert isinstance(gw.get_account(), Err)  # disconnected returns explicit Err

    direct = MT5DirectAdapter(12345, "pass", "Demo-Server")
    assert isinstance(direct.get_account(), Err)


def test_dual_side_ml_mtf_intermarket_and_calendar() -> None:
    from unified_bot.data import EconomicCalendarFilter, add_htf_features, add_intermarket_features
    from unified_bot.ml import DualSideEnsembleModel, MetaLabelingFilter, label_dual_side

    df = _make_ohlcv(160)
    feats = AlphaFeatureGenerator(windows=(5, 10)).transform(df)
    feats = add_htf_features(df, feats, rule="4h")
    feats = add_intermarket_features(df, feats, {"REF": _make_ohlcv(160, seed=99)})
    assert "HTF_4h_TREND" in feats.columns and "IM_REF_CORR" in feats.columns

    dual = label_dual_side(df)
    model = DualSideEnsembleModel(top_k_features=12).fit(feats, dual["label_long"], dual["label_short"])
    p_l, p_s, _, _ = model.predict_sides(feats.iloc[[-1]])
    assert 0.0 <= float(p_l[0]) <= 1.0 and 0.0 <= float(p_s[0]) <= 1.0

    filt = MetaLabelingFilter(model, min_confidence=0.99)
    side, _ = filt.filter_and_size(1, feats.iloc[[-1]])
    assert side == 0 and filt.last_warning is not None

    cal = EconomicCalendarFilter(before_minutes=15, after_minutes=15)
    cal.add_events_iso(["2026-12-06T02:00:00Z"])
    ev_ns = int(pd.Timestamp("2026-12-06T02:10:00Z").value)
    blk, reason = cal.is_blackout(ev_ns)
    assert blk and reason is not None


def test_mt5_runner_profit_target_auto_stop() -> None:
    import asyncio
    from unified_bot.adapters import MT5BotConfig, MT5BotRunner
    from unified_bot.adapters.base import DataClient, ExecutionClient
    from unified_bot.core import AccountState, Tick

    class FakeClient(DataClient, ExecutionClient):
        def __init__(self) -> None:
            self.equities = [100.0, 100.05, 100.15]
            self.idx = 0
            self.closed_called = False

        def connect(self):
            return Ok(None)

        def disconnect(self) -> None:
            pass

        def get_instrument(self, symbol: str):
            return Ok(Instrument(symbol=symbol))

        def get_tick(self, symbol: str):
            return Ok(Tick(symbol=symbol, timestamp_ns=1_700_000_000_000_000_000, bid=1.0850, ask=1.0851))

        def get_account(self):
            eq = self.equities[min(self.idx, len(self.equities) - 1)]
            self.idx += 1
            return Ok(AccountState(cash=100.0, initial_cash=100.0, equity=eq))

        def submit_order(self, order: Order):
            return Ok(order)

        def modify_sl_tp(self, ticket: str, sl: float | None = None, tp: float | None = None):
            return Ok(None)

        def close_position(self, ticket: str, volume: float | None = None):
            self.closed_called = True
            return Ok(None)

        def get_positions(self, symbol: str | None = None):
            from unified_bot.core import Position
            return Ok([Position(symbol="EURUSD", size=0.01, avg_entry_price=1.0850)])

    fake = FakeClient()
    runner = MT5BotRunner(
        fake,
        fake,
        config=MT5BotConfig(symbol="EURUSD", profit_target_usd=0.13, poll_interval_s=0.01, tca_log_path=None, max_usd_exposure=None),
    )
    runner._active_ticket_stops["1001"] = (OrderSide.BUY, 1.0850, 1.0800, 1.0950, 0.0050)
    asyncio.run(runner.start(lambda b, t, r: 0, max_cycles=5, warmup_bars=0))
    assert fake.closed_called is True
    assert runner.engine.risk_engine.trading_state is TradingState.HALTED
    assert runner.engine._running is False


def _history_runner(rates_fn):
    from unified_bot.adapters import MT5BotConfig, MT5BotRunner
    from unified_bot.adapters.base import DataClient, ExecutionClient
    from unified_bot.core import Tick

    class FakeGW:
        def get_rates(self, symbol, timeframe="M15", count=200):
            return rates_fn(timeframe, count)

    class FakeClient(DataClient, ExecutionClient):
        def __init__(self) -> None:
            self.client = FakeGW()
            self.closed: list[tuple[str, float | None]] = []

        def connect(self):
            return Ok(None)

        def disconnect(self) -> None:
            pass

        def get_instrument(self, symbol: str):
            return Ok(Instrument(symbol=symbol))

        def get_tick(self, symbol: str):
            return Ok(Tick(symbol=symbol, timestamp_ns=1_699_956_000_000_000_000, bid=1.0850, ask=1.0851))

        def get_account(self):
            from unified_bot.core import AccountState

            return Ok(AccountState(cash=10.0, initial_cash=10.0, equity=10.0))

        def submit_order(self, order: Order):
            order.broker_ticket = "T1"
            return Ok(order)

        def modify_sl_tp(self, ticket: str, sl: float | None = None, tp: float | None = None):
            return Ok(None)

        def close_position(self, ticket: str, volume: float | None = None):
            self.closed.append((ticket, volume))
            return Ok(None)

        def get_positions(self, symbol: str | None = None):
            return Ok([])

    fake = FakeClient()
    cfg = MT5BotConfig(symbol="EURUSD", timeframe_seconds=900, timeframe_label="M15", poll_interval_s=0.01, fixed_lot=0.01, tca_log_path=None, max_usd_exposure=None)
    return fake, MT5BotRunner(fake, fake, config=cfg)


def test_mt5_runner_history_utc_and_closed_bars_only() -> None:
    import time as _time

    import pandas as pd

    base = (int(_time.time()) // 900) * 900 + 7200  # broker clock = UTC+2
    state = {"extra": 0}

    def rates(tf, count):
        if tf == "M1":
            return [{"time": int(_time.time()) + 7200 - 10, "open": 1, "high": 1, "low": 1, "close": 1, "volume": 1}]
        n = 6 + state["extra"]
        return [
            {"time": base + 900 * state["extra"] - 900 * (n - 1 - i), "open": 1.0 + i * 1e-4, "high": 1.001 + i * 1e-4, "low": 0.999 + i * 1e-4, "close": 1.0005 + i * 1e-4, "volume": 100 + i}
            for i in range(n)
        ]

    _, runner = _history_runner(rates)
    assert runner.warmup_history(1500) == 5  # the 6th (forming) candle is excluded
    assert runner._server_offset_s == 7200
    df = runner.history_frame()
    assert len(df) == 5
    assert df.index[-1] == pd.Timestamp(base - 7200 - 900, unit="s")  # converted to true UTC
    assert list(df.columns) == ["Open", "High", "Low", "Close", "Volume"]
    assert runner.refresh_history() is None  # nothing new closed yet
    state["extra"] = 1  # a new candle closed (previously forming one is now complete)
    newest = runner.refresh_history()
    assert newest is not None and runner.refresh_history() is None


def test_mt5_runner_fixed_lot_and_usd_risk_cap() -> None:
    from unified_bot.core import Tick
    from unified_bot.adapters import MT5BotConfig, MT5BotRunner
    from unified_bot.core import AccountState

    fake, _ = _history_runner(lambda tf, n: [])
    for cap, expect_order in ((0.50, False), (5.00, True)):
        cfg = MT5BotConfig(symbol="EURUSD", timeframe_seconds=900, timeframe_label="M15", fixed_lot=0.01, max_risk_usd=cap, poll_interval_s=0.01, tca_log_path=None, max_usd_exposure=None)
        runner = MT5BotRunner(fake, fake, config=cfg)
        for i in range(30):  # ATR ~ 0.0010 -> SL = 1 ATR -> ~$1.00 at 0.01 lot
            runner.atr_stream.update(1.0010 + i * 1e-6, 1.0000 + i * 1e-6, 1.0005 + i * 1e-6)
        runner.engine.cache.update_account(AccountState(cash=10.0, initial_cash=10.0, equity=10.0))
        tick = Tick(symbol="EURUSD", timestamp_ns=1_699_956_000_000_000_000, bid=1.0850, ask=1.08507)
        order = runner.submit_signal(1, tick, size_scale=1.0)
        assert (order is not None) is expect_order
        if order is not None:
            assert abs(order.size - 0.01) < 1e-9  # never more than the fixed lot, regardless of scale


def test_mt5_runner_time_stop_and_partial_exit() -> None:
    from unified_bot.core import Tick

    _, runner = _history_runner(lambda tf, n: [])
    fake = runner.engine.exec_client
    # time-stop after max_hold_bars (12) x 900 s
    meta = {"open_ns": 0, "lots": 0.01, "partial_done": False}
    runner._active_ticket_stops["A"] = (OrderSide.BUY, 1.0, 0.99, 1.02, 0.01)
    runner._ticket_meta["A"] = meta
    tick = Tick(symbol="EURUSD", timestamp_ns=13 * 900 * 1_000_000_000, bid=1.0, ask=1.0001)
    assert runner._apply_exit_rules("A", tick, 0.0, 0.01, meta) is True
    assert ("A", None) in fake.closed and "A" not in runner._active_ticket_stops
    # 0.01 lot cannot be split -> partial skipped, no close call
    fake.closed.clear()
    meta2 = {"open_ns": 0, "lots": 0.01, "partial_done": False}
    early = Tick(symbol="EURUSD", timestamp_ns=900 * 1_000_000_000, bid=1.0, ask=1.0001)
    assert runner._apply_exit_rules("B", early, 0.02, 0.01, meta2) is False and fake.closed == []
    # 0.04 lot -> closes 0.02 at +1R
    meta3 = {"open_ns": 0, "lots": 0.04, "partial_done": False}
    assert runner._apply_exit_rules("C", early, 0.02, 0.01, meta3) is False
    assert fake.closed == [("C", 0.02)] and abs(meta3["lots"] - 0.02) < 1e-9


def test_htf_features_are_alive_and_lookahead_free() -> None:
    import numpy as np
    import pandas as pd

    from unified_bot.data import AlphaFeatureGenerator, add_htf_features

    rng = np.random.default_rng(7)
    idx = pd.date_range("2026-01-01", periods=900, freq="15min")
    close = 1.08 * np.cumprod(1.0 + rng.normal(0, 0.0006, size=900))
    df = pd.DataFrame(
        {"Open": np.roll(close, 1), "High": close * 1.0004, "Low": close * 0.9996, "Close": close, "Volume": rng.uniform(100, 500, 900)},
        index=idx,
    )
    gen = AlphaFeatureGenerator(windows=(5, 10, 20))
    full = add_htf_features(df, gen.transform(df), rule="4h")
    assert (full["HTF_4h_TREND"] != 0).mean() > 0.5  # trend feature must not be dead
    cut = df.iloc[:-37]
    part = add_htf_features(cut, gen.transform(cut), rule="4h")
    cols = [c for c in full.columns if c.startswith("HTF")]
    assert float((full.loc[part.index, cols] - part[cols]).abs().max().max()) == 0.0  # no future leakage


def test_dual_head_expected_r_and_live_reconcile_flat() -> None:
    import numpy as np
    import pandas as pd

    from unified_bot.adapters.base import DataClient, ExecutionClient
    from unified_bot.core import AccountState, Instrument, Order, OrderSide, Position, Tick
    from unified_bot.engine import LiveEngine
    from unified_bot.ml import DualSideEnsembleModel, MetaLabelingFilter

    rng = np.random.default_rng(11)
    n = 300
    x = pd.DataFrame({"f1": rng.normal(0, 1, n), "f2": rng.normal(0, 1, n)})
    y_l = (x["f1"] > 0.2).astype(int)
    y_s = (x["f1"] < -0.2).astype(int)
    # Give long negative realized R on training so ExpectedRModel predicts < 0
    r_l = np.full(n, -0.4, dtype=float)
    r_s = np.where(y_s > 0, 1.2, -0.4)
    mdl = DualSideEnsembleModel(top_k_features=2).fit(x, y_l, y_s, r_long=r_l, r_short=r_s)
    assert mdl.predict_expected_r(x.iloc[[-1]]) is not None
    flt = MetaLabelingFilter(mdl, min_confidence=0.10, min_expected_r=0.0)
    probe = pd.DataFrame({"f1": [3.0], "f2": [0.0]})
    side, _ = flt.filter_and_size(1, probe)
    assert side == 0 and flt.last_warning is not None and "NEGATIVE_EXPECTED_R" in flt.last_warning

    class ReconcileFake(DataClient, ExecutionClient):
        def __init__(self) -> None:
            self.open_pos: list[Position] = [Position(symbol="EURUSD", size=0.01, avg_entry_price=1.08)]

        def connect(self):
            return Ok(None)

        def disconnect(self) -> None:
            pass

        def get_instrument(self, symbol: str):
            return Ok(Instrument(symbol=symbol))

        def get_tick(self, symbol: str):
            return Ok(Tick(symbol=symbol, timestamp_ns=1_700_000_000_000_000_000, bid=1.08, ask=1.0801))

        def get_account(self):
            return Ok(AccountState(cash=10.0, initial_cash=10.0, equity=10.0))

        def submit_order(self, order: Order):
            order.broker_ticket = "X1"
            order.filled_size = order.size
            order.filled_price = 1.08
            return Ok(order)

        def modify_sl_tp(self, ticket: str, sl: float | None = None, tp: float | None = None):
            return Ok(None)

        def close_position(self, ticket: str, volume: float | None = None):
            return Ok(None)

        def get_positions(self, symbol: str | None = None):
            return Ok(list(self.open_pos))

    rc = ReconcileFake()
    eng = LiveEngine(rc, rc)
    eng.reconcile(["EURUSD"])
    assert not eng.cache.position("EURUSD").is_flat
    rc.open_pos.clear()
    eng.reconcile(["EURUSD"])
    assert eng.cache.position("EURUSD").is_flat


def test_cli_keep_awake_helper_and_reconcile_script() -> None:
    import sys
    from pathlib import Path

    scripts_dir = str(Path(__file__).resolve().parents[1] / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import run_mt5_bot

    with run_mt5_bot._keep_awake_macos(enabled=False) as proc:
        assert proc is None
    with run_mt5_bot._keep_awake_macos(enabled=True) as proc:
        if proc is not None:
            assert proc.poll() is None
    if proc is not None:
        assert proc.poll() is not None  # cleanly terminated on exit


def test_mt5_runner_per_trade_tp_usd_keeps_running() -> None:
    from unified_bot.adapters import MT5BotConfig, MT5BotRunner
    from unified_bot.core import AccountState, Tick

    fake, _ = _history_runner(lambda tf, n: [])
    cfg = MT5BotConfig(symbol="EURUSD", per_trade_tp_usd=0.10, poll_interval_s=0.01, tca_log_path=None, max_usd_exposure=None)
    runner = MT5BotRunner(fake, fake, config=cfg)
    runner.engine.cache.update_account(AccountState(cash=9.35, initial_cash=9.35, equity=9.46))
    runner.engine.cache.position("EURUSD").size = 0.01
    runner._active_ticket_stops["T1"] = (OrderSide.BUY, 1.07, 1.065, 1.08, 0.005)
    tick = Tick(symbol="EURUSD", timestamp_ns=1_700_000_000_000_000_000, bid=1.071, ask=1.0711)
    runner._manage_open_trades(tick)
    assert ("T1", None) in fake.closed
    assert runner.engine.cache.position("EURUSD").is_flat
    assert runner.engine.risk_engine.trading_state is TradingState.ACTIVE  # keeps running!


def test_mt5_runner_m3_aggregated_from_m1() -> None:
    from unified_bot.adapters import MT5BotConfig, MT5BotRunner

    # 7 M1 bars: 00:00..00:06 (00:06 is forming -> only 00:00..00:02 and 00:03..00:05 are closed M3 buckets)
    m1 = [
        {"time": 60 * i, "open": 1.0 + i * 0.001, "high": 1.005 + i * 0.001, "low": 0.995, "close": 1.002 + i * 0.001, "volume": 10}
        for i in range(7)
    ]
    fake, _ = _history_runner(lambda tf, n: m1)
    cfg = MT5BotConfig(symbol="EURUSD", timeframe_seconds=180, timeframe_label="M3", server_utc_offset_hours=0, tca_log_path=None, max_usd_exposure=None)
    runner = MT5BotRunner(fake, fake, config=cfg)
    assert runner.warmup_history(100) == 2
    df = runner.history_frame()
    assert len(df) == 2
    assert df["Volume"].iloc[0] == 30.0  # 3 M1 bars summed
    assert abs(df["Open"].iloc[0] - 1.0) < 1e-9
    assert abs(df["Close"].iloc[0] - 1.004) < 1e-9


def test_lightgbm_double_ensemble_and_nfp_calendar() -> None:
    import numpy as np
    import pandas as pd

    from unified_bot.data import EconomicCalendarFilter
    from unified_bot.ml import DualSideEnsembleModel

    cal = EconomicCalendarFilter(before_minutes=20, after_minutes=20)
    cal.add_recurring_nfp_blackouts(2026, 12)  # Dec 4, 2026 13:30 UTC (First Friday)
    blk, reason = cal.is_blackout(int(pd.Timestamp("2026-12-04 13:35:00", tz="UTC").timestamp() * 1e9))
    assert blk and reason is not None
    ok_blk, _ = cal.is_blackout(int(pd.Timestamp("2026-12-04 15:00:00", tz="UTC").timestamp() * 1e9))
    assert not ok_blk

    rng = np.random.default_rng(23)
    n = 320
    x = pd.DataFrame({f"f{i}": rng.normal(0, 1, n) for i in range(8)})
    y_l = (x["f0"] + 0.5 * x["f1"] > 0.2).astype(int)
    y_s = (x["f0"] + 0.5 * x["f1"] < -0.2).astype(int)
    r_l = np.where(y_l > 0, 1.5, -0.8)
    r_s = np.where(y_s > 0, 1.5, -0.8)
    mdl = DualSideEnsembleModel(top_k_features=8).fit(x, y_l, y_s, r_long=r_l, r_short=r_s)
    assert mdl.er_long_model is not None and mdl.er_long_model._hgb2 is not None
    er_l, er_s = mdl.predict_expected_r(x.tail(5))
    assert np.all(np.isfinite(er_l)) and np.all(np.isfinite(er_s))


def test_modern_monitoring_tca_kelly_exposure_and_macro_news(tmp_path: Path) -> None:
    import numpy as np
    import pandas as pd

    from unified_bot.data import EconomicCalendarFilter
    from unified_bot.ml.models import ConformalPredictor
    from unified_bot.ml.monitoring import (
        FeatureDriftMonitor,
        OnlineHMMRegimeFilter,
        RollingPerformanceMonitor,
    )
    from unified_bot.risk.portfolio import (
        CrossPairExposureGuard,
        LiveTCALogger,
        TCARecord,
        fractional_kelly_lot,
    )

    rng = np.random.default_rng(99)
    n = 200
    x_train = pd.DataFrame(
        {
            "GK_VOL": rng.normal(0.001, 0.0002, n),
            "ADX_14": rng.uniform(0.1, 0.5, n),
            "CHOP_14": rng.uniform(0.3, 0.7, n),
            "f0": rng.normal(0.0, 1.0, n),
        }
    )
    # 1. PSI Drift Monitor
    mon = FeatureDriftMonitor(max_features=4).fit(x_train)
    ok_st = mon.check_drift(x_train.tail(50))
    assert ok_st.level == "ok" and ok_st.action == "none"
    x_shifted = x_train.copy()
    x_shifted["f0"] = x_shifted["f0"] + 5.0
    crit_st = mon.check_drift(x_shifted)
    assert crit_st.level == "critical" and crit_st.action == "pause"

    # 2. Rolling Performance Monitor
    perf = RollingPerformanceMonitor(window=15, min_trades=12, min_avg_r=-0.25)
    for _ in range(12):
        perf.record(0.20, -0.50)
    assert perf.status().degraded is True

    # 3. Causal Online HMM Regime Filter
    hmm = OnlineHMMRegimeFilter().fit(x_train)
    probs = hmm.filter_proba(x_train.tail(40))
    assert probs.shape == (40, 3)
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)
    rst = hmm.current_regime(x_train.tail(40))
    assert rst.label in ("calm", "trending", "choppy")

    # 4. Conformal Predictor
    cp = ConformalPredictor(alpha=0.20).fit(np.linspace(0.2, 0.9, 100), (np.arange(100) > 40).astype(int))
    lb, is_pos = cp.predict_bounds(np.array([0.85, 0.15]))
    assert lb.shape == (2,) and bool(is_pos[0]) is True

    # 5. Live TCA Logger + Fractional Kelly + Cross-Pair USD Exposure Guard
    tca = LiveTCALogger(tmp_path / "tca.csv")
    tca.log_trade(
        TCARecord(
            timestamp_utc="2026-12-20T00:00:00+00:00",
            ticket="101",
            symbol="EURUSD",
            side="BUY",
            lot=0.01,
            signal_price=1.0800,
            fill_price=1.0801,
            slippage_pips=1.0,
            spread_pips=1.2,
            exit_price=1.0820,
            expected_r=0.35,
            realized_r=1.80,
            pnl_usd=1.90,
            regime="trending",
            psi_max=0.05,
            exit_reason="tp",
        )
    )
    assert tca.summary()["n_trades"] == 1.0

    lot = fractional_kelly_lot(500.0, win_prob=0.58, payoff_ratio=2.0, stop_dist_price=0.0010, tick_size=0.00001, tick_value_per_lot=1.0)
    assert lot >= 0.01

    guard = CrossPairExposureGuard(state_path=tmp_path / "exp.json", max_abs_usd_exposure=1.5)
    ok1, _ = guard.can_open("EURUSD", "BUY")
    assert ok1
    guard.register_open("t1", "EURUSD", "BUY")
    ok2, proj = guard.can_open("GBPUSD", "BUY")  # net USD = -2.0 -> blocked
    assert not ok2 and proj == -2.0
    guard.register_close("t1")
    ok3, _ = guard.can_open("GBPUSD", "BUY")
    assert ok3

    # 6. Macro News Blackout (FOMC Dec 9, 2026 19:00 UTC)
    cal = EconomicCalendarFilter(before_minutes=20, after_minutes=20)
    cal.add_major_macro_blackouts(2026, 12)
    fomc_blk, _ = cal.is_blackout(int(pd.Timestamp("2026-12-09 19:05:00", tz="UTC").timestamp() * 1e9))
    assert fomc_blk


def test_uniqueness_embargo_dsr_and_volume_bars() -> None:
    import numpy as np
    import pandas as pd

    from unified_bot.data.alpha import build_volume_bars
    from unified_bot.ml.labeling import PurgedWalkForwardCV, compute_sample_uniqueness_weights
    from unified_bot.research.metrics import deflated_sharpe_ratio

    w = compute_sample_uniqueness_weights(100, horizon_bars=12, half_life_frac=0.45)
    assert len(w) == 100 and np.isclose(w.mean(), 1.0, atol=1e-6) and np.all(w > 0)

    cv = PurgedWalkForwardCV(n_splits=4, purge_bars=10, embargo_bars=5, min_train_bars=40)
    splits = list(cv.split(200))
    assert len(splits) == 4
    for tr, te in splits:
        assert te[0] - tr[-1] >= 16  # gap >= purge(10) + embargo(5)

    good_r = np.array([0.8, 1.2, 0.5, 1.5, 0.9, 1.1, 0.7, 1.3, 0.6, 1.0] * 5)
    bad_r = np.array([-0.8, -0.5, 0.1, -0.9, -0.4] * 10)
    assert deflated_sharpe_ratio(good_r, n_trials=5) > 0.95
    assert deflated_sharpe_ratio(bad_r, n_trials=5) < 0.05

    idx = pd.date_range("2026-01-01", periods=100, freq="10min")
    df = pd.DataFrame(
        {
            "Open": np.linspace(1.07, 1.08, 100),
            "High": np.linspace(1.071, 1.081, 100),
            "Low": np.linspace(1.069, 1.079, 100),
            "Close": np.linspace(1.0705, 1.0805, 100),
            "Volume": np.full(100, 10.0),
        },
        index=idx,
    )
    vbars = build_volume_bars(df, bar_volume=50.0)
    assert len(vbars) == 20
    assert list(vbars.columns) == ["Open", "High", "Low", "Close", "Volume"]
    assert np.all(vbars["Volume"] >= 50.0)
