"""End-to-end MT5 ML Research, Purged CV, Meta-Labeling, Backtest, and Live Runner example."""

from __future__ import annotations

import asyncio

import numpy as np
import pandas as pd

from unified_bot.adapters import (
    MT5BotConfig,
    MT5BotRunner,
    MT5GatewayAdapter,
    get_mt5_symbol_profile,
)
from unified_bot.data import AlphaFeatureGenerator, evaluate_signal_ic
from unified_bot.engine import BacktestEngine, Strategy
from unified_bot.indicators import ema, rsi
from unified_bot.ml import (
    MetaLabelingFilter,
    PurgedWalkForwardCV,
    TabularAlphaModel,
    TripleBarrierConfig,
    TripleBarrierLabeler,
)
from unified_bot.research import MonteCarloValidator


def build_sample_mt5_data(n: int = 600) -> pd.DataFrame:
    rng = np.random.default_rng(123)
    idx = pd.date_range("2025-01-01", periods=n, freq="1h")
    close = 1.0800 * np.cumprod(1.0 + rng.normal(0.00005, 0.0015, size=n))
    open_ = np.roll(close, 1)
    open_[0] = 1.0800
    high = np.maximum(open_, close) + rng.uniform(0.0002, 0.0010, size=n)
    low = np.minimum(open_, close) - rng.uniform(0.0002, 0.0010, size=n)
    vol = rng.uniform(500, 3000, size=n)
    return pd.DataFrame({"Open": open_, "High": high, "Low": low, "Close": close, "Volume": vol}, index=idx)


def train_and_validate_ml(df: pd.DataFrame) -> tuple[TabularAlphaModel, pd.DataFrame]:
    features = AlphaFeatureGenerator(windows=(5, 10, 20)).transform(df)
    labels_df = TripleBarrierLabeler(
        TripleBarrierConfig(tp_atr_mult=2.0, sl_atr_mult=1.0, max_holding_bars=12)
    ).label(df)

    cv = PurgedWalkForwardCV(n_splits=4, purge_bars=12, min_train_bars=150)
    oos_preds = pd.Series(index=df.index, dtype=float)
    for train_idx, test_idx in cv.split(len(df)):
        m = TabularAlphaModel(l2_reg=2.0, epochs=250)
        m.fit(features.iloc[train_idx], labels_df["label"].iloc[train_idx])
        oos_preds.iloc[test_idx] = m.predict_proba(features.iloc[test_idx])

    ic_stats = evaluate_signal_ic(oos_preds, labels_df["barrier_return"])
    print("Purged WFO ML Signal IC:", ic_stats)

    final_model = TabularAlphaModel(l2_reg=2.0, epochs=300)
    final_model.fit(features, labels_df["label"])
    return final_model, features


def run_mt5_backtest(df: pd.DataFrame, model: TabularAlphaModel, features: pd.DataFrame) -> None:
    profile = get_mt5_symbol_profile("EURUSD")
    meta_filter = MetaLabelingFilter(model, min_confidence=0.53)

    class MT5MetaStrategy(Strategy):
        def init(self) -> None:
            self.fast = self.I(ema, self.data.Close, 12, name="EMA12")
            self.slow = self.I(ema, self.data.Close, 26, name="EMA26")
            self.rsi = self.I(rsi, self.data.Close, 14, name="RSI14")

        def next(self) -> None:
            idx = len(self.data) - 1
            primary = 1 if (self.fast[-1] > self.slow[-1] and self.rsi[-1] < 70) else (
                -1 if (self.fast[-1] < self.slow[-1] and self.rsi[-1] > 30) else 0
            )
            side, scale = meta_filter.filter_and_size(primary, features.iloc[[idx]])
            if self.position.is_flat and side != 0:
                lots = round(0.1 * scale, 2)
                px = float(self.data.Close[-1])
                if side > 0:
                    self.buy(max(0.01, lots), sl=px - 0.0030, tp=px + 0.0060, tag="ml_buy")
                else:
                    self.sell(max(0.01, lots), sl=px + 0.0030, tp=px - 0.0060, tag="ml_sell")

    engine = BacktestEngine(initial_cash=10_000.0, spread_pct=0.00012, commission_pct=0.00005)
    res = engine.run(df, MT5MetaStrategy(), symbol="EURUSD", instrument=profile.to_instrument())
    print("\n=== MT5 Backtest Stats ===")
    print(res.stats().round(3))

    if res.trades:
        mc = MonteCarloValidator(n_simulations=300).run([t.return_pct for t in res.trades], initial_equity=10_000.0)
        print("\n=== Monte Carlo (300 runs) ===", mc)


async def run_live_mt5_example(model: TabularAlphaModel) -> None:
    """Example wiring MT5BotRunner to OpenMT5GatewayServer (for macOS/Linux -> MT5 EA)."""
    adapter = MT5GatewayAdapter()
    cfg = MT5BotConfig(
        symbol="EURUSD",
        timeframe_seconds=300,
        timeframe_label="M5",
        risk_per_trade_pct=0.01,
        max_spread_pips=2.0,
    )
    runner = MT5BotRunner(adapter, adapter, config=cfg)
    meta_filter = MetaLabelingFilter(model, min_confidence=0.55)

    def on_closed_bar(bar, tick, bot: MT5BotRunner) -> int:
        hist = bot.engine.cache.bars(bar.symbol, bar.timeframe)
        if len(hist) < 30:
            return 0
        df = pd.DataFrame([{"Open": b.open, "High": b.high, "Low": b.low, "Close": b.close, "Volume": b.volume} for b in hist])
        feats = AlphaFeatureGenerator(windows=(5, 10, 20)).transform(df)
        primary = 1 if bar.close > bar.open else -1
        side, _scale = meta_filter.filter_and_size(primary, feats.iloc[[-1]])
        return side

    await runner.start(on_closed_bar)


if __name__ == "__main__":
    data = build_sample_mt5_data()
    ml_model, feat_df = train_and_validate_ml(data)
    run_mt5_backtest(data, ml_model, feat_df)
