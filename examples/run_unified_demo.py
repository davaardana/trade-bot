"""End-to-end demonstration of the unified_bot trading framework."""

from __future__ import annotations

import numpy as np
import pandas as pd

from unified_bot.data import AlphaFeatureGenerator
from unified_bot.engine import BacktestEngine, Strategy
from unified_bot.indicators import rsi, sma
from unified_bot.research import VectorizedBacktester


def main() -> None:
    rng = np.random.default_rng(7)
    n = 250
    idx = pd.date_range("2025-01-01", periods=n, freq="1D")
    close = 100.0 * np.cumprod(1.0 + rng.normal(0.0006, 0.015, size=n))
    df = pd.DataFrame(
        {
            "Open": np.roll(close, 1),
            "High": close * 1.01,
            "Low": close * 0.99,
            "Close": close,
            "Volume": rng.uniform(5000, 15000, size=n),
        },
        index=idx,
    )
    df.iloc[0, df.columns.get_loc("Open")] = 100.0

    # 1. Vectorized research sweep (VectorBT + TA-Lib)
    entries = pd.DataFrame(
        {
            "SMA_10_30": sma(df["Close"], 10) > sma(df["Close"], 30),
            "RSI_35": rsi(df["Close"], 14) < 35,
        },
        index=df.index,
    )
    exits = pd.DataFrame(
        {
            "SMA_10_30": sma(df["Close"], 10) < sma(df["Close"], 30),
            "RSI_35": rsi(df["Close"], 14) > 65,
        },
        index=df.index,
    )
    vec_res = VectorizedBacktester.from_signals(df["Close"], entries, exits, sl_stop=0.04, tp_stop=0.08)
    print("=== Vectorized Research Sweep ===")
    print(vec_res.stats().round(3))

    # 2. Qlib Alpha158-style features
    alpha = AlphaFeatureGenerator(windows=(5, 20)).transform(df)
    print(f"\nGenerated {alpha.shape[1]} Alpha features.")

    # 3. Event-driven BacktestEngine (Backtesting.py + Backtrader + NautilusTrader)
    class HybridBotStrategy(Strategy):
        def init(self) -> None:
            self.sma_fast = self.I(sma, self.data.Close, 10, name="SMA10")
            self.sma_slow = self.I(sma, self.data.Close, 30, name="SMA30")
            self.rsi = self.I(rsi, self.data.Close, 14, name="RSI14")

        def next(self) -> None:
            if self.position.is_flat and self.sma_fast[-1] > self.sma_slow[-1] and self.rsi[-1] < 70:
                price = float(self.data.Close[-1])
                self.buy(size=10.0, sl=price * 0.96, tp=price * 1.08, tag="hybrid_entry")
            elif self.position.is_long and self.sma_fast[-1] < self.sma_slow[-1]:
                self.close(tag="trend_exit")

    result = BacktestEngine(initial_cash=10_000.0, commission_pct=0.001).run(df, HybridBotStrategy(), symbol="EURUSD")
    print("\n=== Event-Driven Backtest Stats ===")
    print(result.stats().round(3))


if __name__ == "__main__":
    main()
