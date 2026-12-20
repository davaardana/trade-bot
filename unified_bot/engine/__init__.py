"""Event-driven backtest engine, multi-asset engine, live engine, broker, and Strategy API."""

from unified_bot.engine.backtest import (
    BacktestEngine,
    BacktestResult,
    BarConsolidator,
    MultiAssetBacktestEngine,
)
from unified_bot.engine.broker import SimulatedBroker
from unified_bot.engine.live import LiveEngine, StateStore
from unified_bot.engine.strategy import IndicatorView, SignalStrategy, Strategy, TrailingStrategy

__all__ = [
    "BacktestEngine",
    "BacktestResult",
    "BarConsolidator",
    "IndicatorView",
    "LiveEngine",
    "MultiAssetBacktestEngine",
    "SignalStrategy",
    "SimulatedBroker",
    "StateStore",
    "Strategy",
    "TrailingStrategy",
]
