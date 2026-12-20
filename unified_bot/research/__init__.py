"""Vectorized research, parameter sweeps, parallel optimization, WFO, Monte Carlo, and metrics."""

from unified_bot.research.metrics import compute_metrics
from unified_bot.research.parallel import ParallelSweepRunner
from unified_bot.research.vectorized import VectorizedBacktester, VectorizedResult
from unified_bot.research.wfo import MonteCarloValidator, WalkForwardFold, WalkForwardOptimizer, WalkForwardResult

__all__ = [
    "MonteCarloValidator",
    "ParallelSweepRunner",
    "VectorizedBacktester",
    "VectorizedResult",
    "WalkForwardFold",
    "WalkForwardOptimizer",
    "WalkForwardResult",
    "compute_metrics",
]
