"""Walk-Forward Optimization (WFO) and Monte Carlo bootstrap validation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd

from unified_bot.research.metrics import _drawdown_stats, compute_metrics


@dataclass
class WalkForwardFold:
    train_start: object
    train_end: object
    test_start: object
    test_end: object
    best_params: dict[str, Any]
    train_score: float
    test_metrics: pd.Series


@dataclass
class WalkForwardResult:
    folds: list[WalkForwardFold]
    oos_equity: pd.Series
    oos_metrics: pd.Series


class WalkForwardOptimizer:
    """Rolling in-sample parameter selection -> out-of-sample stitched evaluation."""

    def __init__(
        self,
        train_bars: int,
        test_bars: int,
        step_bars: int | None = None,
        metric: str = "Sharpe Ratio",
    ) -> None:
        self.train_bars = train_bars
        self.test_bars = test_bars
        self.step_bars = step_bars or test_bars
        self.metric = metric

    def run(
        self,
        df: pd.DataFrame,
        param_grid: Sequence[dict[str, Any]],
        eval_fn: Callable[[pd.DataFrame, dict[str, Any]], tuple[pd.Series, Any]],
    ) -> WalkForwardResult:
        """Evaluate each fold.

        ``eval_fn(slice_df, params)`` must return ``(equity_curve, trades)``.
        """
        n = len(df)
        folds: list[WalkForwardFold] = []
        oos_curves: list[pd.Series] = []
        all_oos_trades: list[Any] = []
        last_equity = 1.0

        start = 0
        while start + self.train_bars + self.test_bars <= n:
            train_df = df.iloc[start : start + self.train_bars]
            test_df = df.iloc[start + self.train_bars : start + self.train_bars + self.test_bars]

            best_score = -np.inf
            best_params = dict(param_grid[0])
            for params in param_grid:
                eq, trades = eval_fn(train_df, params)
                st = compute_metrics(eq, trades, close=train_df["Close"] if "Close" in train_df else None)
                score = float(st.get(self.metric, -np.inf))
                if np.isfinite(score) and score > best_score:
                    best_score = score
                    best_params = dict(params)

            test_eq, test_trades = eval_fn(test_df, best_params)
            test_st = compute_metrics(test_eq, test_trades, close=test_df["Close"] if "Close" in test_df else None)
            folds.append(
                WalkForwardFold(
                    train_start=train_df.index[0],
                    train_end=train_df.index[-1],
                    test_start=test_df.index[0],
                    test_end=test_df.index[-1],
                    best_params=best_params,
                    train_score=best_score,
                    test_metrics=test_st,
                )
            )
            if len(test_eq) > 0 and float(test_eq.iloc[0]) > 0:
                norm_eq = (test_eq / float(test_eq.iloc[0])) * last_equity
                last_equity = float(norm_eq.iloc[-1])
                oos_curves.append(norm_eq)
            if isinstance(test_trades, list):
                all_oos_trades.extend(test_trades)
            start += self.step_bars

        oos_equity = pd.concat(oos_curves) if oos_curves else pd.Series(dtype=float)
        oos_metrics = compute_metrics(oos_equity, all_oos_trades if all_oos_trades else None)
        return WalkForwardResult(folds=folds, oos_equity=oos_equity, oos_metrics=oos_metrics)


class MonteCarloValidator:
    """Bootstrap trade-return resampler for drawdown & return confidence intervals."""

    def __init__(self, n_simulations: int = 500, seed: int = 42) -> None:
        self.n_simulations = n_simulations
        self.seed = seed

    def run(self, trade_returns: Sequence[float] | np.ndarray, initial_equity: float = 10_000.0) -> dict[str, float]:
        rets = np.asarray(trade_returns, dtype=np.float64)
        if len(rets) == 0:
            return {"equity_p5": initial_equity, "equity_p50": initial_equity, "equity_p95": initial_equity, "max_dd_p95": 0.0}

        rng = np.random.default_rng(self.seed)
        final_eqs = np.empty(self.n_simulations, dtype=np.float64)
        max_dds = np.empty(self.n_simulations, dtype=np.float64)

        for s in range(self.n_simulations):
            sampled = rng.choice(rets, size=len(rets), replace=True)
            eq_path = initial_equity * np.cumprod(1.0 + sampled)
            final_eqs[s] = float(eq_path[-1])
            dd, _, _ = _drawdown_stats(np.insert(eq_path, 0, initial_equity))
            max_dds[s] = dd

        return {
            "equity_p5": float(np.percentile(final_eqs, 5)),
            "equity_p50": float(np.percentile(final_eqs, 50)),
            "equity_p95": float(np.percentile(final_eqs, 95)),
            "max_dd_p50": float(np.percentile(max_dds, 50)),
            "max_dd_p95": float(np.percentile(max_dds, 95)),
        }
