"""Multi-core parallel parameter sweep runner (from Backtesting.py / Backtrader Pool)."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from typing import Any, Callable, Sequence

import pandas as pd


class ParallelSweepRunner:
    """Evaluates a parameter grid across all CPU cores and returns sorted results."""

    def __init__(self, max_workers: int | None = None) -> None:
        self.max_workers = max_workers

    def run(
        self,
        param_grid: Sequence[dict[str, Any]],
        eval_fn: Callable[[dict[str, Any]], dict[str, Any]],
        *,
        sort_by: str = "Sharpe Ratio",
    ) -> pd.DataFrame:
        if not param_grid:
            return pd.DataFrame()
        if len(param_grid) == 1 or self.max_workers == 1:
            rows = [eval_fn(p) for p in param_grid]
        else:
            with ProcessPoolExecutor(max_workers=self.max_workers) as pool:
                rows = list(pool.map(eval_fn, param_grid))
        df = pd.DataFrame(rows)
        if sort_by in df.columns:
            df = df.sort_values(sort_by, ascending=False)
        return df.reset_index(drop=True)
