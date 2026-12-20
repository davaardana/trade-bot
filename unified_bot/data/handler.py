"""DataHandler with DK_R / DK_I / DK_L views and composable Processors (from Qlib)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from enum import Enum
from typing import Sequence

import numpy as np
import pandas as pd


class DataKey(str, Enum):
    RAW = "raw"
    INFER = "infer"
    LEARN = "learn"


class Processor(ABC):
    """Stateful or stateless DataFrame transform fitting on train and transforming infer/learn."""

    def fit(self, df: pd.DataFrame) -> Processor:
        return self

    @abstractmethod
    def __call__(self, df: pd.DataFrame) -> pd.DataFrame:
        """Transform a copy of ``df``."""


class Fillna(Processor):
    def __init__(self, fill_value: float = 0.0, method: str | None = "ffill") -> None:
        self.fill_value = fill_value
        self.method = method

    def __call__(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        if self.method == "ffill":
            out = out.ffill()
        return out.fillna(self.fill_value)


class ZScoreNorm(Processor):
    """Per-column z-score normalization fitted on training slice (prevents lookahead)."""

    def __init__(self, cols: Sequence[str] | None = None) -> None:
        self.cols = list(cols) if cols is not None else None
        self.mean_: pd.Series | None = None
        self.std_: pd.Series | None = None

    def fit(self, df: pd.DataFrame) -> ZScoreNorm:
        target = df[self.cols] if self.cols is not None else df.select_dtypes(include=[np.number])
        self.mean_ = target.mean()
        self.std_ = target.std().replace(0.0, 1.0).fillna(1.0)
        return self

    def __call__(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        cols = self.cols if self.cols is not None else list(out.select_dtypes(include=[np.number]).columns)
        if self.mean_ is None or self.std_ is None:
            mean = out[cols].mean()
            std = out[cols].std().replace(0.0, 1.0).fillna(1.0)
        else:
            mean, std = self.mean_, self.std_
        out[cols] = (out[cols] - mean) / std
        return out


class CSZScoreNorm(Processor):
    """Cross-sectional z-score normalization per timestamp (for MultiIndex (datetime, symbol))."""

    def __init__(self, cols: Sequence[str] | None = None) -> None:
        self.cols = list(cols) if cols is not None else None

    def __call__(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        cols = self.cols if self.cols is not None else list(out.select_dtypes(include=[np.number]).columns)
        if isinstance(out.index, pd.MultiIndex):
            grp = out[cols].groupby(level=0)
            mean = grp.transform("mean")
            std = grp.transform("std").replace(0.0, 1.0).fillna(1.0)
            out[cols] = (out[cols] - mean) / std
        else:
            row_mean = out[cols].mean(axis=1)
            row_std = out[cols].std(axis=1).replace(0.0, 1.0).fillna(1.0)
            out[cols] = out[cols].sub(row_mean, axis=0).div(row_std, axis=0)
        return out


class DropnaLabel(Processor):
    def __init__(self, label_col: str = "label") -> None:
        self.label_col = label_col

    def __call__(self, df: pd.DataFrame) -> pd.DataFrame:
        if self.label_col in df.columns:
            return df.dropna(subset=[self.label_col])
        return df


class GroupByScaler(Processor):
    """Per-ticker z-score or min-max scaling (from FinRL GroupByScaler)."""

    def __init__(self, symbol_col: str = "symbol", cols: Sequence[str] | None = None) -> None:
        self.symbol_col = symbol_col
        self.cols = list(cols) if cols is not None else None
        self._stats: dict[object, tuple[pd.Series, pd.Series]] = {}

    def fit(self, df: pd.DataFrame) -> GroupByScaler:
        cols = self.cols if self.cols is not None else list(df.select_dtypes(include=[np.number]).columns)
        self._stats.clear()
        if self.symbol_col in df.columns:
            for sym, grp in df.groupby(self.symbol_col):
                mu = grp[cols].mean()
                sd = grp[cols].std().replace(0.0, 1.0).fillna(1.0)
                self._stats[sym] = (mu, sd)
        elif isinstance(df.index, pd.MultiIndex):
            for sym, grp in df.groupby(level=1):
                mu = grp[cols].mean()
                sd = grp[cols].std().replace(0.0, 1.0).fillna(1.0)
                self._stats[sym] = (mu, sd)
        return self

    def __call__(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        cols = self.cols if self.cols is not None else list(out.select_dtypes(include=[np.number]).columns)
        if not self._stats:
            self.fit(out)
        if self.symbol_col in out.columns:
            for sym, idx in out.groupby(self.symbol_col).groups.items():
                if sym in self._stats:
                    mu, sd = self._stats[sym]
                    out.loc[idx, cols] = (out.loc[idx, cols] - mu) / sd
        elif isinstance(out.index, pd.MultiIndex):
            for sym, idx in out.groupby(level=1).groups.items():
                if sym in self._stats:
                    mu, sd = self._stats[sym]
                    out.loc[idx, cols] = (out.loc[idx, cols] - mu) / sd
        return out


class DataHandler:
    """Maintains RAW, INFER, and LEARN views with leak-free processor pipelines."""

    def __init__(
        self,
        raw_df: pd.DataFrame,
        infer_processors: Sequence[Processor] = (),
        learn_processors: Sequence[Processor] = (),
        fit_end: object | None = None,
    ) -> None:
        self._raw = raw_df.sort_index() if isinstance(raw_df.index, pd.MultiIndex) else raw_df.copy()
        self._infer_processors = list(infer_processors)
        self._learn_processors = list(learn_processors)
        self._fit_end = fit_end
        self._infer: pd.DataFrame | None = None
        self._learn: pd.DataFrame | None = None
        self.process()

    def _slice_fit(self, df: pd.DataFrame) -> pd.DataFrame:
        if self._fit_end is None:
            return df
        if isinstance(df.index, pd.MultiIndex):
            mask = df.index.get_level_values(0) <= self._fit_end
            return df.loc[mask]
        return df.loc[: self._fit_end]

    def process(self) -> None:
        infer_df = self._raw.copy()
        for proc in self._infer_processors:
            proc.fit(self._slice_fit(infer_df))
            infer_df = proc(infer_df)
        self._infer = infer_df

        learn_df = infer_df.copy()
        for proc in self._learn_processors:
            proc.fit(self._slice_fit(learn_df))
            learn_df = proc(learn_df)
        self._learn = learn_df

    def fetch(self, data_key: DataKey = DataKey.INFER) -> pd.DataFrame:
        if data_key is DataKey.RAW:
            return self._raw
        if data_key is DataKey.INFER:
            assert self._infer is not None
            return self._infer
        assert self._learn is not None
        return self._learn


class DatasetSplitter:
    """Qlib DatasetH-style segment splitter (train / valid / test)."""

    def __init__(
        self,
        handler: DataHandler,
        segments: dict[str, tuple[object, object]],
    ) -> None:
        self.handler = handler
        self.segments = segments

    def prepare(self, segment: str, data_key: DataKey = DataKey.LEARN) -> pd.DataFrame:
        start, end = self.segments[segment]
        df = self.handler.fetch(data_key)
        if isinstance(df.index, pd.MultiIndex):
            dt = df.index.get_level_values(0)
            return df.loc[(dt >= start) & (dt <= end)]
        return df.loc[start:end]


def resample_ohlcv(df: pd.DataFrame, rule: str) -> pd.DataFrame:
    """Zero-lookahead multi-timeframe OHLCV resampler (from Backtesting.py resample_apply).

    Uses ``label='right', closed='right'`` and forward-fills onto the original index
    so higher-timeframe bars are only visible after they close.
    """
    agg: dict[str, str] = {}
    for col, fn in (
        ("Open", "first"),
        ("High", "max"),
        ("Low", "min"),
        ("Close", "last"),
        ("Volume", "sum"),
        ("open", "first"),
        ("high", "max"),
        ("low", "min"),
        ("close", "last"),
        ("volume", "sum"),
    ):
        if col in df.columns:
            agg[col] = fn
    resampled = df.resample(rule, label="right", closed="right").agg(agg).dropna(how="all")
    return resampled.reindex(df.index, method="ffill")
