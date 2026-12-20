"""Hybrid Strategy base classes (Backtesting.py init()+I()+next() + Backtrader + Nautilus)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Callable

import numpy as np
import pandas as pd

from unified_bot.core.events import Order, OrderSide, OrderType, Position, Trade
from unified_bot.indicators import batch as ind


class DataView:
    """Lookahead-safe progressive OHLCV slice exposed as ``self.data`` inside Strategy."""

    def __init__(self, df: pd.DataFrame) -> None:
        self._df = df
        self._length = len(df)
        self._cols = {col: df[col].to_numpy(dtype=np.float64) for col in df.columns}

    def _set_length(self, length: int) -> None:
        self._length = length

    @property
    def index(self) -> pd.Index:
        return self._df.index[: self._length]

    @property
    def df(self) -> pd.DataFrame:
        return self._df.iloc[: self._length]

    def __len__(self) -> int:
        return self._length

    def __getattr__(self, name: str) -> np.ndarray:
        if name in self._cols:
            return self._cols[name][: self._length]
        for candidate in (name.capitalize(), name.lower()):
            if candidate in self._cols:
                return self._cols[candidate][: self._length]
        raise AttributeError(name)


class IndicatorView:
    """Lookahead-safe progressive slice of an indicator array (from Backtesting.py _Indicator)."""

    def __init__(self, arr: np.ndarray, data: DataView, name: str) -> None:
        self._arr = arr
        self._data = data
        self.name = name

    def _current(self) -> np.ndarray:
        return self._arr[..., : len(self._data)]

    def __getitem__(self, item: Any) -> Any:
        return self._current()[item]

    def __len__(self) -> int:
        return len(self._data)

    def __array__(self, dtype: Any = None, copy: Any = None) -> np.ndarray:
        arr = self._current()
        return arr.astype(dtype) if dtype is not None else arr

    def __float__(self) -> float:
        return float(self._current()[-1])

    def __bool__(self) -> bool:
        return bool(self._current()[-1])


class Strategy(ABC):
    """Base strategy with vectorized ``init()`` + event-driven ``next()``."""

    def __init__(self) -> None:
        self._engine: Any = None
        self._symbol: str = "ASSET"
        self._data: DataView | None = None
        self._indicators: list[tuple[str, np.ndarray]] = []
        self._indicator_slices: dict[str, np.ndarray] = {}

    def _bind(self, engine: Any, symbol: str, data: DataView) -> None:
        self._engine = engine
        self._symbol = symbol
        self._data = data
        self._indicators.clear()
        self._indicator_slices.clear()

    @property
    def data(self) -> DataView:
        assert self._data is not None
        return self._data

    @property
    def symbol(self) -> str:
        return self._symbol

    @property
    def equity(self) -> float:
        acc = self._engine.cache.account()
        return acc.equity if acc is not None else 0.0

    @property
    def position(self) -> Position:
        return self._engine.cache.position(self._symbol)

    @property
    def trades(self) -> list[Trade]:
        return self._engine.cache.open_trades(self._symbol)

    def I(self, func: Callable[..., Any], *args: Any, name: str | None = None, **kwargs: Any) -> IndicatorView:
        """Register a vectorized indicator during ``init()`` (from Backtesting.py)."""
        assert self._data is not None
        res = func(*args, **kwargs)
        arr = np.asarray(res, dtype=np.float64)
        ind_name = name or f"{getattr(func, '__name__', 'ind')}_{len(self._indicators)}"
        self._indicators.append((ind_name, arr))
        self._indicator_slices[ind_name] = arr
        return IndicatorView(arr, self._data, ind_name)

    def _warmup_bars(self) -> int:
        warmup = 0
        for _, arr in self._indicators:
            if arr.ndim == 1:
                nans = np.isnan(arr)
                if np.any(~nans):
                    warmup = max(warmup, int(np.argmax(~nans)))
            elif arr.ndim == 2:
                for row in arr:
                    nans = np.isnan(row)
                    if np.any(~nans):
                        warmup = max(warmup, int(np.argmax(~nans)))
        return warmup

    def _slice_indicators(self, length: int) -> None:
        for name, arr in self._indicators:
            self._indicator_slices[name] = arr[..., :length]

    @abstractmethod
    def init(self) -> None:
        """Declare indicators via ``self.I(...)`` before bar loop starts."""

    @abstractmethod
    def next(self) -> None:
        """Called on each bar after warmup."""

    # ---- Order helpers ----
    def buy(
        self,
        size: float = 1.0,
        *,
        limit: float | None = None,
        stop: float | None = None,
        sl: float | None = None,
        tp: float | None = None,
        tag: str = "",
    ) -> Order:
        return self._submit(OrderSide.BUY, size, limit=limit, stop=stop, sl=sl, tp=tp, tag=tag)

    def sell(
        self,
        size: float = 1.0,
        *,
        limit: float | None = None,
        stop: float | None = None,
        sl: float | None = None,
        tp: float | None = None,
        tag: str = "",
    ) -> Order:
        return self._submit(OrderSide.SELL, size, limit=limit, stop=stop, sl=sl, tp=tp, tag=tag)

    def close(self, tag: str = "close") -> None:
        pos = self.position
        if pos.is_long:
            self.sell(abs(pos.size), tag=tag)
        elif pos.is_short:
            self.buy(abs(pos.size), tag=tag)

    def order_target_percent(self, target_pct: float, tag: str = "") -> Order | None:
        price = float(self.data.Close[-1])
        if price <= 0:
            return None
        target_qty = (self.equity * target_pct) / price
        delta = target_qty - self.position.size
        if abs(delta) < 1e-6:
            return None
        if delta > 0:
            return self.buy(delta, tag=tag)
        return self.sell(-delta, tag=tag)

    def _submit(
        self,
        side: OrderSide,
        size: float,
        *,
        limit: float | None = None,
        stop: float | None = None,
        sl: float | None = None,
        tp: float | None = None,
        tag: str = "",
    ) -> Order:
        if limit is not None and stop is not None:
            otype = OrderType.STOP_LIMIT
        elif limit is not None:
            otype = OrderType.LIMIT
        elif stop is not None:
            otype = OrderType.STOP
        else:
            otype = OrderType.MARKET
        order = Order(
            symbol=self._symbol,
            side=side,
            size=size,
            order_type=otype,
            limit_price=limit,
            stop_price=stop,
            sl=sl,
            tp=tp,
            tag=tag,
        )
        self._engine.bus.send("broker.submit", order)
        return order


class SignalStrategy(Strategy):
    """Bridges vectorized entry/exit boolean arrays into event-driven execution."""

    def __init__(self, entries: np.ndarray | pd.Series, exits: np.ndarray | pd.Series, size: float = 1.0) -> None:
        super().__init__()
        self._raw_entries = np.asarray(entries, dtype=bool)
        self._raw_exits = np.asarray(exits, dtype=bool)
        self._size = size

    def init(self) -> None:
        self._entries = self.I(lambda x: x, self._raw_entries.astype(float), name="entries")
        self._exits = self.I(lambda x: x, self._raw_exits.astype(float), name="exits")

    def next(self) -> None:
        idx = len(self.data) - 1
        if self._raw_exits[idx] and self.position.is_long:
            self.close(tag="signal_exit")
        elif self._raw_entries[idx] and self.position.is_flat:
            self.buy(self._size, tag="signal_entry")


class TrailingStrategy(Strategy):
    """Mixin adding ATR-based trailing stop management (from Backtesting.py lib.py)."""

    _atr_mult: float = 2.0
    _atr_period: int = 14

    def set_trailing_sl(self, n_atr: float = 2.0, period: int = 14) -> None:
        self._atr_mult = n_atr
        self._atr_period = period
        self._atr_arr = self.I(ind.atr, self.data.High, self.data.Low, self.data.Close, timeperiod=period, name="ATR_trail")

    def update_trailing_stops(self) -> None:
        if not hasattr(self, "_atr_arr"):
            return
        idx = len(self.data) - 1
        cur_atr = float(self._atr_arr[idx])
        if not np.isfinite(cur_atr):
            return
        close = float(self.data.Close[-1])
        dist = cur_atr * self._atr_mult
        for trade in self.trades:
            if trade.is_long:
                new_sl = close - dist
                if trade.sl is None or new_sl > trade.sl:
                    trade.sl = new_sl
                    self._sync_sl_order(trade, new_sl)
            else:
                new_sl = close + dist
                if trade.sl is None or new_sl < trade.sl:
                    trade.sl = new_sl
                    self._sync_sl_order(trade, new_sl)

    def _sync_sl_order(self, trade: Trade, new_sl: float) -> None:
        for o in self._engine.cache.open_orders(trade.symbol):
            if o.parent_trade_id == trade.trade_id and o.order_type is OrderType.STOP:
                o.stop_price = new_sl
                return
        sl_order = Order(
            symbol=trade.symbol,
            side=trade.side.opposite,
            size=trade.size,
            order_type=OrderType.STOP,
            stop_price=new_sl,
            reduce_only=True,
            is_contingent=True,
            parent_trade_id=trade.trade_id,
            tag="SL_TRAIL",
        )
        self._engine.bus.send("broker.submit", sl_order)
