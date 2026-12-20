"""Abstract DataClient & ExecutionClient ports + RetryPolicy (NautilusTrader + PythonMetaTrader5)."""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Callable, TypeVar

from unified_bot.core.events import (
    AccountState,
    Instrument,
    Order,
    Position,
    Tick,
    TradeError,
)
from unified_bot.core.result import Err, Result

T = TypeVar("T")


@dataclass(frozen=True, slots=True)
class RetryPolicy:
    """Retry configuration for transient broker/network errors (from PythonMetaTrader5)."""

    attempts: int = 3
    backoff_s: float = 0.25

    def run(self, fn: Callable[[], Result[T, TradeError]]) -> Result[T, TradeError]:
        last_err: Result[T, TradeError] | None = None
        for attempt in range(max(1, self.attempts)):
            res = fn()
            if not isinstance(res, Err) or not res.error.retryable:
                return res
            last_err = res
            if attempt + 1 < self.attempts and self.backoff_s > 0:
                time.sleep(self.backoff_s * (attempt + 1))
        assert last_err is not None
        return last_err


class DataClient(ABC):
    """Port for live/historical market data adapters."""

    @abstractmethod
    def connect(self) -> Result[None, TradeError]:
        ...

    @abstractmethod
    def disconnect(self) -> None:
        ...

    @abstractmethod
    def get_instrument(self, symbol: str) -> Result[Instrument, TradeError]:
        ...

    @abstractmethod
    def get_tick(self, symbol: str) -> Result[Tick, TradeError]:
        ...


class ExecutionClient(ABC):
    """Port for live order execution and account/position reconciliation."""

    @abstractmethod
    def connect(self) -> Result[None, TradeError]:
        ...

    @abstractmethod
    def disconnect(self) -> None:
        ...

    @abstractmethod
    def get_account(self) -> Result[AccountState, TradeError]:
        ...

    @abstractmethod
    def submit_order(self, order: Order) -> Result[Order, TradeError]:
        ...

    @abstractmethod
    def modify_sl_tp(self, ticket: str, sl: float | None = None, tp: float | None = None) -> Result[None, TradeError]:
        ...

    @abstractmethod
    def close_position(self, ticket: str, volume: float | None = None) -> Result[None, TradeError]:
        ...

    @abstractmethod
    def get_positions(self, symbol: str | None = None) -> Result[list[Position], TradeError]:
        ...
