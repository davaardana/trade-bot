"""Canonical domain models synthesized from NautilusTrader, Backtesting.py,
Backtrader, Lean, and PythonMetaTrader5.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from uuid import uuid4


class OrderSide(str, Enum):
    BUY = "BUY"
    SELL = "SELL"

    @property
    def sign(self) -> int:
        return 1 if self is OrderSide.BUY else -1

    @property
    def opposite(self) -> OrderSide:
        return OrderSide.SELL if self is OrderSide.BUY else OrderSide.BUY


class Direction(int, Enum):
    """Lean Insight / Signal direction."""

    DOWN = -1
    FLAT = 0
    UP = 1


class OrderType(str, Enum):
    MARKET = "MARKET"
    LIMIT = "LIMIT"
    STOP = "STOP"
    STOP_LIMIT = "STOP_LIMIT"


class OrderStatus(str, Enum):
    INITIALIZED = "INITIALIZED"
    SUBMITTED = "SUBMITTED"
    ACCEPTED = "ACCEPTED"
    PARTIALLY_FILLED = "PARTIALLY_FILLED"
    FILLED = "FILLED"
    CANCELED = "CANCELED"
    REJECTED = "REJECTED"
    EXPIRED = "EXPIRED"


class TradingState(str, Enum):
    """NautilusTrader RiskEngine kill-switch states."""

    ACTIVE = "ACTIVE"
    REDUCING = "REDUCING"
    HALTED = "HALTED"


class StopKind(str, Enum):
    PRICE = "PRICE"
    POINTS = "POINTS"


@dataclass(frozen=True, slots=True)
class Stop:
    """Typed stop specification (from PythonMetaTrader5)."""

    kind: StopKind
    value: float

    @classmethod
    def price(cls, level: float) -> Stop:
        return cls(StopKind.PRICE, float(level))

    @classmethod
    def points(cls, distance: float) -> Stop:
        return cls(StopKind.POINTS, float(distance))

    def resolve(self, entry_price: float, point: float, side: OrderSide, *, is_tp: bool) -> float:
        if self.kind is StopKind.PRICE:
            return self.value
        offset = self.value * point
        if side is OrderSide.BUY:
            return entry_price + offset if is_tp else entry_price - offset
        return entry_price - offset if is_tp else entry_price + offset


@dataclass(frozen=True, slots=True)
class TradeError:
    """Structured error returned inside Err(...) at broker/risk boundaries."""

    code: str
    message: str
    retryable: bool = False


@dataclass(frozen=True, slots=True)
class Instrument:
    """Instrument specification unifying MT5 SymbolSpec, Nautilus Instrument, and Qlib/Lean specs."""

    symbol: str
    point: float = 0.0001
    digits: int = 5
    lot_size: float = 1.0
    volume_min: float = 0.01
    volume_max: float = 100.0
    volume_step: float = 0.01
    margin_rate: float = 1.0  # 1.0 = no leverage; 0.01 = 100:1
    commission_per_lot: float = 0.0
    commission_pct: float = 0.0
    spread_points: float = 0.0
    trade_allowed: bool = True

    def round_price(self, price: float) -> float:
        return round(price, self.digits)

    def round_volume(self, volume: float) -> float:
        if self.volume_step <= 0:
            return volume
        steps = round(volume / self.volume_step)
        return round(steps * self.volume_step, 8)


@dataclass(frozen=True, slots=True)
class Tick:
    symbol: str
    timestamp_ns: int
    bid: float
    ask: float
    volume: float = 0.0

    @property
    def mid(self) -> float:
        return 0.5 * (self.bid + self.ask)


@dataclass(frozen=True, slots=True)
class Bar:
    symbol: str
    timestamp_ns: int
    open: float
    high: float
    low: float
    close: float
    volume: float = 0.0
    timeframe: str = "1D"


@dataclass(slots=True)
class Order:
    """Mutable order lifecycle object (Backtrader + NautilusTrader + Backtesting.py)."""

    symbol: str
    side: OrderSide
    size: float
    order_type: OrderType = OrderType.MARKET
    limit_price: float | None = None
    stop_price: float | None = None
    sl: float | None = None
    tp: float | None = None
    reduce_only: bool = False
    is_contingent: bool = False
    parent_trade_id: str | None = None
    tag: str = ""
    client_order_id: str = field(default_factory=lambda: uuid4().hex[:12])
    broker_ticket: str | None = None
    status: OrderStatus = OrderStatus.INITIALIZED
    filled_size: float = 0.0
    filled_price: float | None = None
    commission: float = 0.0
    reject_reason: str | None = None
    created_ns: int = 0
    updated_ns: int = 0

    @property
    def is_buy(self) -> bool:
        return self.side is OrderSide.BUY

    @property
    def is_sell(self) -> bool:
        return self.side is OrderSide.SELL

    @property
    def is_open(self) -> bool:
        return self.status in {
            OrderStatus.INITIALIZED,
            OrderStatus.SUBMITTED,
            OrderStatus.ACCEPTED,
            OrderStatus.PARTIALLY_FILLED,
        }


@dataclass(slots=True)
class Trade:
    """Individual open or closed trade with dynamic SL/TP (from Backtesting.py)."""

    symbol: str
    side: OrderSide
    size: float
    entry_price: float
    entry_ns: int
    entry_bar: int = 0
    lot_size: float = 1.0
    quote_to_account_rate: float = 1.0
    trade_id: str = field(default_factory=lambda: uuid4().hex[:12])
    exit_price: float | None = None
    exit_ns: int | None = None
    exit_bar: int | None = None
    sl: float | None = None
    tp: float | None = None
    commission: float = 0.0
    tag: str = ""
    entry_indicators: dict[str, float] = field(default_factory=dict)
    exit_indicators: dict[str, float] = field(default_factory=dict)

    @property
    def is_open(self) -> bool:
        return self.exit_price is None

    @property
    def is_long(self) -> bool:
        return self.side is OrderSide.BUY

    def unrealized_pnl(self, price: float, lot_size: float | None = None) -> float:
        ref = self.exit_price if self.exit_price is not None else price
        lot = self.lot_size if lot_size is None else lot_size
        return self.side.sign * self.size * lot * (ref - self.entry_price) * self.quote_to_account_rate

    @property
    def pnl(self) -> float:
        if self.exit_price is None:
            return 0.0
        gross = (
            self.side.sign
            * self.size
            * self.lot_size
            * (self.exit_price - self.entry_price)
            * self.quote_to_account_rate
        )
        return gross - self.commission

    @property
    def return_pct(self) -> float:
        if self.exit_price is None or self.entry_price == 0:
            return 0.0
        return self.side.sign * (self.exit_price - self.entry_price) / self.entry_price


@dataclass(slots=True)
class Position:
    """Aggregate net position for a symbol."""

    symbol: str
    size: float = 0.0  # signed: >0 long, <0 short
    avg_entry_price: float = 0.0
    realized_pnl: float = 0.0

    @property
    def is_flat(self) -> bool:
        return abs(self.size) < 1e-12

    @property
    def is_long(self) -> bool:
        return self.size > 1e-12

    @property
    def is_short(self) -> bool:
        return self.size < -1e-12

    def unrealized_pnl(self, price: float, lot_size: float = 1.0) -> float:
        if self.is_flat:
            return 0.0
        return self.size * lot_size * (price - self.avg_entry_price)


@dataclass(slots=True)
class AccountState:
    """Account balance, equity, and margin snapshot."""

    cash: float
    initial_cash: float
    equity: float
    margin_used: float = 0.0
    realized_pnl: float = 0.0
    unrealized_pnl: float = 0.0
    timestamp_ns: int = 0

    @property
    def free_margin(self) -> float:
        return self.equity - self.margin_used
