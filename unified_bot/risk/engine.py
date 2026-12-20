"""Pre-trade RiskEngine gateway (NautilusTrader RiskEngine + FinRL turbulence)."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from unified_bot.core.cache import Cache
from unified_bot.core.clock import Clock
from unified_bot.core.events import Order, OrderSide, TradeError, TradingState
from unified_bot.core.result import Err, Ok, Result


@dataclass(frozen=True, slots=True)
class RiskConfig:
    bypass: bool = False
    max_notional_per_order: float = 1_000_000.0
    max_position_size: float = 100.0
    max_drawdown_pct: float | None = None
    max_orders_per_minute: int = 60
    turbulence_threshold: float | None = None
    turbulence_recovery_threshold: float | None = None
    check_margin: bool = True


class Throttler:
    """Sliding-window order rate limiter (from NautilusTrader)."""

    def __init__(self, max_rate: int, window_ns: int = 60_000_000_000) -> None:
        self.max_rate = max_rate
        self.window_ns = window_ns
        self._timestamps: deque[int] = deque()

    def allow(self, now_ns: int) -> bool:
        if self.max_rate <= 0:
            return True
        cutoff = now_ns - self.window_ns
        while self._timestamps and self._timestamps[0] < cutoff:
            self._timestamps.popleft()
        if len(self._timestamps) >= self.max_rate:
            return False
        self._timestamps.append(now_ns)
        return True


class RiskEngine:
    """Central pre-trade risk gateway between Strategy and ExecutionEngine."""

    def __init__(self, cache: Cache, clock: Clock, config: RiskConfig | None = None) -> None:
        self.cache = cache
        self.clock = clock
        self.config = config or RiskConfig()
        self.trading_state: TradingState = TradingState.ACTIVE
        self._throttler = Throttler(self.config.max_orders_per_minute)
        self._peak_equity: float = 0.0
        self._current_turbulence: float = 0.0
        self._dd_breached: bool = False

    def set_trading_state(self, state: TradingState) -> None:
        self.trading_state = state

    def update_turbulence(self, turbulence: float) -> None:
        self._current_turbulence = turbulence
        if (
            self.config.turbulence_threshold is not None
            and turbulence >= self.config.turbulence_threshold
            and self.trading_state is TradingState.ACTIVE
        ):
            self.trading_state = TradingState.REDUCING
        elif (
            self.config.turbulence_recovery_threshold is not None
            and turbulence <= self.config.turbulence_recovery_threshold
            and self.trading_state is TradingState.REDUCING
            and not self._dd_breached
        ):
            self.trading_state = TradingState.ACTIVE

    def update_equity(self, equity: float) -> None:
        if equity > self._peak_equity:
            self._peak_equity = equity
            self._dd_breached = False
        if self.config.max_drawdown_pct is not None and self._peak_equity > 0:
            dd = (self._peak_equity - equity) / self._peak_equity
            if dd >= self.config.max_drawdown_pct:
                self._dd_breached = True
                self.trading_state = TradingState.REDUCING

    def _reserved_signed_qty(self, symbol: str) -> float:
        reserved = 0.0
        for o in self.cache.open_orders(symbol):
            if not o.is_contingent:
                reserved += o.side.sign * (o.size - o.filled_size)
        return reserved

    def check_order(self, order: Order, ref_price: float | None = None) -> Result[Order, TradeError]:
        """Validate an order against TradingState, precision, reservations, notional, margin, and rate."""
        if self.config.bypass:
            return Ok(order)

        if self.trading_state is TradingState.HALTED:
            return Err(TradeError("RISK_HALTED", "Trading is HALTED by RiskEngine"))

        pos = self.cache.position(order.symbol)
        is_reducing = (
            order.reduce_only
            or (pos.is_long and order.side is OrderSide.SELL and order.size <= abs(pos.size) + 1e-9)
            or (pos.is_short and order.side is OrderSide.BUY and order.size <= abs(pos.size) + 1e-9)
        )

        if self.trading_state is TradingState.REDUCING and not is_reducing:
            return Err(
                TradeError(
                    "RISK_REDUCING_ONLY",
                    "Only position-reducing orders allowed in REDUCING state",
                )
            )

        if order.size <= 0:
            return Err(TradeError("INVALID_SIZE", f"Order size must be positive, got {order.size}"))

        inst = self.cache.instrument(order.symbol)
        if inst is not None:
            if not inst.trade_allowed:
                return Err(TradeError("TRADE_DISABLED", f"Trading disabled for {order.symbol}"))
            rounded = inst.round_volume(order.size)
            if rounded < inst.volume_min or rounded > inst.volume_max:
                return Err(
                    TradeError(
                        "INVALID_VOLUME",
                        f"Volume {rounded} outside [{inst.volume_min}, {inst.volume_max}]",
                    )
                )
            order.size = rounded
            if order.limit_price is not None:
                order.limit_price = inst.round_price(order.limit_price)
            if order.stop_price is not None:
                order.stop_price = inst.round_price(order.stop_price)

        reserved = 0.0 if order.is_contingent else self._reserved_signed_qty(order.symbol)
        projected_pos = pos.size + reserved + order.side.sign * order.size
        if not is_reducing and abs(projected_pos) > self.config.max_position_size + 1e-9:
            return Err(
                TradeError(
                    "MAX_POSITION_EXCEEDED",
                    f"Projected position {projected_pos} (incl. reserved {reserved}) exceeds max {self.config.max_position_size}",
                )
            )

        price = ref_price or order.limit_price or order.stop_price or self.cache.last_price(order.symbol)
        if price is not None:
            lot = inst.lot_size if inst is not None else 1.0
            notional = abs(order.size * lot * price)
            if notional > self.config.max_notional_per_order:
                return Err(
                    TradeError(
                        "MAX_NOTIONAL_EXCEEDED",
                        f"Notional {notional:.2f} exceeds max {self.config.max_notional_per_order:.2f}",
                    )
                )
            if self.config.check_margin and not is_reducing and not order.is_contingent:
                acc = self.cache.account()
                margin_rate = inst.margin_rate if inst is not None else 1.0
                if acc is not None and margin_rate > 0:
                    req_margin = notional * margin_rate
                    if req_margin > acc.free_margin + 1e-9:
                        return Err(
                            TradeError(
                                "INSUFFICIENT_MARGIN",
                                f"Required margin {req_margin:.2f} exceeds free margin {acc.free_margin:.2f}",
                            )
                        )

        if not order.is_contingent and not self._throttler.allow(self.clock.timestamp_ns()):
            return Err(TradeError("RATE_LIMITED", "Order rate limit exceeded", retryable=True))

        return Ok(order)
