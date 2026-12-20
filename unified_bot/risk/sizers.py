"""Position sizers (from Backtrader Sizer + institutional risk-per-trade)."""

from __future__ import annotations

from abc import ABC, abstractmethod


class Sizer(ABC):
    """Computes order size given equity, price, and optional stop distance."""

    @abstractmethod
    def get_size(
        self,
        equity: float,
        price: float,
        stop_price: float | None = None,
        lot_size: float = 1.0,
    ) -> float:
        """Return positive order size in lots/units."""


class FixedSizer(Sizer):
    def __init__(self, size: float = 1.0) -> None:
        self.size = size

    def get_size(
        self,
        equity: float,
        price: float,
        stop_price: float | None = None,
        lot_size: float = 1.0,
    ) -> float:
        return self.size


class PercentEquitySizer(Sizer):
    def __init__(self, pct: float = 0.1) -> None:
        self.pct = pct

    def get_size(
        self,
        equity: float,
        price: float,
        stop_price: float | None = None,
        lot_size: float = 1.0,
    ) -> float:
        if price <= 0 or lot_size <= 0 or equity <= 0:
            return 0.0
        return (equity * self.pct) / (price * lot_size)


class RiskPerTradeSizer(Sizer):
    """Sizes position so stop-loss hit loses at most ``risk_pct`` of equity."""

    def __init__(self, risk_pct: float = 0.01, fallback_pct: float = 0.05) -> None:
        self.risk_pct = risk_pct
        self.fallback_pct = fallback_pct

    def get_size(
        self,
        equity: float,
        price: float,
        stop_price: float | None = None,
        lot_size: float = 1.0,
    ) -> float:
        if equity <= 0 or price <= 0 or lot_size <= 0:
            return 0.0
        if stop_price is None or abs(price - stop_price) < 1e-12:
            return (equity * self.fallback_pct) / (price * lot_size)
        risk_amount = equity * self.risk_pct
        stop_dist = abs(price - stop_price)
        return risk_amount / (stop_dist * lot_size)
