"""5-stage modular Algorithm Framework (from QuantConnect Lean)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Sequence

from unified_bot.core.bus import MessageBus
from unified_bot.core.cache import Cache
from unified_bot.core.clock import Clock
from unified_bot.core.events import Bar, Direction, Order, OrderSide, OrderType


@dataclass(frozen=True, slots=True)
class Insight:
    """Structured Alpha prediction with direction, magnitude, confidence, and TTL."""

    symbol: str
    direction: Direction
    period_ns: int
    created_ns: int
    magnitude: float | None = None
    confidence: float | None = None
    weight: float = 1.0
    source_model: str = ""

    def is_expired(self, now_ns: int) -> bool:
        return now_ns >= self.created_ns + self.period_ns


@dataclass(frozen=True, slots=True)
class PortfolioTarget:
    """Desired total target position (quantity or portfolio percent) for a symbol."""

    symbol: str
    quantity: float  # target total signed units/shares
    tag: str = ""


class UniverseSelectionModel(ABC):
    @abstractmethod
    def select_universe(self, now_ns: int, cache: Cache) -> list[str]:
        """Return active symbols for the current step."""


class AlphaModel(ABC):
    @abstractmethod
    def update(self, bars: dict[str, Bar], cache: Cache, clock: Clock) -> list[Insight]:
        """Generate Insights from latest market bars."""


class PortfolioConstructionModel(ABC):
    @abstractmethod
    def create_targets(
        self,
        insights: Sequence[Insight],
        cache: Cache,
        clock: Clock,
    ) -> list[PortfolioTarget]:
        """Convert active Insights into target portfolio holdings."""


class EqualWeightingPortfolioModel(PortfolioConstructionModel):
    """Allocates equal capital across active directional insights, flattening expired ones."""

    def __init__(self, leverage: float = 1.0) -> None:
        self.leverage = leverage

    def create_targets(
        self,
        insights: Sequence[Insight],
        cache: Cache,
        clock: Clock,
    ) -> list[PortfolioTarget]:
        now = clock.timestamp_ns()
        active = [ins for ins in insights if not ins.is_expired(now) and ins.direction is not Direction.FLAT]
        acc = cache.account()
        equity = acc.equity if acc is not None else 0.0
        targets: dict[str, PortfolioTarget] = {}

        if active and equity > 0:
            pct = self.leverage / len(active)
            for ins in active:
                price = cache.last_price(ins.symbol)
                if price and price > 0:
                    qty = int(ins.direction) * (equity * pct) / price
                    targets[ins.symbol] = PortfolioTarget(ins.symbol, qty, tag=ins.source_model)

        for pos in cache.positions():
            if pos.symbol not in targets and not pos.is_flat:
                targets[pos.symbol] = PortfolioTarget(pos.symbol, 0.0, tag="flatten_expired")

        return list(targets.values())


class InsightWeightingPortfolioModel(PortfolioConstructionModel):
    """Allocates capital proportionally to ``insight.weight * (insight.confidence or 1.0)``."""

    def __init__(self, leverage: float = 1.0) -> None:
        self.leverage = leverage

    def create_targets(
        self,
        insights: Sequence[Insight],
        cache: Cache,
        clock: Clock,
    ) -> list[PortfolioTarget]:
        now = clock.timestamp_ns()
        active = [ins for ins in insights if not ins.is_expired(now) and ins.direction is not Direction.FLAT]
        acc = cache.account()
        equity = acc.equity if acc is not None else 0.0
        targets: dict[str, PortfolioTarget] = {}

        scores = [abs(ins.weight * (ins.confidence if ins.confidence is not None else 1.0)) for ins in active]
        total_score = sum(scores)
        if active and equity > 0 and total_score > 0:
            for ins, sc in zip(active, scores):
                price = cache.last_price(ins.symbol)
                if price and price > 0:
                    pct = self.leverage * (sc / total_score)
                    qty = int(ins.direction) * (equity * pct) / price
                    targets[ins.symbol] = PortfolioTarget(ins.symbol, qty, tag=ins.source_model)

        for pos in cache.positions():
            if pos.symbol not in targets and not pos.is_flat:
                targets[pos.symbol] = PortfolioTarget(pos.symbol, 0.0, tag="flatten_expired")

        return list(targets.values())


class RiskManagementModel(ABC):
    @abstractmethod
    def manage_risk(
        self,
        targets: Sequence[PortfolioTarget],
        cache: Cache,
        clock: Clock,
    ) -> list[PortfolioTarget]:
        """Return risk-override PortfolioTargets (merged with precedence over construction targets)."""


class MaxDrawdownRiskModel(RiskManagementModel):
    """Liquidates any position whose unrealized loss exceeds ``max_drawdown_pct``."""

    def __init__(self, max_drawdown_pct: float = 0.05) -> None:
        self.max_drawdown_pct = max_drawdown_pct

    def manage_risk(
        self,
        targets: Sequence[PortfolioTarget],
        cache: Cache,
        clock: Clock,
    ) -> list[PortfolioTarget]:
        overrides: list[PortfolioTarget] = []
        for pos in cache.positions():
            if pos.is_flat or pos.avg_entry_price <= 0:
                continue
            price = cache.last_price(pos.symbol)
            if price is None:
                continue
            pnl_pct = (price - pos.avg_entry_price) / pos.avg_entry_price
            if pos.is_short:
                pnl_pct = -pnl_pct
            if pnl_pct <= -self.max_drawdown_pct:
                overrides.append(PortfolioTarget(pos.symbol, 0.0, tag="max_dd_liquidation"))
        return overrides


class ExecutionModel(ABC):
    @abstractmethod
    def execute(
        self,
        targets: Sequence[PortfolioTarget],
        cache: Cache,
        bus: MessageBus,
    ) -> list[Order]:
        """Translate PortfolioTargets into Orders (ordered by margin impact)."""


class ImmediateExecutionModel(ExecutionModel):
    """Executes target deltas immediately, accounting for open orders and margin impact."""

    def __init__(self, min_delta: float = 1e-6) -> None:
        self.min_delta = min_delta

    def execute(
        self,
        targets: Sequence[PortfolioTarget],
        cache: Cache,
        bus: MessageBus,
    ) -> list[Order]:
        # Order reductions/closes first to free margin (Lean OrderByMarginImpact)
        # Subtract pending open orders (Lean OrderSizing.GetUnorderedQuantity)
        deltas: list[tuple[bool, PortfolioTarget, float]] = []
        for tgt in targets:
            pos = cache.position(tgt.symbol)
            open_qty = sum(
                o.side.sign * (o.size - o.filled_size)
                for o in cache.open_orders(tgt.symbol)
                if not o.is_contingent
            )
            delta = tgt.quantity - (pos.size + open_qty)
            if abs(delta) < self.min_delta:
                continue
            is_reducing = abs(tgt.quantity) < abs(pos.size) or (tgt.quantity * pos.size < 0)
            deltas.append((is_reducing, tgt, delta))

        deltas.sort(key=lambda item: not item[0])  # True (reducing) first
        submitted: list[Order] = []
        for is_reducing, tgt, delta in deltas:
            order = Order(
                symbol=tgt.symbol,
                side=OrderSide.BUY if delta > 0 else OrderSide.SELL,
                size=abs(delta),
                order_type=OrderType.MARKET,
                reduce_only=is_reducing and tgt.quantity == 0.0,
                tag=tgt.tag,
            )
            bus.send("broker.submit", order)
            submitted.append(order)
        return submitted


class FrameworkRunner:
    """Orchestrates Universe -> Alpha -> Portfolio -> Risk -> Execution on each bar slice."""

    def __init__(
        self,
        alpha: AlphaModel,
        portfolio: PortfolioConstructionModel | None = None,
        risk: RiskManagementModel | None = None,
        execution: ExecutionModel | None = None,
        universe: UniverseSelectionModel | None = None,
    ) -> None:
        self.universe = universe
        self.alpha = alpha
        self.portfolio = portfolio or EqualWeightingPortfolioModel()
        self.risk = risk
        self.execution = execution or ImmediateExecutionModel()
        self.active_insights: list[Insight] = []
        self.insight_scores: list[dict[str, object]] = []

    def _score_expired_insights(self, bars: dict[str, Bar], now_ns: int, cache: Cache) -> None:
        for ins in self.active_insights:
            if not ins.is_expired(now_ns) or ins.direction is Direction.FLAT:
                continue
            ref_bar = cache.bars(ins.symbol)[-2] if len(cache.bars(ins.symbol)) >= 2 else None
            cur_bar = bars.get(ins.symbol)
            if ref_bar is not None and cur_bar is not None and ref_bar.close > 0:
                ret = (cur_bar.close - ref_bar.close) / ref_bar.close
                hit = (ret > 0 and ins.direction is Direction.UP) or (ret < 0 and ins.direction is Direction.DOWN)
                self.insight_scores.append(
                    {
                        "symbol": ins.symbol,
                        "source": ins.source_model,
                        "direction": int(ins.direction),
                        "realized_return": ret,
                        "correct": hit,
                    }
                )

    def step(
        self,
        bars: dict[str, Bar],
        cache: Cache,
        bus: MessageBus,
        clock: Clock,
    ) -> list[Order]:
        now = clock.timestamp_ns()
        if self.universe is not None:
            selected = set(self.universe.select_universe(now, cache))
            bars = {sym: b for sym, b in bars.items() if sym in selected}

        self._score_expired_insights(bars, now, cache)
        new_insights = self.alpha.update(bars, cache, clock)
        by_sym: dict[str, Insight] = {
            ins.symbol: ins for ins in self.active_insights if not ins.is_expired(now)
        }
        for ins in new_insights:
            by_sym[ins.symbol] = ins
        self.active_insights = list(by_sym.values())

        targets = self.portfolio.create_targets(self.active_insights, cache, clock)
        if self.risk is not None:
            overrides = self.risk.manage_risk(targets, cache, clock)
            merged: dict[str, PortfolioTarget] = {t.symbol: t for t in targets}
            for ov in overrides:
                merged[ov.symbol] = ov  # Risk overrides take precedence
            targets = list(merged.values())

        return self.execution.execute(targets, cache, bus)
