"""SimulatedBroker supporting market/limit/stop orders, bracket SL/TP, spread,
volume-share slippage, commission, margin checks, partial-close SL/TP sync,
and hedging vs FIFO netting (Backtesting.py + Backtrader + Lean).
"""

from __future__ import annotations

from unified_bot.core.bus import MessageBus
from unified_bot.core.cache import Cache
from unified_bot.core.clock import Clock
from unified_bot.core.events import (
    AccountState,
    Bar,
    Order,
    OrderSide,
    OrderStatus,
    OrderType,
    Trade,
    TradeError,
)
from unified_bot.core.result import Err, Ok, Result
from unified_bot.risk.engine import RiskEngine


class SimulatedBroker:
    """Deterministic OHLC bar-by-bar broker simulator."""

    def __init__(
        self,
        cache: Cache,
        bus: MessageBus,
        clock: Clock,
        risk_engine: RiskEngine,
        *,
        initial_cash: float = 10_000.0,
        commission_pct: float = 0.001,
        spread_pct: float = 0.0,
        slippage_pct: float = 0.0,
        volume_impact: float = 0.0,
        maintenance_margin_ratio: float = 0.25,
        hedging: bool = False,
        trade_on_close: bool = False,
    ) -> None:
        self.cache = cache
        self.bus = bus
        self.clock = clock
        self.risk_engine = risk_engine
        self.initial_cash = float(initial_cash)
        self.cash = float(initial_cash)
        self.commission_pct = float(commission_pct)
        self.spread_pct = float(spread_pct)
        self.slippage_pct = float(slippage_pct)
        self.volume_impact = float(volume_impact)
        self.maintenance_margin_ratio = float(maintenance_margin_ratio)
        self.hedging = hedging
        self.trade_on_close = trade_on_close
        self.realized_pnl = 0.0
        self._pending_orders: list[Order] = []

        self.cache.update_account(
            AccountState(
                cash=self.cash,
                initial_cash=self.initial_cash,
                equity=self.cash,
                timestamp_ns=self.clock.timestamp_ns(),
            )
        )

    def submit_order(self, order: Order, ref_price: float | None = None) -> Result[Order, TradeError]:
        res = self.risk_engine.check_order(order, ref_price=ref_price)
        if isinstance(res, Err):
            order.status = OrderStatus.REJECTED
            order.reject_reason = res.error.message
            order.updated_ns = self.clock.timestamp_ns()
            self.cache.add_order(order)
            self.bus.publish("order.rejected", order)
            return res

        order.status = OrderStatus.ACCEPTED
        order.created_ns = self.clock.timestamp_ns()
        order.updated_ns = order.created_ns
        self.cache.add_order(order)
        if order.is_contingent:
            self._pending_orders.insert(0, order)
        else:
            self._pending_orders.append(order)
        self.bus.publish("order.accepted", order)
        return Ok(order)

    def cancel_order(self, client_order_id: str) -> bool:
        for i, o in enumerate(self._pending_orders):
            if o.client_order_id == client_order_id:
                o.status = OrderStatus.CANCELED
                o.updated_ns = self.clock.timestamp_ns()
                self._pending_orders.pop(i)
                self.bus.publish("order.canceled", o)
                return True
        return False

    def cancel_contingent_for_trade(self, trade_id: str) -> None:
        to_cancel = [o.client_order_id for o in self._pending_orders if o.parent_trade_id == trade_id]
        for oid in to_cancel:
            self.cancel_order(oid)

    def _sync_contingent_size(self, trade_id: str, new_size: float) -> None:
        for o in self._pending_orders:
            if o.parent_trade_id == trade_id:
                o.size = new_size

    def _adjust_price(self, price: float, side: OrderSide, order_size: float = 0.0, bar_volume: float = 0.0) -> float:
        vol_slip = 0.0
        if self.volume_impact > 0 and bar_volume > 0 and order_size > 0:
            share = min(order_size / bar_volume, 0.25)
            vol_slip = (share * share) * self.volume_impact
        adj = 0.5 * self.spread_pct + self.slippage_pct + vol_slip
        return price * (1.0 + adj) if side is OrderSide.BUY else price * (1.0 - adj)

    def process_bar(self, bar: Bar, bar_index: int) -> None:
        """Evaluate pending orders against current bar OHLC, check margin call, and update equity."""
        reprocess = True
        while reprocess:
            reprocess = False
            for order in list(self._pending_orders):
                if order.symbol != bar.symbol or not order.is_open:
                    continue
                fill_price = self._check_trigger_and_fill(order, bar)
                if fill_price is None:
                    continue
                self._pending_orders.remove(order)
                created_bracket = self._execute_fill(order, fill_price, bar_index)
                if created_bracket:
                    reprocess = True

        self._update_account(bar)
        self._check_margin_call(bar, bar_index)

    def _check_trigger_and_fill(self, order: Order, bar: Bar) -> float | None:
        if order.order_type is OrderType.MARKET:
            base = bar.close if (self.trade_on_close and not order.is_contingent) else bar.open
            return self._adjust_price(base, order.side, order.size, bar.volume)

        if order.order_type is OrderType.STOP:
            assert order.stop_price is not None
            if order.side is OrderSide.BUY and bar.high >= order.stop_price:
                base = max(bar.open, order.stop_price)
                return self._adjust_price(base, order.side, order.size, bar.volume)
            if order.side is OrderSide.SELL and bar.low <= order.stop_price:
                base = min(bar.open, order.stop_price)
                return self._adjust_price(base, order.side, order.size, bar.volume)
            return None

        if order.order_type is OrderType.LIMIT:
            assert order.limit_price is not None
            if order.side is OrderSide.BUY and bar.low <= order.limit_price:
                base = min(bar.open, order.limit_price)
                return self._adjust_price(base, order.side, order.size, bar.volume)
            if order.side is OrderSide.SELL and bar.high >= order.limit_price:
                base = max(bar.open, order.limit_price)
                return self._adjust_price(base, order.side, order.size, bar.volume)
            return None

        if order.order_type is OrderType.STOP_LIMIT:
            assert order.stop_price is not None and order.limit_price is not None
            triggered = (
                (order.side is OrderSide.BUY and bar.high >= order.stop_price)
                or (order.side is OrderSide.SELL and bar.low <= order.stop_price)
            )
            if not triggered:
                return None
            order.order_type = OrderType.LIMIT
            order.stop_price = None
            return self._check_trigger_and_fill(order, bar)

        return None

    def _compute_margin_used(self, ref_bar: Bar | None = None) -> float:
        margin_used = 0.0
        for t in self.cache.open_trades():
            inst = self.cache.instrument(t.symbol)
            lot = inst.lot_size if inst is not None else 1.0
            mrate = inst.margin_rate if inst is not None else 1.0
            p = (
                ref_bar.close
                if (ref_bar is not None and t.symbol == ref_bar.symbol)
                else (self.cache.last_price(t.symbol) or t.entry_price)
            )
            margin_used += abs(t.size * lot * p) * mrate
        return margin_used

    def _execute_fill(self, order: Order, fill_price: float, bar_index: int) -> bool:
        inst = self.cache.instrument(order.symbol)
        lot = inst.lot_size if inst is not None else 1.0
        comm = abs(order.size * lot * fill_price) * self.commission_pct

        # 1. Contingent close order for an existing trade (SL/TP)
        if order.parent_trade_id is not None:
            order.status = OrderStatus.FILLED
            order.filled_size = order.size
            order.filled_price = fill_price
            order.commission = comm
            order.updated_ns = self.clock.timestamp_ns()
            self.cash -= comm
            for t in self.cache.open_trades(order.symbol):
                if t.trade_id == order.parent_trade_id:
                    self._close_trade(t, order.size, fill_price, comm, bar_index)
                    break
            self.bus.publish("order.filled", order)
            return False

        # 2. FIFO netting against opposite trades if hedging=False
        remaining = order.size
        if not self.hedging:
            for t in list(self.cache.open_trades(order.symbol)):
                if t.side is order.side or remaining <= 1e-12:
                    continue
                close_qty = min(remaining, t.size)
                self._close_trade(t, close_qty, fill_price, 0.0, bar_index)
                remaining -= close_qty

        if remaining <= 1e-12:
            order.status = OrderStatus.FILLED
            order.filled_size = order.size
            order.filled_price = fill_price
            order.commission = comm
            order.updated_ns = self.clock.timestamp_ns()
            self.cash -= comm
            self.bus.publish("order.filled", order)
            return False

        # Margin check before opening remaining size
        acc = self.cache.account()
        mrate = inst.margin_rate if inst is not None else 1.0
        if acc is not None and mrate > 0:
            req_margin = abs(remaining * lot * fill_price) * mrate
            if req_margin + comm > acc.free_margin + 1e-9:
                order.status = OrderStatus.REJECTED
                order.reject_reason = "Insufficient free margin on fill"
                order.updated_ns = self.clock.timestamp_ns()
                self.bus.publish("order.rejected", order)
                return False

        order.status = OrderStatus.FILLED
        order.filled_size = order.size
        order.filled_price = fill_price
        order.commission = comm
        order.updated_ns = self.clock.timestamp_ns()
        self.cash -= comm

        # 3. Open new trade with remaining size
        trade = Trade(
            symbol=order.symbol,
            side=order.side,
            size=remaining,
            entry_price=fill_price,
            entry_ns=self.clock.timestamp_ns(),
            entry_bar=bar_index,
            lot_size=lot,
            sl=order.sl,
            tp=order.tp,
            commission=comm,
            tag=order.tag,
        )
        self.cache.add_open_trade(trade)
        self._update_position(order.symbol, order.side.sign * remaining, fill_price)

        created_bracket = False
        if trade.sl is not None:
            sl_order = Order(
                symbol=trade.symbol,
                side=trade.side.opposite,
                size=trade.size,
                order_type=OrderType.STOP,
                stop_price=trade.sl,
                reduce_only=True,
                is_contingent=True,
                parent_trade_id=trade.trade_id,
                tag="SL",
            )
            self.submit_order(sl_order, ref_price=trade.sl)
            created_bracket = True
        if trade.tp is not None:
            tp_order = Order(
                symbol=trade.symbol,
                side=trade.side.opposite,
                size=trade.size,
                order_type=OrderType.LIMIT,
                limit_price=trade.tp,
                reduce_only=True,
                is_contingent=True,
                parent_trade_id=trade.trade_id,
                tag="TP",
            )
            self.submit_order(tp_order, ref_price=trade.tp)
            created_bracket = True

        self.bus.publish("order.filled", order)
        self.bus.publish("trade.opened", trade)
        return created_bracket

    def _close_trade(
        self,
        trade: Trade,
        qty: float,
        exit_price: float,
        exit_comm: float,
        bar_index: int,
    ) -> None:
        pnl_gross = trade.side.sign * qty * trade.lot_size * (exit_price - trade.entry_price) * trade.quote_to_account_rate
        net_pnl = pnl_gross - exit_comm
        self.cash += pnl_gross
        self.realized_pnl += net_pnl

        pos = self.cache.position(trade.symbol)
        pos.realized_pnl += net_pnl

        if abs(qty - trade.size) < 1e-12:
            trade.exit_price = exit_price
            trade.exit_ns = self.clock.timestamp_ns()
            trade.exit_bar = bar_index
            trade.commission += exit_comm
            self.cache.close_trade(trade.trade_id)
            self.cancel_contingent_for_trade(trade.trade_id)
            self.bus.publish("trade.closed", trade)
        else:
            closed = Trade(
                symbol=trade.symbol,
                side=trade.side,
                size=qty,
                entry_price=trade.entry_price,
                entry_ns=trade.entry_ns,
                entry_bar=trade.entry_bar,
                lot_size=trade.lot_size,
                quote_to_account_rate=trade.quote_to_account_rate,
                exit_price=exit_price,
                exit_ns=self.clock.timestamp_ns(),
                exit_bar=bar_index,
                commission=exit_comm,
                tag=trade.tag,
            )
            trade.size -= qty
            self._sync_contingent_size(trade.trade_id, trade.size)
            self.cache._closed_trades.append(closed)
            self.bus.publish("trade.closed", closed)

        self._update_position(trade.symbol, -trade.side.sign * qty, exit_price)

    def _update_position(self, symbol: str, delta_signed: float, price: float) -> None:
        pos = self.cache.position(symbol)
        new_size = pos.size + delta_signed
        if abs(new_size) < 1e-12:
            pos.size = 0.0
            pos.avg_entry_price = 0.0
        elif pos.size == 0.0 or (pos.size * delta_signed > 0):
            total_cost = abs(pos.size) * pos.avg_entry_price + abs(delta_signed) * price
            pos.avg_entry_price = total_cost / abs(new_size)
            pos.size = new_size
        elif pos.size * new_size > 0:
            pos.size = new_size
        else:
            pos.size = new_size
            pos.avg_entry_price = price

    def _update_account(self, bar: Bar) -> None:
        unrealized = 0.0
        for t in self.cache.open_trades():
            p = bar.close if t.symbol == bar.symbol else (self.cache.last_price(t.symbol) or t.entry_price)
            unrealized += t.unrealized_pnl(p)
        equity = self.cash + unrealized
        margin_used = self._compute_margin_used(bar)
        self.risk_engine.update_equity(equity)
        self.cache.update_account(
            AccountState(
                cash=self.cash,
                initial_cash=self.initial_cash,
                equity=equity,
                margin_used=margin_used,
                realized_pnl=self.realized_pnl,
                unrealized_pnl=unrealized,
                timestamp_ns=self.clock.timestamp_ns(),
            )
        )

    def _check_margin_call(self, bar: Bar, bar_index: int) -> None:
        acc = self.cache.account()
        if acc is None or acc.margin_used <= 0:
            return
        maint_req = acc.margin_used * self.maintenance_margin_ratio
        if acc.equity <= maint_req or acc.equity <= 0:
            for t in list(self.cache.open_trades(bar.symbol)):
                self._close_trade(t, t.size, bar.close, 0.0, bar_index)
            self._update_account(bar)
