"""LiveEngine & StateStore for real-time trading (NautilusTrader LiveNode + TA-Lib streaming)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

from unified_bot.core.bus import MessageBus

if TYPE_CHECKING:
    from unified_bot.adapters.base import DataClient, ExecutionClient
from unified_bot.core.cache import Cache
from unified_bot.core.clock import LiveClock
from unified_bot.core.events import Order, Tick
from unified_bot.core.result import Ok
from unified_bot.indicators.stream import StreamIndicator
from unified_bot.risk.engine import RiskConfig, RiskEngine


class StateStore:
    """Lightweight JSON state persistence for open positions/orders across restarts."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def save(self, cache: Cache) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "positions": [
                {
                    "symbol": p.symbol,
                    "size": p.size,
                    "avg_entry_price": p.avg_entry_price,
                    "realized_pnl": p.realized_pnl,
                }
                for p in cache.positions()
            ],
            "open_orders": [
                {
                    "client_order_id": o.client_order_id,
                    "broker_ticket": o.broker_ticket,
                    "symbol": o.symbol,
                    "side": o.side.value,
                    "size": o.size,
                    "status": o.status.value,
                }
                for o in cache.open_orders()
            ],
        }
        self.path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def load(self) -> dict[str, Any]:
        if not self.path.exists():
            return {"positions": [], "open_orders": []}
        return json.loads(self.path.read_text(encoding="utf-8"))


class LiveEngine:
    """Asyncio live trading engine uniting LiveClock, RiskEngine, StreamIndicators, and MT5."""

    def __init__(
        self,
        data_client: DataClient,
        exec_client: ExecutionClient,
        *,
        risk_config: RiskConfig | None = None,
        state_path: str | Path | None = None,
        poll_interval_s: float = 1.0,
        reconcile_every_ticks: int = 10,
    ) -> None:
        self.clock = LiveClock()
        self.cache = Cache()
        self.bus = MessageBus()
        self.risk_engine = RiskEngine(self.cache, self.clock, config=risk_config)
        self.data_client = data_client
        self.exec_client = exec_client
        self.state_store = StateStore(state_path) if state_path else None
        self.poll_interval_s = poll_interval_s
        self.reconcile_every_ticks = reconcile_every_ticks
        self._streams: dict[str, StreamIndicator[Any]] = {}
        self._running = False
        self.bus.register("broker.submit", self._handle_submit)

    def register_stream(self, name: str, stream: StreamIndicator[Any]) -> None:
        self._streams[name] = stream

    def _handle_submit(self, order: object) -> None:
        if not isinstance(order, Order):
            return
        chk = self.risk_engine.check_order(order)
        if not isinstance(chk, Ok):
            self.bus.publish("order.rejected", order)
            return
        res = self.exec_client.submit_order(order)
        self.cache.add_order(order)
        if isinstance(res, Ok):
            pos = self.cache.position(order.symbol)
            filled = order.filled_size if order.filled_size > 0 else order.size
            pos.size = round(pos.size + order.side.sign * filled, 8)
            if order.filled_price is not None and not pos.is_flat:
                pos.avg_entry_price = order.filled_price
            self.bus.publish("order.filled", order)
        else:
            self.bus.publish("order.rejected", order)
        if self.state_store is not None:
            self.state_store.save(self.cache)

    def reconcile(self, symbols: list[str]) -> None:
        """Two-phase reconciliation of account, instruments, and open positions."""
        for sym in symbols:
            inst_res = self.data_client.get_instrument(sym)
            if isinstance(inst_res, Ok):
                self.cache.add_instrument(inst_res.value)
        acc_res = self.exec_client.get_account()
        if isinstance(acc_res, Ok):
            self.cache.update_account(acc_res.value)
            self.risk_engine.update_equity(acc_res.value.equity)
        pos_res = self.exec_client.get_positions()
        if isinstance(pos_res, Ok):
            open_symbols: set[str] = set()
            for p in pos_res.value:
                open_symbols.add(p.symbol)
                cached = self.cache.position(p.symbol)
                cached.size = p.size
                cached.avg_entry_price = p.avg_entry_price
            # A position closed broker-side (SL/TP/time-stop) must become FLAT in the cache, otherwise the
            # bot believes a trade is still open and never enters again.
            for sym in symbols:
                if sym not in open_symbols:
                    self.cache.position(sym).size = 0.0

    async def run(
        self,
        symbols: list[str],
        on_tick: Callable[[Tick, dict[str, StreamIndicator[Any]], LiveEngine], None],
        *,
        max_cycles: int | None = None,
    ) -> None:
        """Start data/execution clients, reconcile, and run live polling loop."""
        if not isinstance(self.data_client.connect(), Ok):
            return
        if self.exec_client is not self.data_client:
            if not isinstance(self.exec_client.connect(), Ok):
                self.data_client.disconnect()
                return

        self.reconcile(symbols)
        self._running = True
        cycle = 0
        try:
            while self._running and (max_cycles is None or cycle < max_cycles):
                self.clock.poll_due()
                for sym in symbols:
                    tick_res = self.data_client.get_tick(sym)
                    if isinstance(tick_res, Ok):
                        tick = tick_res.value
                        self.cache.add_tick(tick)
                        on_tick(tick, self._streams, self)
                self.bus.drain_commands()
                cycle += 1
                if cycle % self.reconcile_every_ticks == 0:
                    self.reconcile(symbols)
                await asyncio.sleep(self.poll_interval_s)
        finally:
            self._running = False
            if self.state_store is not None:
                self.state_store.save(self.cache)
            self.data_client.disconnect()
            if self.exec_client is not self.data_client:
                self.exec_client.disconnect()

    def stop(self) -> None:
        self._running = False
