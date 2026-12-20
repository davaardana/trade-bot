"""MetaTrader 5 adapters integrating ``open-mt5-gateway`` (cross-platform reverse-TCP)
and ``PythonMetaTrader5==3.0.2`` (typed Result/Stop/RetryPolicy Windows bridge).
"""

from __future__ import annotations

import time
from decimal import Decimal

import PythonMetaTrader5 as pmt5
from open_mt5_gateway import (
    GatewayConfig,
    OpenMT5Client,
    OpenMT5GatewayServer,
    OrderRequest as GatewayOrderRequest,
)

from unified_bot.adapters.base import DataClient, ExecutionClient, RetryPolicy
from unified_bot.core.events import (
    AccountState,
    Instrument,
    Order,
    OrderSide,
    OrderStatus,
    OrderType,
    Position,
    Tick,
    TradeError,
)
from unified_bot.core.result import Err, Ok, Result


class MT5GatewayAdapter(DataClient, ExecutionClient):
    """Cross-platform MT5 adapter using ``open_mt5_gateway.OpenMT5GatewayServer``.

    Works on macOS/Linux/Windows by accepting NDJSON TCP connections from the
    ``OpenMT5Gateway.mq5`` Expert Advisor running in MetaTrader 5.
    """

    def __init__(
        self,
        config: GatewayConfig | None = None,
        connect_timeout: float = 10.0,
        retry: RetryPolicy | None = None,
    ) -> None:
        self.config = config or GatewayConfig()
        self.connect_timeout = connect_timeout
        self.retry = retry or RetryPolicy()
        self._server = OpenMT5GatewayServer(self.config)
        self._client = OpenMT5Client(self._server)
        self._tracked_positions: dict[str, Position] = {}

    @property
    def server(self) -> OpenMT5GatewayServer:
        return self._server

    @property
    def client(self) -> OpenMT5Client:
        return self._client

    def connect(self) -> Result[None, TradeError]:
        try:
            self._server.start()
            if not self._server.wait_for_connection(timeout=self.connect_timeout):
                return Err(TradeError("MT5_TIMEOUT", "Timed out waiting for MT5 EA connection", retryable=True))
            return Ok(None)
        except OSError as exc:
            return Err(TradeError("MT5_GATEWAY_ERROR", str(exc)))

    def disconnect(self) -> None:
        self._server.stop()

    def get_instrument(self, symbol: str) -> Result[Instrument, TradeError]:
        def _call() -> Result[Instrument, TradeError]:
            if not self._server.is_connected:
                return Err(TradeError("MT5_DISCONNECTED", "MT5 EA not connected", retryable=True))
            try:
                spec = self._client.get_symbol_spec(symbol)
                return Ok(
                    Instrument(
                        symbol=spec.resolved_symbol,
                        point=float(spec.point),
                        digits=spec.digits,
                        volume_min=float(spec.volume_min),
                        volume_max=float(spec.volume_max),
                        volume_step=float(spec.volume_step),
                        trade_allowed=spec.trade_allowed,
                    )
                )
            except Exception as exc:
                return Err(TradeError("MT5_SYMBOL_ERROR", str(exc), retryable=True))

        return self.retry.run(_call)

    def get_tick(self, symbol: str) -> Result[Tick, TradeError]:
        def _call() -> Result[Tick, TradeError]:
            if not self._server.is_connected:
                return Err(TradeError("MT5_DISCONNECTED", "MT5 EA not connected", retryable=True))
            try:
                spec = self._client.get_symbol_spec(symbol)
                return Ok(
                    Tick(
                        symbol=spec.resolved_symbol,
                        timestamp_ns=time.time_ns(),
                        bid=float(spec.bid),
                        ask=float(spec.ask),
                    )
                )
            except Exception as exc:
                return Err(TradeError("MT5_TICK_ERROR", str(exc), retryable=True))

        return self.retry.run(_call)

    def get_account(self) -> Result[AccountState, TradeError]:
        def _call() -> Result[AccountState, TradeError]:
            if not self._server.is_connected:
                return Err(TradeError("MT5_DISCONNECTED", "MT5 EA not connected", retryable=True))
            try:
                acc = self._client.get_account()
                bal = float(acc.balance)
                eq = float(acc.equity)
                return Ok(
                    AccountState(
                        cash=bal,
                        initial_cash=bal,
                        equity=eq,
                        unrealized_pnl=eq - bal,
                        timestamp_ns=time.time_ns(),
                    )
                )
            except Exception as exc:
                return Err(TradeError("MT5_ACCOUNT_ERROR", str(exc), retryable=True))

        return self.retry.run(_call)

    def submit_order(self, order: Order) -> Result[Order, TradeError]:
        if order.order_type is not OrderType.MARKET:
            return Err(
                TradeError(
                    "MT5_GATEWAY_UNSUPPORTED_ORDER_TYPE",
                    f"OpenMT5Gateway supports MARKET orders only, got {order.order_type.value}",
                )
            )

        def _call() -> Result[Order, TradeError]:
            if not self._server.is_connected:
                return Err(TradeError("MT5_DISCONNECTED", "MT5 EA not connected", retryable=True))
            req = GatewayOrderRequest(
                external_id=order.client_order_id,
                symbol=order.symbol,
                side="buy" if order.side is OrderSide.BUY else "sell",
                volume=Decimal(str(order.size)),
                stop_loss=Decimal(str(order.sl)) if order.sl is not None else Decimal("0"),
                take_profit=Decimal(str(order.tp)) if order.tp is not None else None,
                comment=order.tag,
            )
            try:
                res = self._client.submit_order(req)
                if not res.accepted:
                    order.status = OrderStatus.REJECTED
                    order.reject_reason = res.reject_reason
                    return Err(TradeError("MT5_ORDER_REJECTED", res.reject_reason or res.status))
                order.status = OrderStatus.FILLED
                order.broker_ticket = res.broker_ticket
                order.filled_size = order.size
                order.filled_price = float(res.filled_price) if res.filled_price is not None else None
                pos = self._tracked_positions.setdefault(order.symbol, Position(symbol=order.symbol))
                pos.size += order.side.sign * order.size
                if order.filled_price is not None and not pos.is_flat:
                    pos.avg_entry_price = order.filled_price
                return Ok(order)
            except Exception as exc:
                return Err(TradeError("MT5_EXEC_ERROR", str(exc), retryable=True))

        return self.retry.run(_call)

    def modify_sl_tp(self, ticket: str, sl: float | None = None, tp: float | None = None) -> Result[None, TradeError]:
        if not self._server.is_connected:
            return Err(TradeError("MT5_DISCONNECTED", "MT5 EA not connected", retryable=True))
        try:
            ok = self._client.modify_position(
                ticket,
                stop_loss=Decimal(str(sl)) if sl is not None else Decimal("0"),
                take_profit=Decimal(str(tp)) if tp is not None else None,
            )
            if not ok:
                return Err(TradeError("MT5_MODIFY_FAILED", "ORDER_MODIFY rejected by MT5"))
            return Ok(None)
        except Exception as exc:
            return Err(TradeError("MT5_MODIFY_ERROR", str(exc), retryable=True))

    def close_position(self, ticket: str, volume: float | None = None) -> Result[None, TradeError]:
        if not self._server.is_connected:
            return Err(TradeError("MT5_DISCONNECTED", "MT5 EA not connected", retryable=True))
        try:
            if volume is None:
                cnt = self._client.close_all(reason="close_position")
                if cnt <= 0:
                    return Err(TradeError("MT5_CLOSE_FAILED", "No positions closed"))
                self._tracked_positions.clear()
                return Ok(None)
            ok = self._client.close_partial(ticket, Decimal(str(volume)))
            if not ok:
                return Err(TradeError("MT5_CLOSE_FAILED", "POSITION_CLOSE_PARTIAL rejected by MT5"))
            for sym, pos in list(self._tracked_positions.items()):
                if not pos.is_flat:
                    sign = 1.0 if pos.size > 0 else -1.0
                    pos.size = round(pos.size - sign * min(abs(pos.size), volume), 8)
                    if pos.is_flat:
                        del self._tracked_positions[sym]
                    break
            return Ok(None)
        except Exception as exc:
            return Err(TradeError("MT5_CLOSE_ERROR", str(exc), retryable=True))

    def get_positions(self, symbol: str | None = None) -> Result[list[Position], TradeError]:
        """Reconciles tracked positions against live telemetry snapshot."""
        telem = self._server.latest_telemetry
        if telem is not None and telem.open_positions == 0:
            self._tracked_positions.clear()
        positions = [p for p in self._tracked_positions.values() if not p.is_flat]
        if symbol is not None:
            positions = [p for p in positions if p.symbol == symbol]
        return Ok(positions)


class MT5DirectAdapter(DataClient, ExecutionClient):
    """Native Windows MetaTrader 5 adapter powered by ``PythonMetaTrader5==3.0.2``."""

    def __init__(
        self,
        login: int,
        password: str,
        server: str,
        *,
        magic: int = 202601,
        deviation: int = 20,
        retry: RetryPolicy | None = None,
    ) -> None:
        self.login = login
        self.password = password
        self.server = server
        self.magic = magic
        self.deviation = deviation
        self.retry = retry or RetryPolicy()
        self._trader: pmt5.Trader | None = None

    def connect(self) -> Result[None, TradeError]:
        res = pmt5.connect(
            self.login,
            self.password,
            self.server,
            magic=self.magic,
            deviation=self.deviation,
        )
        if isinstance(res, pmt5.Err):
            return Err(TradeError(str(res.error.kind), res.error.message))
        self._trader = res.value
        return Ok(None)

    def disconnect(self) -> None:
        if self._trader is not None:
            self._trader.close()
            self._trader = None

    def get_instrument(self, symbol: str) -> Result[Instrument, TradeError]:
        if self._trader is None:
            return Err(TradeError("MT5_NOT_CONNECTED", "Call connect() first"))
        return Ok(Instrument(symbol=symbol))

    def get_tick(self, symbol: str) -> Result[Tick, TradeError]:
        def _call() -> Result[Tick, TradeError]:
            if self._trader is None:
                return Err(TradeError("MT5_NOT_CONNECTED", "Call connect() first"))
            res = self._trader.tick(symbol)
            if isinstance(res, pmt5.Err):
                return Err(TradeError(str(res.error.kind), res.error.message, retryable=True))
            t = res.value
            return Ok(Tick(symbol=symbol, timestamp_ns=time.time_ns(), bid=t.bid, ask=t.ask))

        return self.retry.run(_call)

    def get_account(self) -> Result[AccountState, TradeError]:
        if self._trader is None:
            return Err(TradeError("MT5_NOT_CONNECTED", "Call connect() first"))
        res = self._trader.account()
        if isinstance(res, pmt5.Err):
            return Err(TradeError(str(res.error.kind), res.error.message))
        a = res.value
        return Ok(
            AccountState(
                cash=float(a.balance),
                initial_cash=float(a.balance),
                equity=float(a.equity),
                unrealized_pnl=float(a.equity - a.balance),
                timestamp_ns=time.time_ns(),
            )
        )

    def submit_order(self, order: Order) -> Result[Order, TradeError]:
        if self._trader is None:
            return Err(TradeError("MT5_NOT_CONNECTED", "Call connect() first"))
        side = "buy" if order.side is OrderSide.BUY else "sell"
        sl = pmt5.Stop.price(order.sl) if order.sl is not None else None
        tp = pmt5.Stop.price(order.tp) if order.tp is not None else None

        if order.order_type is OrderType.LIMIT and order.limit_price is not None:
            res = self._trader.place_limit_order(order.symbol, side, order.size, order.limit_price, sl=sl, tp=tp, comment=order.tag)
        elif order.order_type is OrderType.STOP and order.stop_price is not None:
            res = self._trader.place_stop_order(order.symbol, side, order.size, order.stop_price, sl=sl, tp=tp, comment=order.tag)
        else:
            res = self._trader.open_position(order.symbol, side, order.size, sl=sl, tp=tp, comment=order.tag)

        if isinstance(res, pmt5.Err):
            order.status = OrderStatus.REJECTED
            order.reject_reason = res.error.message
            return Err(TradeError(str(res.error.kind), res.error.message))
        receipt = res.value
        order.status = OrderStatus.FILLED if order.order_type is OrderType.MARKET else OrderStatus.ACCEPTED
        order.broker_ticket = str(receipt.order)
        order.filled_size = float(receipt.volume)
        order.filled_price = float(receipt.price)
        return Ok(order)

    def modify_sl_tp(self, ticket: str, sl: float | None = None, tp: float | None = None) -> Result[None, TradeError]:
        if self._trader is None:
            return Err(TradeError("MT5_NOT_CONNECTED", "Call connect() first"))
        res = self._trader.modify_position(
            int(ticket),
            sl=pmt5.Stop.price(sl) if sl is not None else None,
            tp=pmt5.Stop.price(tp) if tp is not None else None,
        )
        if isinstance(res, pmt5.Err):
            return Err(TradeError(str(res.error.kind), res.error.message))
        return Ok(None)

    def close_position(self, ticket: str, volume: float | None = None) -> Result[None, TradeError]:
        if self._trader is None:
            return Err(TradeError("MT5_NOT_CONNECTED", "Call connect() first"))
        res = self._trader.close_position(int(ticket), volume=volume)
        if isinstance(res, pmt5.Err):
            return Err(TradeError(str(res.error.kind), res.error.message))
        return Ok(None)

    def get_positions(self, symbol: str | None = None) -> Result[list[Position], TradeError]:
        if self._trader is None:
            return Err(TradeError("MT5_NOT_CONNECTED", "Call connect() first"))
        res = self._trader.positions(symbol=symbol)
        if isinstance(res, pmt5.Err):
            return Err(TradeError(str(res.error.kind), res.error.message))
        out: list[Position] = []
        for p in res.value:
            sign = 1.0 if p.side == pmt5.Side.BUY else -1.0
            out.append(Position(symbol=p.symbol, size=sign * p.volume, avg_entry_price=p.price_open))
        return Ok(out)
