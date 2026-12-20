"""Central in-memory Cache (inspired by NautilusTrader's Cache)."""

from __future__ import annotations

from collections import defaultdict, deque

from unified_bot.core.events import (
    AccountState,
    Bar,
    Instrument,
    Order,
    Position,
    Tick,
    Trade,
)


class Cache:
    """Single source of truth for instruments, market history, orders, trades, and positions."""

    def __init__(self, max_history: int = 5000) -> None:
        self._max_history = max_history
        self._instruments: dict[str, Instrument] = {}
        self._bars: dict[tuple[str, str], deque[Bar]] = defaultdict(
            lambda: deque(maxlen=self._max_history)
        )
        self._ticks: dict[str, deque[Tick]] = defaultdict(
            lambda: deque(maxlen=self._max_history)
        )
        self._orders: dict[str, Order] = {}
        self._open_trades: dict[str, Trade] = {}
        self._closed_trades: list[Trade] = []
        self._positions: dict[str, Position] = {}
        self._account: AccountState | None = None

    # ---- Instruments ----
    def add_instrument(self, instrument: Instrument) -> None:
        self._instruments[instrument.symbol] = instrument

    def instrument(self, symbol: str) -> Instrument | None:
        return self._instruments.get(symbol)

    def instruments(self) -> list[Instrument]:
        return list(self._instruments.values())

    # ---- Market Data ----
    def add_bar(self, bar: Bar) -> None:
        self._bars[(bar.symbol, bar.timeframe)].append(bar)

    def bars(self, symbol: str, timeframe: str = "1D") -> list[Bar]:
        return list(self._bars[(symbol, timeframe)])

    def last_bar(self, symbol: str, timeframe: str = "1D") -> Bar | None:
        dq = self._bars.get((symbol, timeframe))
        return dq[-1] if dq else None

    def add_tick(self, tick: Tick) -> None:
        self._ticks[tick.symbol].append(tick)

    def last_tick(self, symbol: str) -> Tick | None:
        dq = self._ticks.get(symbol)
        return dq[-1] if dq else None

    def last_price(self, symbol: str) -> float | None:
        tick = self.last_tick(symbol)
        if tick is not None:
            return tick.mid
        for (sym, _tf), dq in self._bars.items():
            if sym == symbol and dq:
                return dq[-1].close
        return None

    # ---- Orders & Trades ----
    def add_order(self, order: Order) -> None:
        self._orders[order.client_order_id] = order

    def order(self, client_order_id: str) -> Order | None:
        return self._orders.get(client_order_id)

    def open_orders(self, symbol: str | None = None) -> list[Order]:
        return [
            o
            for o in self._orders.values()
            if o.is_open and (symbol is None or o.symbol == symbol)
        ]

    def add_open_trade(self, trade: Trade) -> None:
        self._open_trades[trade.trade_id] = trade

    def close_trade(self, trade_id: str) -> Trade | None:
        trade = self._open_trades.pop(trade_id, None)
        if trade is not None:
            self._closed_trades.append(trade)
        return trade

    def open_trades(self, symbol: str | None = None) -> list[Trade]:
        return [
            t
            for t in self._open_trades.values()
            if symbol is None or t.symbol == symbol
        ]

    def closed_trades(self, symbol: str | None = None) -> list[Trade]:
        if symbol is None:
            return list(self._closed_trades)
        return [t for t in self._closed_trades if t.symbol == symbol]

    # ---- Positions & Account ----
    def position(self, symbol: str) -> Position:
        if symbol not in self._positions:
            self._positions[symbol] = Position(symbol=symbol)
        return self._positions[symbol]

    def positions(self) -> list[Position]:
        return [p for p in self._positions.values() if not p.is_flat]

    def update_account(self, account: AccountState) -> None:
        self._account = account

    def account(self) -> AccountState | None:
        return self._account
