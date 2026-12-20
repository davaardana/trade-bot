"""MT5-specific symbol profiles, lot/stop-level validation, and live Tick-to-Bar builder."""

from __future__ import annotations

from dataclasses import dataclass

from unified_bot.core.events import Bar, Instrument, OrderSide, Tick, TradeError
from unified_bot.core.result import Err, Ok, Result


@dataclass(frozen=True, slots=True)
class MT5SymbolProfile:
    """MT5 contract & pip specification for accurate FX/Gold/Index/Crypto sizing."""

    symbol: str
    contract_size: float = 100_000.0
    pip_size: float = 0.0001
    point: float = 0.00001
    digits: int = 5
    volume_min: float = 0.01
    volume_max: float = 100.0
    volume_step: float = 0.01
    stops_level_points: int = 10
    swap_long_points: float = 0.0
    swap_short_points: float = 0.0

    def to_instrument(self, margin_rate: float = 0.01) -> Instrument:
        return Instrument(
            symbol=self.symbol,
            point=self.point,
            digits=self.digits,
            lot_size=self.contract_size,
            volume_min=self.volume_min,
            volume_max=self.volume_max,
            volume_step=self.volume_step,
            margin_rate=margin_rate,
        )

    def spread_pips(self, bid: float, ask: float) -> float:
        return max(0.0, (ask - bid) / self.pip_size)


def get_mt5_symbol_profile(symbol: str) -> MT5SymbolProfile:
    """Return sensible MT5 defaults by symbol class (FX, JPY, Gold, Crypto, Index)."""
    u = symbol.upper()
    if "XAU" in u or "GOLD" in u:
        return MT5SymbolProfile(symbol=symbol, contract_size=100.0, pip_size=0.10, point=0.01, digits=2, stops_level_points=20)
    if "XAG" in u or "SILVER" in u:
        return MT5SymbolProfile(symbol=symbol, contract_size=5000.0, pip_size=0.01, point=0.001, digits=3, stops_level_points=20)
    if "JPY" in u:
        return MT5SymbolProfile(symbol=symbol, contract_size=100_000.0, pip_size=0.01, point=0.001, digits=3, stops_level_points=10)
    if "BTC" in u or "ETH" in u:
        return MT5SymbolProfile(symbol=symbol, contract_size=1.0, pip_size=1.0, point=0.01, digits=2, stops_level_points=50)
    if any(idx in u for idx in ("US30", "NAS100", "US500", "GER40", "SPX")):
        return MT5SymbolProfile(symbol=symbol, contract_size=1.0, pip_size=1.0, point=0.01, digits=2, stops_level_points=20)
    return MT5SymbolProfile(symbol=symbol)


def validate_mt5_stops(
    side: OrderSide,
    bid: float,
    ask: float,
    sl: float | None,
    tp: float | None,
    point: float,
    stops_level_points: int = 10,
) -> Result[None, TradeError]:
    """Validate SL/TP against MT5 broker TRADE_STOPS_LEVEL before order submission."""
    min_dist = stops_level_points * point
    if side is OrderSide.BUY:
        if sl is not None and (bid - sl) < min_dist - 1e-12:
            return Err(TradeError("MT5_INVALID_SL", f"BUY SL {sl} too close to bid {bid} (min {min_dist})"))
        if tp is not None and (tp - ask) < min_dist - 1e-12:
            return Err(TradeError("MT5_INVALID_TP", f"BUY TP {tp} too close to ask {ask} (min {min_dist})"))
    else:
        if sl is not None and (sl - ask) < min_dist - 1e-12:
            return Err(TradeError("MT5_INVALID_SL", f"SELL SL {sl} too close to ask {ask} (min {min_dist})"))
        if tp is not None and (bid - tp) < min_dist - 1e-12:
            return Err(TradeError("MT5_INVALID_TP", f"SELL TP {tp} too close to bid {bid} (min {min_dist})"))
    return Ok(None)


def calculate_mt5_lot_size(
    equity: float,
    risk_pct: float,
    entry_price: float,
    sl_price: float,
    profile: MT5SymbolProfile,
    quote_to_account_rate: float = 1.0,
) -> float:
    """Compute exact MT5 lot size rounded to ``volume_step`` and clamped to [min, max]."""
    dist = abs(entry_price - sl_price)
    if equity <= 0 or risk_pct <= 0 or dist <= 0 or profile.contract_size <= 0:
        return 0.0
    risk_money = equity * risk_pct
    loss_per_lot = dist * profile.contract_size * quote_to_account_rate
    raw_lots = risk_money / loss_per_lot
    steps = int(raw_lots / profile.volume_step)
    lots = round(steps * profile.volume_step, 8)
    if lots < profile.volume_min:
        return 0.0
    return min(lots, profile.volume_max)


class MT5BarBuilder:
    """Aggregates live MT5 ticks into timeframe-aligned OHLC Bars."""

    def __init__(self, symbol: str, timeframe_seconds: int = 60, timeframe_label: str = "M1") -> None:
        if timeframe_seconds <= 0:
            raise ValueError("timeframe_seconds must be positive")
        self.symbol = symbol
        self.timeframe_ns = timeframe_seconds * 1_000_000_000
        self.timeframe_label = timeframe_label
        self._bucket_ns: int | None = None
        self._open = 0.0
        self._high = 0.0
        self._low = 0.0
        self._close = 0.0
        self._volume = 0.0

    @property
    def forming_bar(self) -> Bar | None:
        if self._bucket_ns is None:
            return None
        return Bar(
            symbol=self.symbol,
            timestamp_ns=self._bucket_ns,
            open=self._open,
            high=self._high,
            low=self._low,
            close=self._close,
            volume=self._volume,
            timeframe=self.timeframe_label,
        )

    def on_tick(self, tick: Tick) -> Bar | None:
        """Process a live tick. Returns the just-closed Bar when a new bucket starts."""
        price = tick.mid
        bucket = (tick.timestamp_ns // self.timeframe_ns) * self.timeframe_ns
        closed: Bar | None = None

        if self._bucket_ns is None:
            self._bucket_ns = bucket
            self._open = self._high = self._low = self._close = price
            self._volume = tick.volume
            return None

        if bucket > self._bucket_ns:
            closed = self.forming_bar
            self._bucket_ns = bucket
            self._open = self._high = self._low = self._close = price
            self._volume = tick.volume
            return closed

        self._high = max(self._high, price)
        self._low = min(self._low, price)
        self._close = price
        self._volume += tick.volume
        return None
