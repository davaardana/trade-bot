"""Multi-source data connectors (MT5, CSV, optional yfinance/ccxt) & Economic Calendar Blackout Filter."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

import pandas as pd


def fetch_csv_data(path: str | Path) -> pd.DataFrame:
    """Load MT5 or standard OHLCV CSV/TSV."""
    from unified_bot.adapters.mt5_data import load_mt5_csv

    return load_mt5_csv(path)


def fetch_mt5_data(
    symbol: str,
    timeframe: str = "H1",
    count: int = 500,
    host: str = "127.0.0.1",
    port: int = 18812,
    auth_token: str = "",
) -> pd.DataFrame:
    """Fetch live historical OHLCV bars directly from MetaTrader 5 via OpenMT5Gateway."""
    from open_mt5_gateway import GatewayConfig
    from unified_bot.adapters.mt5 import MT5GatewayAdapter

    gw = MT5GatewayAdapter(GatewayConfig(host=host, port=port, auth_token=auth_token))
    res = gw.connect()
    if res.is_err():
        raise ConnectionError(res.error.message)
    try:
        rates = gw.client.get_rates(symbol, timeframe=timeframe, count=count)
    finally:
        gw.disconnect()

    df = pd.DataFrame(rates)
    df["Datetime"] = pd.to_datetime(df["time"], unit="s", utc=True).dt.tz_localize(None)
    df = df.rename(columns={"open": "Open", "high": "High", "low": "Low", "close": "Close", "volume": "Volume"})
    return df.set_index("Datetime")[["Open", "High", "Low", "Close", "Volume"]].sort_index()


def fetch_yfinance_data(ticker: str, period: str = "6mo", interval: str = "1h") -> pd.DataFrame:
    """Optional Yahoo Finance connector (requires ``yfinance``)."""
    import yfinance as yf  # type: ignore[import-not-found]

    df = yf.download(ticker, period=period, interval=interval, progress=False, auto_adjust=True)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df[["Open", "High", "Low", "Close", "Volume"]].dropna().sort_index()


def fetch_ccxt_data(exchange_id: str, symbol: str, timeframe: str = "1h", limit: int = 500) -> pd.DataFrame:
    """Optional CCXT crypto exchange connector (requires ``ccxt``)."""
    import ccxt  # type: ignore[import-not-found]

    ex = getattr(ccxt, exchange_id)()
    rows = ex.fetch_ohlcv(symbol, timeframe=timeframe, limit=limit)
    df = pd.DataFrame(rows, columns=["Datetime", "Open", "High", "Low", "Close", "Volume"])
    df["Datetime"] = pd.to_datetime(df["Datetime"], unit="ms", utc=True).dt.tz_localize(None)
    return df.set_index("Datetime").sort_index()


@dataclass
class EconomicCalendarFilter:
    """Blocks new entries around high-impact news events (NFP, CPI, FOMC) to avoid extreme slippage."""

    blackout_events_utc: list[datetime] = field(default_factory=list)
    before_minutes: int = 15
    after_minutes: int = 15

    def add_events_iso(self, timestamps: Sequence[str]) -> None:
        for ts in timestamps:
            dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            self.blackout_events_utc.append(dt)

    def add_recurring_nfp_blackouts(self, year: int, month: int) -> None:
        """Add the First-Friday-of-Month US NFP release window (13:30 UTC)."""
        from datetime import timedelta

        d = datetime(year, month, 1, 13, 30, tzinfo=timezone.utc)
        while d.weekday() != 4:  # 4 = Friday
            d += timedelta(days=1)
        self.blackout_events_utc.append(d)

    def add_major_macro_blackouts(self, year: int, month: int) -> None:
        """Add recurring high-impact USD/EUR/GBP macro windows (NFP, CPI, FOMC, ECB, BoE)."""
        from datetime import timedelta

        self.add_recurring_nfp_blackouts(year, month)
        # US CPI typically falls on the 2nd Tuesday/Wednesday (10th-15th) at 13:30 UTC
        for day in (11, 12, 13, 14):
            dt = datetime(year, month, day, 13, 30, tzinfo=timezone.utc)
            if dt.weekday() in (1, 2):  # Tue/Wed
                self.blackout_events_utc.append(dt)
                break
        # Known 2026-2027 FOMC decision dates (19:00 UTC)
        fomc_dates = {
            (2026, 1, 28), (2026, 3, 18), (2026, 4, 29), (2026, 6, 17),
            (2026, 7, 29), (2026, 9, 16), (2026, 10, 28), (2026, 12, 9),
            (2027, 1, 27), (2027, 3, 17), (2027, 4, 28), (2027, 6, 16),
        }
        for fy, fm, fd in fomc_dates:
            if fy == year and fm == month:
                self.blackout_events_utc.append(datetime(fy, fm, fd, 19, 0, tzinfo=timezone.utc))
        # ECB & BoE typical mid-month Thursday rate decision windows (12:00 BoE, 13:15 ECB UTC)
        first_thu = datetime(year, month, 1, 12, 0, tzinfo=timezone.utc)
        while first_thu.weekday() != 3:
            first_thu += timedelta(days=1)
        second_thu = first_thu + timedelta(days=7)
        self.blackout_events_utc.append(second_thu.replace(hour=12, minute=0))
        self.blackout_events_utc.append(second_thu.replace(hour=13, minute=15))

    def load_csv(self, path: str | Path, column: str = "timestamp_utc") -> int:
        """Load high-impact event timestamps from a CSV file. Returns count added."""
        p = Path(path)
        if not p.exists():
            return 0
        df = pd.read_csv(p)
        col = column if column in df.columns else df.columns[0]
        vals = [str(v) for v in df[col].dropna().tolist()]
        self.add_events_iso(vals)
        return len(vals)

    def is_blackout(self, ts_ns: int) -> tuple[bool, str | None]:
        if not self.blackout_events_utc:
            return False, None
        now = datetime.fromtimestamp(ts_ns / 1_000_000_000, tz=timezone.utc)
        for ev in self.blackout_events_utc:
            diff_min = (now - ev).total_seconds() / 60.0
            if -self.before_minutes <= diff_min <= self.after_minutes:
                return True, f"News blackout window around {ev.isoformat()}"
        return False, None
