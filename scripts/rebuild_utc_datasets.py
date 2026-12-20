"""Rebuild EURUSD training datasets with ONE consistent clock: true UTC.

Finex/MT5 candles are stamped in broker *server time* (EET/EEST, i.e. UTC+2 / UTC+3), while
Yahoo candles are UTC. Mixing them makes hour-of-day features (HOUR_SIN/COS, session) inconsistent.
This script converts the Finex exports to UTC and merges them with Yahoo history.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data"
SERVER_TZ = "Europe/Athens"  # EET/EEST — matches the +2h offset measured against Yahoo UTC candles


def _read(path: Path, *, aware_utc: bool) -> pd.DataFrame:
    df = pd.read_csv(path)
    idx = pd.to_datetime(df["Datetime"], utc=aware_utc)
    if aware_utc:
        idx = idx.dt.tz_localize(None)
    out = df[["Open", "High", "Low", "Close", "Volume"]].copy()
    out.index = pd.DatetimeIndex(idx, name="Datetime")
    out = out[~out.index.duplicated(keep="last")].sort_index()
    return out.dropna(subset=["Open", "High", "Low", "Close"])


def server_to_utc(df: pd.DataFrame) -> pd.DataFrame:
    loc = df.index.tz_localize(SERVER_TZ, ambiguous="NaT", nonexistent="shift_forward")
    out = df.copy()
    out.index = pd.DatetimeIndex(loc.tz_convert("UTC").tz_localize(None), name="Datetime")
    out = out[out.index.notna()]
    return out[~out.index.duplicated(keep="last")].sort_index()


def main() -> None:
    fx_h1 = server_to_utc(_read(DATA / "FINEX_EURUSD_H1.csv", aware_utc=False))
    yf_h1 = _read(DATA / "EURUSD_YF_H1.csv", aware_utc=True)
    merged_h1 = pd.concat([yf_h1[yf_h1.index < fx_h1.index.min()], fx_h1]).sort_index()
    merged_h1 = merged_h1[~merged_h1.index.duplicated(keep="last")]
    merged_h1.to_csv(DATA / "EURUSD_UTC_H1.csv")
    print(f"H1  UTC: {len(merged_h1)} bars {merged_h1.index[0]} -> {merged_h1.index[-1]}")

    raw_fx_m15 = _read(DATA / "FINEX_EURUSD_M15.csv", aware_utc=False)
    fx_m15 = server_to_utc(raw_fx_m15)
    # The old merged M15 file = Yahoo 15m (already UTC) up to the first Finex bar, then Finex (server time).
    old_m15 = _read(DATA / "EURUSD_FINEX_MERGED_M15.csv", aware_utc=False)
    yf_part = old_m15[old_m15.index < raw_fx_m15.index.min()]
    merged_m15 = pd.concat([yf_part, fx_m15]).sort_index()
    merged_m15 = merged_m15[~merged_m15.index.duplicated(keep="last")]
    merged_m15.to_csv(DATA / "EURUSD_UTC_M15.csv")
    print(f"M15 UTC: {len(merged_m15)} bars {merged_m15.index[0]} -> {merged_m15.index[-1]} (yahoo part {len(yf_part)}, finex part {len(fx_m15)})")


if __name__ == "__main__":
    main()
