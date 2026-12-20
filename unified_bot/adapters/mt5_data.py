"""MT5 CSV historical data loader supporting MT5 History Center & standard OHLCV exports."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def load_mt5_csv(path: str | Path) -> pd.DataFrame:
    """Load an MT5 exported CSV/TSV file into standardized OHLCV DataFrame.

    Supports both standard headers (``Datetime,Open,High,Low,Close,Volume``) and
    MT5 History Center tab-separated exports (``<DATE>,<TIME>,<OPEN>,<HIGH>,<LOW>,<CLOSE>,<TICKVOL>``).
    """
    p = Path(path)
    first_line = p.read_text(encoding="utf-8", errors="replace").splitlines()[0]
    if "\t" in first_line:
        sep: str | None = "\t"
    elif "," in first_line:
        sep = ","
    elif ";" in first_line:
        sep = ";"
    else:
        sep = None
    df = pd.read_csv(p, sep=sep, engine="python" if sep is None else "c")
    df.columns = [str(c).strip().strip("<>").lower() for c in df.columns]

    if "date" in df.columns and "time" in df.columns:
        dt = pd.to_datetime(df["date"].astype(str) + " " + df["time"].astype(str), utc=True).dt.tz_localize(None)
    elif "datetime" in df.columns:
        dt = pd.to_datetime(df["datetime"], utc=True).dt.tz_localize(None)
    elif "time" in df.columns:
        dt = pd.to_datetime(df["time"], utc=True).dt.tz_localize(None)
    elif "date" in df.columns:
        dt = pd.to_datetime(df["date"], utc=True).dt.tz_localize(None)
    else:
        raise ValueError(f"Could not find date/time column in {p}: {list(df.columns)}")

    vol_col = "tickvol" if "tickvol" in df.columns else ("vol" if "vol" in df.columns else ("volume" if "volume" in df.columns else None))
    out = pd.DataFrame(
        {
            "Open": pd.to_numeric(df["open"], errors="coerce").to_numpy(),
            "High": pd.to_numeric(df["high"], errors="coerce").to_numpy(),
            "Low": pd.to_numeric(df["low"], errors="coerce").to_numpy(),
            "Close": pd.to_numeric(df["close"], errors="coerce").to_numpy(),
            "Volume": pd.to_numeric(df[vol_col], errors="coerce").to_numpy() if vol_col else 0.0,
        },
        index=pd.DatetimeIndex(dt, name="Datetime"),
    )
    return out.dropna(subset=["Open", "High", "Low", "Close"]).sort_index()
