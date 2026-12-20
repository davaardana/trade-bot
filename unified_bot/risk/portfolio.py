"""Live Transaction Cost Analysis (TCA), Fractional Kelly sizing, and Cross-Pair USD Exposure Guard."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path


@dataclass(frozen=True)
class TCARecord:
    """Single trade execution & outcome telemetry record."""

    timestamp_utc: str
    ticket: str
    symbol: str
    side: str
    lot: float
    signal_price: float
    fill_price: float
    slippage_pips: float
    spread_pips: float
    exit_price: float
    expected_r: float
    realized_r: float
    pnl_usd: float
    regime: str
    psi_max: float
    exit_reason: str


class LiveTCALogger:
    """Appends per-trade execution telemetry to CSV for slippage, spread, and E[R] calibration."""

    COLUMNS = [
        "timestamp_utc",
        "ticket",
        "symbol",
        "side",
        "lot",
        "signal_price",
        "fill_price",
        "slippage_pips",
        "spread_pips",
        "exit_price",
        "expected_r",
        "realized_r",
        "pnl_usd",
        "regime",
        "psi_max",
        "exit_reason",
    ]

    def __init__(self, path: str | Path = "logs/tca_trades.csv") -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            with self.path.open("w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(self.COLUMNS)

    def log_trade(self, rec: TCARecord) -> None:
        with self.path.open("a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(
                [
                    rec.timestamp_utc,
                    rec.ticket,
                    rec.symbol,
                    rec.side,
                    f"{rec.lot:.4f}",
                    f"{rec.signal_price:.6f}",
                    f"{rec.fill_price:.6f}",
                    f"{rec.slippage_pips:.3f}",
                    f"{rec.spread_pips:.3f}",
                    f"{rec.exit_price:.6f}",
                    f"{rec.expected_r:.4f}",
                    f"{rec.realized_r:.4f}",
                    f"{rec.pnl_usd:.4f}",
                    rec.regime,
                    f"{rec.psi_max:.4f}",
                    rec.exit_reason,
                ]
            )

    def summary(self) -> dict[str, float]:
        """Compute aggregate slippage, spread, and E[R] accuracy across logged trades."""
        if not self.path.exists():
            return {"n_trades": 0.0}
        slips, spreads, exps, reals, pnls = [], [], [], [], []
        with self.path.open("r", newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                slips.append(float(row["slippage_pips"]))
                spreads.append(float(row["spread_pips"]))
                exps.append(float(row["expected_r"]))
                reals.append(float(row["realized_r"]))
                pnls.append(float(row["pnl_usd"]))
        n = len(pnls)
        if n == 0:
            return {"n_trades": 0.0}
        return {
            "n_trades": float(n),
            "avg_slippage_pips": sum(slips) / n,
            "avg_spread_pips": sum(spreads) / n,
            "avg_expected_r": sum(exps) / n,
            "avg_realized_r": sum(reals) / n,
            "total_pnl_usd": sum(pnls),
        }


def fractional_kelly_lot(
    equity_usd: float,
    win_prob: float,
    payoff_ratio: float,
    stop_dist_price: float,
    tick_size: float,
    tick_value_per_lot: float,
    *,
    kelly_fraction: float = 0.25,
    max_risk_pct: float = 0.02,
    vol_ratio: float = 1.0,
    min_lot: float = 0.01,
    max_lot: float = 1.0,
    lot_step: float = 0.01,
) -> float:
    """Compute Fractional Kelly + Volatility-Targeted FX lot size."""
    if equity_usd <= 0 or stop_dist_price <= 0 or tick_size <= 0 or tick_value_per_lot <= 0:
        return min_lot

    p = min(max(float(win_prob), 0.01), 0.99)
    b = max(float(payoff_ratio), 0.5)
    raw_kelly = max(0.0, (p * b - (1.0 - p)) / b)
    risk_pct = min(max_risk_pct, raw_kelly * max(0.05, kelly_fraction))

    # Volatility targeting: scale down when current vol > baseline vol
    vol_scale = 1.0 / max(0.5, min(2.5, float(vol_ratio)))
    risk_usd = equity_usd * max(0.0025, risk_pct) * vol_scale

    loss_per_lot = (stop_dist_price / tick_size) * tick_value_per_lot
    if loss_per_lot <= 0:
        return min_lot
    raw_lot = risk_usd / loss_per_lot
    stepped = round(raw_lot / lot_step) * lot_step
    return float(min(max_lot, max(min_lot, round(stepped, 4))))


class CrossPairExposureGuard:
    """Prevents opening correlated same-direction USD exposure across multiple live bots."""

    def __init__(
        self,
        state_path: str | Path = "logs/usd_exposure_state.json",
        max_abs_usd_exposure: float = 1.5,
        ttl_seconds: int = 14400,
    ) -> None:
        self.state_path = Path(state_path)
        self.max_abs_usd_exposure = float(max_abs_usd_exposure)
        self.ttl_seconds = int(ttl_seconds)

    @staticmethod
    def usd_direction(symbol: str, side: str) -> float:
        """Return +1.0 for net Long USD, -1.0 for net Short USD, 0.0 if non-USD pair."""
        sym = symbol.upper()
        sign = 1.0 if side.upper() == "BUY" else -1.0
        if sym.startswith("USD"):
            return sign
        if sym.endswith("USD"):
            return -sign
        return 0.0

    def _load(self) -> dict[str, dict]:
        if not self.state_path.exists():
            return {}
        try:
            data = json.loads(self.state_path.read_text(encoding="utf-8"))
            now = datetime.now(timezone.utc).timestamp()
            return {
                k: v
                for k, v in data.items()
                if isinstance(v, dict) and (now - float(v.get("ts", 0.0))) <= self.ttl_seconds
            }
        except Exception:
            return {}

    def _save(self, data: dict[str, dict]) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        self.state_path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    def can_open(self, symbol: str, side: str, weight: float = 1.0) -> tuple[bool, float]:
        """Check if opening (symbol, side) keeps net USD exposure within max_abs_usd_exposure."""
        delta = self.usd_direction(symbol, side) * float(weight)
        if delta == 0.0:
            return True, 0.0
        active = self._load()
        current_net = sum(float(v.get("usd_dir", 0.0)) for v in active.values())
        projected = current_net + delta
        if abs(projected) > self.max_abs_usd_exposure + 1e-9 and abs(projected) > abs(current_net):
            return False, projected
        return True, projected

    def register_open(self, ticket: str, symbol: str, side: str, weight: float = 1.0) -> None:
        active = self._load()
        active[str(ticket)] = {
            "symbol": symbol.upper(),
            "side": side.upper(),
            "usd_dir": self.usd_direction(symbol, side) * float(weight),
            "ts": datetime.now(timezone.utc).timestamp(),
        }
        self._save(active)

    def register_close(self, ticket: str) -> None:
        active = self._load()
        if str(ticket) in active:
            active.pop(str(ticket), None)
            self._save(active)
