"""Standardized performance & trade analytics (from Backtesting.py _stats + VectorBT)."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd

from unified_bot.core.events import Trade


def _drawdown_stats(equity: np.ndarray) -> tuple[float, float, int]:
    """Return (max_drawdown_pct, avg_drawdown_pct, max_dd_duration_bars)."""
    if len(equity) == 0:
        return 0.0, 0.0, 0
    peaks = np.maximum.accumulate(equity)
    with np.errstate(divide="ignore", invalid="ignore"):
        dd = np.where(peaks > 0, (peaks - equity) / peaks, 0.0)
    max_dd = float(np.max(dd)) * 100.0
    nonzero = dd[dd > 0]
    avg_dd = float(np.mean(nonzero)) * 100.0 if len(nonzero) > 0 else 0.0

    max_dur = 0
    cur_dur = 0
    for val in dd:
        if val > 0:
            cur_dur += 1
            if cur_dur > max_dur:
                max_dur = cur_dur
        else:
            cur_dur = 0
    return max_dd, avg_dd, max_dur


def compute_metrics(
    equity_curve: pd.Series | np.ndarray,
    trades: Sequence[Trade] | pd.DataFrame | None = None,
    *,
    close: pd.Series | np.ndarray | None = None,
    periods_per_year: float = 252.0,
    risk_free_rate: float = 0.0,
) -> pd.Series:
    """Compute ~20 standardized portfolio and trade metrics."""
    eq = np.asarray(equity_curve, dtype=np.float64)
    n = len(eq)
    if n == 0:
        return pd.Series(dtype=float)

    eq_start = float(eq[0])
    eq_final = float(eq[-1])
    eq_peak = float(np.max(eq))
    total_return_pct = ((eq_final / eq_start) - 1.0) * 100.0 if eq_start > 0 else 0.0

    bh_return_pct = np.nan
    if close is not None:
        c = np.asarray(close, dtype=np.float64)
        if len(c) > 0 and c[0] > 0:
            bh_return_pct = ((float(c[-1]) / float(c[0])) - 1.0) * 100.0

    rets = np.diff(eq) / np.where(eq[:-1] > 0, eq[:-1], np.nan)
    rets = rets[np.isfinite(rets)]

    ann_return_pct = 0.0
    ann_vol_pct = 0.0
    sharpe = 0.0
    sortino = 0.0
    if len(rets) > 1 and eq_start > 0 and eq_final > 0:
        years = max(len(rets) / periods_per_year, 1e-9)
        ann_return_pct = ((eq_final / eq_start) ** (1.0 / years) - 1.0) * 100.0
        std = float(np.std(rets, ddof=1))
        ann_vol_pct = std * np.sqrt(periods_per_year) * 100.0
        rf_per_bar = risk_free_rate / periods_per_year
        excess = rets - rf_per_bar
        if std > 0:
            sharpe = float(np.mean(excess) / std * np.sqrt(periods_per_year))
        downside = excess[excess < 0]
        if len(downside) > 0:
            down_std = float(np.sqrt(np.mean(downside**2)))
            if down_std > 0:
                sortino = float(np.mean(excess) / down_std * np.sqrt(periods_per_year))

    max_dd_pct, avg_dd_pct, max_dd_bars = _drawdown_stats(eq)
    calmar = (ann_return_pct / max_dd_pct) if max_dd_pct > 0 else np.nan

    # Trade metrics
    n_trades = 0
    win_rate_pct = np.nan
    profit_factor = np.nan
    expectancy_pct = np.nan
    sqn = np.nan
    kelly_pct = np.nan
    best_trade_pct = np.nan
    worst_trade_pct = np.nan

    if trades is not None:
        if isinstance(trades, pd.DataFrame):
            if len(trades) > 0:
                pnls = trades["pnl"].to_numpy(dtype=np.float64)
                ret_pcts = trades["return_pct"].to_numpy(dtype=np.float64) * 100.0
                n_trades = len(pnls)
            else:
                pnls = np.array([], dtype=np.float64)
                ret_pcts = np.array([], dtype=np.float64)
        else:
            closed = [t for t in trades if not t.is_open]
            n_trades = len(closed)
            pnls = np.array([t.pnl for t in closed], dtype=np.float64)
            ret_pcts = np.array([t.return_pct * 100.0 for t in closed], dtype=np.float64)

        if n_trades > 0:
            wins = pnls[pnls > 0]
            losses = pnls[pnls < 0]
            win_rate = len(wins) / n_trades
            win_rate_pct = win_rate * 100.0
            gross_profit = float(np.sum(wins)) if len(wins) > 0 else 0.0
            gross_loss = float(np.abs(np.sum(losses))) if len(losses) > 0 else 0.0
            profit_factor = (gross_profit / gross_loss) if gross_loss > 0 else np.inf
            expectancy_pct = float(np.mean(ret_pcts))
            best_trade_pct = float(np.max(ret_pcts))
            worst_trade_pct = float(np.min(ret_pcts))
            pnl_std = float(np.std(pnls, ddof=1)) if n_trades > 1 else 0.0
            if pnl_std > 0:
                sqn = float(np.sqrt(n_trades) * np.mean(pnls) / pnl_std)
            if len(wins) > 0 and len(losses) > 0:
                avg_win = float(np.mean(wins))
                avg_loss = float(np.abs(np.mean(losses)))
                if avg_loss > 0:
                    payoff = avg_win / avg_loss
                    kelly_pct = (win_rate - (1.0 - win_rate) / payoff) * 100.0

    return pd.Series(
        {
            "Equity Start [$]": eq_start,
            "Equity Final [$]": eq_final,
            "Equity Peak [$]": eq_peak,
            "Return [%]": total_return_pct,
            "Buy & Hold Return [%]": bh_return_pct,
            "Return (Ann.) [%]": ann_return_pct,
            "Volatility (Ann.) [%]": ann_vol_pct,
            "Sharpe Ratio": sharpe,
            "Sortino Ratio": sortino,
            "Calmar Ratio": calmar,
            "Max. Drawdown [%]": -max_dd_pct,
            "Avg. Drawdown [%]": -avg_dd_pct,
            "Max. Drawdown Duration [bars]": max_dd_bars,
            "# Trades": n_trades,
            "Win Rate [%]": win_rate_pct,
            "Best Trade [%]": best_trade_pct,
            "Worst Trade [%]": worst_trade_pct,
            "Profit Factor": profit_factor,
            "Expectancy [%]": expectancy_pct,
            "SQN": sqn,
            "Kelly Criterion [%]": kelly_pct,
        }
    )


def deflated_sharpe_ratio(returns: Sequence[float] | np.ndarray, n_trials: int = 10) -> float:
    """Bailey & López de Prado (2014) Deflated Sharpe Ratio probability [0, 1].

    Penalizes observed Sharpe ratio for non-normality (skew/kurtosis), sample length,
    and multiple-testing bias (``n_trials``). Values >= 0.95 indicate statistically
    robust edge after selection bias adjustment.
    """
    from math import erf, log, sqrt

    r = np.asarray(returns, dtype=np.float64)
    r = r[np.isfinite(r)]
    n = len(r)
    if n < 5:
        return 0.0
    sd = float(np.std(r, ddof=1))
    if sd <= 1e-12:
        return 0.0
    sr = float(np.mean(r)) / sd
    z = (r - np.mean(r)) / sd
    skew = float(np.mean(z**3))
    kurt = float(np.mean(z**4))

    def _norm_cdf(x: float) -> float:
        return 0.5 * (1.0 + erf(x / sqrt(2.0)))

    def _norm_ppf(p: float) -> float:
        # Beasley-Springer-Moro approximation (sufficient for E[max SR] threshold)
        from statistics import NormalDist

        return NormalDist().inv_cdf(min(max(p, 1e-6), 1.0 - 1e-6))

    nt = max(1, int(n_trials))
    if nt == 1:
        sr0 = 0.0
    else:
        euler_gamma = 0.5772156649
        z1 = _norm_ppf(1.0 - 1.0 / nt)
        z2 = _norm_ppf(1.0 - 1.0 / (nt * np.e))
        sr0 = sqrt(1.0 / max(1, n - 1)) * ((1.0 - euler_gamma) * z1 + euler_gamma * z2)

    denom_sq = max(1e-6, 1.0 - skew * sr + ((kurt - 1.0) / 4.0) * (sr**2))
    stat = (sr - sr0) * sqrt(n - 1) / sqrt(denom_sq)
    return float(_norm_cdf(stat))
