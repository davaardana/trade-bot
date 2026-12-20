"""Vectorized multi-column signal backtester with intrabar OHLC SL/TP support (from VectorBT)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from unified_bot.research.metrics import compute_metrics


@dataclass
class VectorizedResult:
    """Container for vectorized multi-column simulation outputs."""

    equity: pd.DataFrame
    returns: pd.DataFrame
    trades: pd.DataFrame
    close: pd.DataFrame

    def stats(self, column: Any | None = None, periods_per_year: float = 252.0) -> pd.Series | pd.DataFrame:
        if column is not None:
            tr = self.trades[self.trades["column"] == column] if len(self.trades) > 0 else self.trades
            return compute_metrics(
                self.equity[column],
                tr,
                close=self.close[column],
                periods_per_year=periods_per_year,
            )
        rows = {}
        for col in self.equity.columns:
            tr = self.trades[self.trades["column"] == col] if len(self.trades) > 0 else self.trades
            rows[col] = compute_metrics(
                self.equity[col],
                tr,
                close=self.close[col],
                periods_per_year=periods_per_year,
            )
        return pd.DataFrame(rows)

    def side_summary(self) -> pd.DataFrame:
        """Return profit breakdown grouped by BUY vs SELL across all trades."""
        if self.trades.empty:
            return pd.DataFrame(columns=["trades", "win_rate_pct", "total_pnl", "avg_pnl"])
        return (
            self.trades.groupby("side")
            .agg(
                trades=("pnl", "count"),
                win_rate_pct=("pnl", lambda s: float((s > 0).mean() * 100.0)),
                total_pnl=("pnl", "sum"),
                avg_pnl=("pnl", "mean"),
            )
            .round(4)
        )


def _align_price_matrix(
    price_input: pd.Series | pd.DataFrame | None,
    columns: pd.Index,
    fallback: np.ndarray,
) -> np.ndarray:
    if price_input is None:
        return fallback
    if isinstance(price_input, pd.Series):
        arr = price_input.to_numpy(dtype=np.float64)
        return np.column_stack([arr for _ in range(len(columns))])
    if set(columns).issubset(price_input.columns):
        return price_input.reindex(columns=columns).to_numpy(dtype=np.float64)
    return price_input.to_numpy(dtype=np.float64)


class VectorizedBacktester:
    """Fast vectorized simulator sweeping parameter columns with intrabar OHLC SL/TP/trailing stops."""

    @classmethod
    def from_signals(
        cls,
        close: pd.Series | pd.DataFrame,
        entries: pd.Series | pd.DataFrame,
        exits: pd.Series | pd.DataFrame,
        *,
        open: pd.Series | pd.DataFrame | None = None,
        high: pd.Series | pd.DataFrame | None = None,
        low: pd.Series | pd.DataFrame | None = None,
        short_entries: pd.Series | pd.DataFrame | None = None,
        short_exits: pd.Series | pd.DataFrame | None = None,
        init_cash: float = 10_000.0,
        fees: float = 0.001,
        slippage: float = 0.0,
        sl_stop: float | None = None,
        tp_stop: float | None = None,
        sl_trail: bool = False,
    ) -> VectorizedResult:
        entries_df = entries.to_frame("value") if isinstance(entries, pd.Series) else entries.copy()
        exits_df = exits.to_frame("value") if isinstance(exits, pd.Series) else exits.copy()
        if isinstance(close, pd.Series):
            close_df = pd.DataFrame(
                {col: close.to_numpy(dtype=np.float64) for col in entries_df.columns},
                index=entries_df.index,
            )
        else:
            close_df = close.reindex(columns=entries_df.columns) if set(entries_df.columns).issubset(close.columns) else close

        se_df = (
            (short_entries.to_frame("value") if isinstance(short_entries, pd.Series) else short_entries)
            if short_entries is not None
            else None
        )
        sx_df = (
            (short_exits.to_frame("value") if isinstance(short_exits, pd.Series) else short_exits)
            if short_exits is not None
            else None
        )

        n_bars, n_cols = entries_df.shape
        eq_mat = np.empty((n_bars, n_cols), dtype=np.float64)
        trade_rows: list[dict[str, Any]] = []

        c_mat = close_df.to_numpy(dtype=np.float64)
        o_mat = _align_price_matrix(open, entries_df.columns, c_mat)
        h_mat = _align_price_matrix(high, entries_df.columns, c_mat)
        l_mat = _align_price_matrix(low, entries_df.columns, c_mat)

        en_mat = entries_df.to_numpy(dtype=bool)
        ex_mat = exits_df.to_numpy(dtype=bool)
        se_mat = se_df.to_numpy(dtype=bool) if se_df is not None else np.zeros_like(en_mat)
        sx_mat = sx_df.to_numpy(dtype=bool) if sx_df is not None else np.zeros_like(ex_mat)

        for col_idx, col_name in enumerate(entries_df.columns):
            cash = float(init_cash)
            pos = 0.0  # signed shares
            entry_price = 0.0
            entry_bar = 0
            entry_comm = 0.0
            peak_price = 0.0

            for i in range(n_bars):
                bar_o = o_mat[i, col_idx]
                bar_h = h_mat[i, col_idx]
                bar_l = l_mat[i, col_idx]
                price = c_mat[i, col_idx]

                if pos > 0:
                    ref = peak_price if sl_trail else entry_price
                    sl_level = ref * (1.0 - sl_stop) if sl_stop is not None else None
                    tp_level = entry_price * (1.0 + tp_stop) if tp_stop is not None else None
                    hit_sl = sl_level is not None and bar_l <= sl_level
                    hit_tp = tp_level is not None and bar_h >= tp_level
                    peak_price = max(peak_price, bar_h)

                    if hit_sl or hit_tp or ex_mat[i, col_idx] or se_mat[i, col_idx]:
                        # Pessimistic ordering: SL takes priority if both SL and TP hit in same bar
                        if hit_sl and sl_level is not None:
                            raw_exit = min(bar_o, sl_level)
                        elif hit_tp and tp_level is not None:
                            raw_exit = max(bar_o, tp_level)
                        else:
                            raw_exit = price
                        exec_p = raw_exit * (1.0 - slippage)
                        proceeds = pos * exec_p
                        comm = proceeds * fees
                        cash += proceeds - comm
                        pnl = (exec_p - entry_price) * pos - (entry_comm + comm)
                        ret_pct = (exec_p - entry_price) / entry_price if entry_price > 0 else 0.0
                        trade_rows.append(
                            {
                                "column": col_name,
                                "side": "BUY",
                                "entry_bar": entry_bar,
                                "exit_bar": i,
                                "entry_price": entry_price,
                                "exit_price": exec_p,
                                "size": pos,
                                "pnl": pnl,
                                "return_pct": ret_pct,
                            }
                        )
                        pos = 0.0
                elif pos < 0:
                    ref = peak_price if sl_trail else entry_price
                    sl_level = ref * (1.0 + sl_stop) if sl_stop is not None else None
                    tp_level = entry_price * (1.0 - tp_stop) if tp_stop is not None else None
                    hit_sl = sl_level is not None and bar_h >= sl_level
                    hit_tp = tp_level is not None and bar_l <= tp_level
                    peak_price = min(peak_price, bar_l)

                    if hit_sl or hit_tp or sx_mat[i, col_idx] or en_mat[i, col_idx]:
                        if hit_sl and sl_level is not None:
                            raw_exit = max(bar_o, sl_level)
                        elif hit_tp and tp_level is not None:
                            raw_exit = min(bar_o, tp_level)
                        else:
                            raw_exit = price
                        exec_p = raw_exit * (1.0 + slippage)
                        shares = -pos
                        cost = shares * exec_p
                        comm = cost * fees
                        pnl = (entry_price - exec_p) * shares - (entry_comm + comm)
                        cash += (entry_price * shares) + (entry_price - exec_p) * shares - comm
                        ret_pct = (entry_price - exec_p) / entry_price if entry_price > 0 else 0.0
                        trade_rows.append(
                            {
                                "column": col_name,
                                "side": "SELL",
                                "entry_bar": entry_bar,
                                "exit_bar": i,
                                "entry_price": entry_price,
                                "exit_price": exec_p,
                                "size": shares,
                                "pnl": pnl,
                                "return_pct": ret_pct,
                            }
                        )
                        pos = 0.0

                if pos == 0.0:
                    if en_mat[i, col_idx] and cash > 0:
                        exec_p = price * (1.0 + slippage)
                        shares = cash / (exec_p * (1.0 + fees))
                        comm = shares * exec_p * fees
                        cash -= shares * exec_p + comm
                        pos = shares
                        entry_price = exec_p
                        entry_bar = i
                        entry_comm = comm
                        peak_price = exec_p
                    elif se_mat[i, col_idx] and cash > 0:
                        exec_p = price * (1.0 - slippage)
                        shares = cash / (exec_p * (1.0 + fees))
                        comm = shares * exec_p * fees
                        cash -= shares * exec_p + comm
                        pos = -shares
                        entry_price = exec_p
                        entry_bar = i
                        entry_comm = comm
                        peak_price = exec_p

                if pos > 0:
                    eq_mat[i, col_idx] = cash + pos * price
                elif pos < 0:
                    shares = -pos
                    eq_mat[i, col_idx] = cash + shares * entry_price + shares * (entry_price - price)
                else:
                    eq_mat[i, col_idx] = cash

        equity_df = pd.DataFrame(eq_mat, index=entries_df.index, columns=entries_df.columns)
        returns_df = equity_df.pct_change().fillna(0.0)
        trades_df = pd.DataFrame(trade_rows)
        return VectorizedResult(equity=equity_df, returns=returns_df, trades=trades_df, close=close_df)
