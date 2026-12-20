"""Fast NumPy-backed RL TradingEnv (FinRL) with shorting, differential Sharpe,
formal Gymnasium spaces, and Strategy bridge.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from unified_bot.engine.strategy import Strategy

try:
    from gymnasium import spaces as _gym_spaces  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover
    _gym_spaces = None


@dataclass(frozen=True, slots=True)
class BoxSpec:
    low: float
    high: float
    shape: tuple[int, ...]
    dtype: Any = np.float32


class TradingEnv:
    """Vectorized NumPy Gymnasium-compatible multi-asset trading environment.

    Features:
    - Pre-allocated NumPy arrays (``price_array``, ``tech_array``, ``turbulence_array``)
    - Long & optional short selling with sell-before-buy sorting
    - Transaction cost aware sizing
    - Turbulence threshold circuit breaker for automatic risk-off liquidation
    - Selectable ``reward_mode``: ``"pnl"`` or ``"differential_sharpe"``
    """

    def __init__(
        self,
        price_array: np.ndarray,
        tech_array: np.ndarray,
        turbulence_array: np.ndarray | None = None,
        *,
        initial_cash: float = 100_000.0,
        max_stock: float = 100.0,
        buy_cost_pct: float = 0.001,
        sell_cost_pct: float = 0.001,
        turbulence_threshold: float | None = None,
        reward_scaling: float = 1e-4,
        allow_short: bool = True,
        reward_mode: str = "pnl",
        sharpe_eta: float = 0.05,
    ) -> None:
        self.price_array = np.asarray(price_array, dtype=np.float64)
        self.tech_array = np.asarray(tech_array, dtype=np.float64)
        if self.price_array.ndim == 1:
            self.price_array = self.price_array[:, None]
        if self.tech_array.ndim == 1:
            self.tech_array = self.tech_array[:, None]

        self.n_steps, self.n_assets = self.price_array.shape
        self.turbulence_array = (
            np.asarray(turbulence_array, dtype=np.float64)
            if turbulence_array is not None
            else np.zeros(self.n_steps, dtype=np.float64)
        )
        self.initial_cash = float(initial_cash)
        self.max_stock = float(max_stock)
        self.buy_cost_pct = float(buy_cost_pct)
        self.sell_cost_pct = float(sell_cost_pct)
        self.turbulence_threshold = turbulence_threshold
        self.reward_scaling = float(reward_scaling)
        self.allow_short = allow_short
        self.reward_mode = reward_mode
        self.sharpe_eta = sharpe_eta

        obs_dim = 1 + 2 * self.n_assets + self.tech_array.shape[1]
        if _gym_spaces is not None:
            self.observation_space = _gym_spaces.Box(low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32)
            self.action_space = _gym_spaces.Box(low=-1.0, high=1.0, shape=(self.n_assets,), dtype=np.float32)
        else:
            self.observation_space = BoxSpec(-np.inf, np.inf, (obs_dim,))
            self.action_space = BoxSpec(-1.0, 1.0, (self.n_assets,))

        self.day = 0
        self.cash = self.initial_cash
        self.stocks = np.zeros(self.n_assets, dtype=np.float64)
        self.total_asset = self.initial_cash
        self.asset_memory: list[float] = []
        self._dsr_a = 0.0
        self._dsr_b = 0.0

    def _get_state(self) -> np.ndarray:
        prices = self.price_array[self.day]
        tech = self.tech_array[self.day]
        return np.concatenate(
            [
                np.array([self.cash * 2**-12], dtype=np.float32),
                (prices * 2**-6).astype(np.float32),
                (self.stocks * 2**-6).astype(np.float32),
                (tech * 2**-7).astype(np.float32),
            ]
        )

    def reset(self) -> tuple[np.ndarray, dict[str, Any]]:
        self.day = 0
        self.cash = self.initial_cash
        self.stocks = np.zeros(self.n_assets, dtype=np.float64)
        self.total_asset = self.initial_cash
        self.asset_memory = [self.initial_cash]
        self._dsr_a = 0.0
        self._dsr_b = 0.0
        return self._get_state(), {}

    def _liquidate_all(self, prices: np.ndarray) -> None:
        for idx in range(self.n_assets):
            qty = self.stocks[idx]
            if qty > 0:
                self.cash += qty * prices[idx] * (1.0 - self.sell_cost_pct)
                self.stocks[idx] = 0.0
            elif qty < 0:
                cover = -qty
                self.cash -= cover * prices[idx] * (1.0 + self.buy_cost_pct)
                self.stocks[idx] = 0.0

    def _compute_reward(self, begin_asset: float, end_asset: float) -> float:
        if self.reward_mode == "differential_sharpe" and begin_asset > 0:
            r_t = (end_asset - begin_asset) / begin_asset
            delta_a = r_t - self._dsr_a
            delta_b = (r_t * r_t) - self._dsr_b
            denom = max(self._dsr_b - self._dsr_a * self._dsr_a, 1e-8) ** 1.5
            dsr = (self._dsr_b * delta_a - 0.5 * self._dsr_a * delta_b) / denom
            self._dsr_a += self.sharpe_eta * delta_a
            self._dsr_b += self.sharpe_eta * delta_b
            return float(dsr)
        return float((end_asset - begin_asset) * self.reward_scaling)

    def step(self, actions: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        act = np.clip(np.asarray(actions, dtype=np.float64), -1.0, 1.0) * self.max_stock
        prices = self.price_array[self.day]
        begin_asset = self.cash + float(np.sum(self.stocks * prices))

        turb = float(self.turbulence_array[self.day])
        if self.turbulence_threshold is not None and turb >= self.turbulence_threshold:
            self._liquidate_all(prices)
        else:
            for idx in np.argsort(act):
                delta = act[idx]
                p = prices[idx]
                if p <= 0:
                    continue
                if delta < 0:
                    if self.stocks[idx] > 0:
                        sell_num = min(-delta, self.stocks[idx])
                        self.cash += sell_num * p * (1.0 - self.sell_cost_pct)
                        self.stocks[idx] -= sell_num
                        delta += sell_num
                    if self.allow_short and delta < 0 and self.cash > 0:
                        short_num = min(-delta, self.cash / (p * (1.0 + self.sell_cost_pct)))
                        if short_num > 0:
                            self.cash += short_num * p * (1.0 - self.sell_cost_pct)
                            self.stocks[idx] -= short_num
                elif delta > 0:
                    if self.stocks[idx] < 0:
                        cover_num = min(delta, -self.stocks[idx])
                        self.cash -= cover_num * p * (1.0 + self.buy_cost_pct)
                        self.stocks[idx] += cover_num
                        delta -= cover_num
                    if delta > 0 and self.cash > 0:
                        max_affordable = self.cash / (p * (1.0 + self.buy_cost_pct))
                        buy_num = min(delta, max_affordable)
                        if buy_num > 0:
                            self.cash -= buy_num * p * (1.0 + self.buy_cost_pct)
                            self.stocks[idx] += buy_num

        self.day += 1
        terminated = self.day >= self.n_steps - 1
        next_prices = self.price_array[self.day]
        end_asset = self.cash + float(np.sum(self.stocks * next_prices))
        self.total_asset = end_asset
        self.asset_memory.append(end_asset)
        reward = self._compute_reward(begin_asset, end_asset)
        return self._get_state(), reward, terminated, False, {"total_asset": end_asset}


class RLPolicyStrategy(Strategy):
    """Runs any trained RL policy callable ``policy(obs) -> action`` inside BacktestEngine."""

    def __init__(
        self,
        policy: Callable[[np.ndarray], float | np.ndarray],
        feature_matrix: np.ndarray,
        max_position: float = 10.0,
    ) -> None:
        super().__init__()
        self._policy = policy
        self._features = np.asarray(feature_matrix, dtype=np.float64)
        self._max_position = max_position

    def init(self) -> None:
        pass

    def next(self) -> None:
        idx = len(self.data) - 1
        price = float(self.data.Close[-1])
        obs = np.concatenate(
            [
                np.array([self.equity * 2**-12, price * 2**-6, self.position.size * 2**-6], dtype=np.float32),
                (self._features[idx] * 2**-7).astype(np.float32),
            ]
        )
        raw_action = self._policy(obs)
        act = float(np.asarray(raw_action).reshape(-1)[0])
        act = max(-1.0, min(1.0, act))
        target_qty = act * self._max_position
        delta = target_qty - self.position.size
        if delta > 1e-4:
            self.buy(delta, tag="rl_buy")
        elif delta < -1e-4:
            self.sell(-delta, tag="rl_sell")
