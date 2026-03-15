from __future__ import annotations

from dataclasses import dataclass

import gymnasium as gym
import numpy as np
import pandas as pd
from gymnasium import spaces


@dataclass
class TradingConfig:
    initial_cash: float = 10_000.0
    fee_bps: float = 5.0
    max_steps: int | None = None


class TradingEnv(gym.Env):
    """
    Minimal single-asset environment.
    Actions:
      0 = short, 1 = flat, 2 = long
    Reward:
      portfolio return minus transaction costs.
    """

    metadata = {"render_modes": []}

    def __init__(self, df: pd.DataFrame, config: TradingConfig | None = None):
        super().__init__()
        self.df = df.reset_index(drop=True).copy()
        self.config = config or TradingConfig()
        self.features = ["ret_1", "ret_5", "ma_ratio", "vol_10"]
        self.price_col = "close"
        self.max_steps = self.config.max_steps or (len(self.df) - 1)

        self.action_space = spaces.Discrete(3)
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(len(self.features) + 1,),
            dtype=np.float32,
        )

        self._step_idx = 0
        self._position = 0
        self._equity = float(self.config.initial_cash)

    def _obs(self) -> np.ndarray:
        row = self.df.loc[self._step_idx, self.features].to_numpy(dtype=np.float32)
        pos = np.array([self._position], dtype=np.float32)
        return np.concatenate([row, pos]).astype(np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._step_idx = 0
        self._position = 0
        self._equity = float(self.config.initial_cash)
        return self._obs(), {"equity": self._equity}

    def step(self, action: int):
        assert self.action_space.contains(action), "invalid action"
        old_position = self._position
        self._position = int(action) - 1

        p_t = float(self.df.loc[self._step_idx, self.price_col])
        p_t1 = float(self.df.loc[self._step_idx + 1, self.price_col])
        asset_ret = (p_t1 / p_t) - 1.0

        turnover = abs(self._position - old_position)
        fee = turnover * (self.config.fee_bps / 10_000.0)

        reward = (self._position * asset_ret) - fee
        self._equity *= 1.0 + reward
        self._step_idx += 1

        terminated = self._step_idx >= self.max_steps
        truncated = False
        info = {"equity": self._equity, "position": self._position}
        return self._obs(), float(reward), terminated, truncated, info
