# custom_env.py
import sys
from pathlib import Path

import gymnasium as gym
from gymnasium import spaces
import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[1]))
from game import Game

class MyCustomEnv(gym.Env):
    def __init__(self):
        super().__init__()

        self.game = Game()
        self._step_count = 0

    def reset(self, seed: int = 0) -> tuple[np.ndarray, dict]:

        super().reset(seed=seed)
        self._step_count = 0

        observation = None
        info = {}

        return observation, info

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict]:

        self._step_count += 1

        reward = 0
        terminated = False
        truncated = False

        observation = None
        info = {}

        return observation, reward, terminated, truncated, info

if __name__ == "__main__":

    env = MyCustomEnv()

    obs, info = env.reset(seed=42)

    for _ in range(5):
        action = 0
        obs, reward, terminated, truncated, info = env.step(action)
        print(f"action={action}  reward={reward:.3f}  term={terminated}  trunc={truncated}")
        if terminated or truncated:
            obs, info = env.reset()

    env.close()
