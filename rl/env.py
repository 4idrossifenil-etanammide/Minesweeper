import argparse
import os
import sys
from pathlib import Path

import gymnasium as gym
from gymnasium import spaces
import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[1]))
from game import Game
from renderer import Renderer

class MyCustomEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 3}

    def __init__(self, render_mode=None, render_size=(800, 1000), max_steps=None):
        super().__init__()

        self.render_mode = render_mode
        self.render_size = render_size
        self.max_steps = max_steps
        self.game = Game()
        self.renderer = Renderer(self.game)
        self.action_space = spaces.MultiDiscrete([self.game.size, self.game.size])
        self.observation_space = spaces.Box(
            low=-1,
            high=8,
            shape=(self.game.size, self.game.size),
            dtype=np.int32,
        )
        self.surface = None
        self._step_count = 0

    def _make_state(self):
        numbers = np.array(self.game.numbers.tolist(), dtype=np.int32)
        covered = np.array(self.game.covered_cells.tolist(), dtype=bool)

        state = numbers.copy()
        state[covered] = -1
        return state

    def _compute_reward(self, action):
        reward = 0.0
        x, y = action
        x = int(x)
        y = int(y)
        if not self.game.cells[y][x] and self.game.covered_cells[y][x]:
            reward += 1.0
        elif self.game.cells[y][x]:
            reward -= 10.0
        return reward
    
    def reset(self, seed=None):

        super().reset(seed=seed)

        self.game = Game()
        self.renderer.game = self.game
        self._step_count = 0
        observation = self._make_state()
        info = {"action_mask":np.array(self.game.covered_cells.tolist(), dtype=bool).reshape(-1)}

        return observation, info

    def step(self, action):

        x, y = action
        x = int(x)
        y = int(y)

        self.game.uncover_cell(x,y)
        self.game.check_game_over()
        self._step_count += 1

        terminated = self.game.game_over

        reward = self._compute_reward(action)
        truncated = self.max_steps is not None and self._step_count >= self.max_steps

        observation = self._make_state()
        info = {"action_mask":np.array(self.game.covered_cells.tolist(), dtype=bool).reshape(-1)}

        return observation, reward, terminated, truncated, info

    def render(self):
        if self.render_mode != "rgb_array":
            return None

        if self.surface is None:
            os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
            import pygame

            pygame.init()
            self.surface = pygame.Surface(self.render_size)

        self.renderer.show(self.surface)

        import pygame

        frame = pygame.surfarray.array3d(self.surface)
        return np.transpose(frame, (1, 0, 2))

    def close(self):
        import pygame

        pygame.quit()


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video-folder", type=Path, default=None)
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=100)
    return parser.parse_args()


def main():
    args = parse_args()
    render_mode = "rgb_array" if args.video_folder else None
    env = MyCustomEnv(render_mode=render_mode, max_steps=args.max_steps)

    if args.video_folder:
        args.video_folder.mkdir(parents=True, exist_ok=True)
        env = gym.wrappers.RecordVideo(
            env,
            video_folder=str(args.video_folder),
            episode_trigger=lambda episode_id: True,
            disable_logger=True,
        )

    for _ in range(args.episodes):
        obs, info = env.reset()
        terminated = False
        truncated = False

        while not terminated and not truncated:
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            print(f"action={action}  reward={reward:.3f}  term={terminated}  trunc={truncated}")

    env.close()

if __name__ == "__main__":
    main()
