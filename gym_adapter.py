"""Optional adapter: pip install gymnasium numpy."""
import gymnasium as gym
import numpy as np
from cube_env import CubeEnv


class RubiksCubeEnv(gym.Env):
    metadata = {"render_modes": ["ansi"]}

    def __init__(self, scramble_length=3, max_steps=100, render_mode=None):
        if render_mode not in (None, "ansi"):
            raise ValueError("Supported render_mode: None or 'ansi'")
        self.render_mode = render_mode
        self.core = CubeEnv(scramble_length, max_steps)
        self.action_space = gym.spaces.Discrete(12)
        self.observation_space = gym.spaces.Box(0, 5, shape=(54,), dtype=np.int64)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None or not hasattr(self, "_core_seeded"):
            core_seed = int(self.np_random.integers(0, 2**63))
            self._core_seeded = True
        else:
            core_seed = None
        obs, info = self.core.reset(seed=core_seed, options=options)
        return np.array(obs, dtype=np.int64), info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.core.step(action)
        return np.array(obs, dtype=np.int64), reward, terminated, truncated, info

    def render(self):
        return self.core.render() if self.render_mode == "ansi" else None

