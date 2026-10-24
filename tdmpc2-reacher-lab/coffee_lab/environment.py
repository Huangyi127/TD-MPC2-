"""Native Gymnasium interface; never treat a time limit as a true termination."""

import numpy as np


class CoffeePushEnv:
    def __init__(self, settings, seed, render=False):
        import gymnasium as gym
        import metaworld  # Registers the Meta-World/MT1 factory.

        self.raw = gym.make(
            "Meta-World/MT1", env_name=settings["task"], seed=seed,
            max_episode_steps=settings["max_episode_steps"],
            terminate_on_success=False,
            reward_function_version=settings["reward_function_version"],
            reward_normalization_method=None, normalize_observations=False,
            render_mode="rgb_array" if render else None,
            camera_name=settings.get("camera_name", "corner4"),
            width=settings["video_width"], height=settings["video_height"],
        )
        self.observation_space = self.raw.observation_space
        self.action_space = self.raw.action_space
        self._seed = seed
        self.action_space.seed(seed)

    @staticmethod
    def _obs(value):
        value = np.asarray(value, dtype=np.float32)
        if value.ndim != 1 or not np.isfinite(value).all():
            raise ValueError("Expected a finite one-dimensional state observation.")
        return value.copy()

    def reset(self):
        obs, info = self.raw.reset()
        self._steps = 0
        return self._obs(obs), info

    def step(self, action):
        action = np.asarray(action, dtype=np.float32)
        if action.shape != self.action_space.shape or not np.isfinite(action).all():
            raise ValueError("Invalid action shape or non-finite action.")
        if np.any(action < self.action_space.low - 1e-5) or np.any(action > self.action_space.high + 1e-5):
            raise ValueError("Action is outside environment bounds.")
        obs, reward, terminated, truncated, info = self.raw.step(action)
        self._steps += 1
        if not np.isfinite(reward):
            raise ValueError("Non-finite reward.")
        if "success" not in info:
            raise KeyError("Meta-World did not provide an explicit success flag.")
        return self._obs(obs), float(reward), bool(terminated), bool(truncated), info

    def scene(self):
        base = self.raw.unwrapped
        return {
            "cup": np.asarray(base._get_pos_objects(), dtype=float).copy().tolist(),
            "target": np.asarray(base._target_pos, dtype=float).copy().tolist(),
            "tcp": np.asarray(base.tcp_center, dtype=float).copy().tolist(),
        }

    def render(self):
        return self.raw.render()

    def close(self):
        self.raw.close()
