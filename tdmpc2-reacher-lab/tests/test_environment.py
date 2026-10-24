"""Actual Meta-World tests; no GPU training or rendering required."""

from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from coffee_lab.config import load_settings
from coffee_lab.environment import CoffeePushEnv


class EnvironmentTests(unittest.TestCase):
    def setUp(self):
        root = Path(__file__).resolve().parents[1]
        self.settings = load_settings(root / "configs/smoke.yaml")
        self.settings["max_episode_steps"] = 6

    def test_real_environment_is_goal_observable_and_truncates(self):
        env = CoffeePushEnv(self.settings, seed=123)
        try:
            obs, _ = env.reset()
            self.assertEqual(obs.dtype, np.float32)
            scene = env.scene()
            np.testing.assert_allclose(obs[-3:], scene["target"], atol=1e-6)
            self.assertEqual(env.action_space.shape, (4,))
            for step in range(6):
                _, reward, terminated, truncated, info = env.step(np.zeros(4, dtype=np.float32))
                self.assertTrue(np.isfinite(reward))
                self.assertFalse(terminated)
                self.assertEqual(truncated, step == 5)
                self.assertIn("success", info)
        finally:
            env.close()

    def test_reconstructed_scene_is_reproducible(self):
        scenes = []
        for _ in range(2):
            env = CoffeePushEnv(self.settings, seed=123)
            try:
                obs, _ = env.reset()
                scenes.append((obs, env.scene()))
            finally:
                env.close()
        np.testing.assert_array_equal(scenes[0][0], scenes[1][0])
        self.assertEqual(scenes[0][1], scenes[1][1])

    def test_bad_actions_are_rejected(self):
        env = CoffeePushEnv(self.settings, seed=123)
        try:
            env.reset()
            with self.assertRaisesRegex(ValueError, "shape"):
                env.step(np.zeros(2))
            with self.assertRaisesRegex(ValueError, "bounds"):
                env.step(np.full(4, 2.))
        finally:
            env.close()


if __name__ == "__main__":
    unittest.main()
