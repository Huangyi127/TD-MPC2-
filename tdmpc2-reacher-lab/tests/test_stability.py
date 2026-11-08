"""Reward incentives, dwell semantics, and actual MuJoCo observation/action contracts."""

from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from coffee_lab.config import load_settings, validate
from coffee_lab.environment import CoffeePushEnv
from coffee_lab.io import project_provenance
from coffee_lab.stability import DEFAULTS, PlacementEpisode, placement_metrics, shaped_reward

ROOT = Path(__file__).resolve().parents[1]


def metrics(x=0., speed=0., tilt=0., height=0.):
    return placement_metrics([x, 0., height], [0., 0., 0.], [speed, 0., 0.],
                             [0., 0., 0.], tilt, [-.2, 0., 0.], [1., 0.], DEFAULTS)


class StabilityTests(unittest.TestCase):
    def test_source_zip_has_reproducible_code_identity_without_git(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "coffee_lab").mkdir()
            source = root / "coffee_lab/example.py"
            source.write_text("value = 1\n", encoding="utf-8")
            with patch("coffee_lab.io.subprocess.run", side_effect=FileNotFoundError):
                first = project_provenance(root)
                self.assertIsNone(first["project_revision"])
                self.assertIsNone(first["project_dirty"])
                self.assertEqual(first, project_provenance(root))
                source.write_text("value = 2\n", encoding="utf-8")
                self.assertNotEqual(first["code_sha256"], project_provenance(root)["code_sha256"])

    def test_fast_pass_is_not_stable_and_pays_less_than_slow_placement(self):
        slow, fast = metrics(), metrics(speed=.3)
        self.assertEqual(slow["stable"], 1)
        self.assertEqual(fast["in_goal"], 1)
        self.assertEqual(fast["stable"], 0)
        args = (0., np.zeros(4), np.zeros(4), DEFAULTS)
        self.assertGreater(shaped_reward(10., slow, *args)[0], shaped_reward(10., fast, *args)[0])

    def test_overshoot_has_direction_and_cost_even_with_identical_native_reward(self):
        past, before = metrics(.08), metrics(-.08)
        self.assertAlmostEqual(past["overshoot_m"], .08)
        self.assertEqual(before["overshoot_m"], 0.)
        args = (.08, np.zeros(4), np.zeros(4), DEFAULTS)
        self.assertLess(shaped_reward(1., past, *args)[0], shaped_reward(1., before, *args)[0])

    def test_tilt_lift_and_spin_cannot_count_as_stable_placement(self):
        self.assertEqual(metrics(tilt=30.)["stable"], 0)
        self.assertEqual(metrics(height=.03)["stable"], 0)
        spin = placement_metrics([0., 0., 0.], [0., 0., 0.], [0., 0., 0.],
                                 [0., 0., 2.], 0., [-.2, 0., 0.], [1., 0.], DEFAULTS)
        self.assertEqual(spin["stable"], 0)

    def test_ever_holding_then_leaving_fails_final_hold(self):
        episode = PlacementEpisode(3)
        for _ in range(3):
            episode.add(metrics())
        self.assertEqual(episode.summary()["stable_success_final"], 1)
        episode.add(metrics(x=.1))
        summary = episode.summary()
        self.assertEqual(summary["stable_success_any"], 1)
        self.assertEqual(summary["stable_success_final"], 0)
        self.assertEqual(summary["goal_exits"], 1)
        self.assertEqual(summary["longest_stable_steps"], 3)
        self.assertEqual(summary["first_stable_hold_step"], 3)

    def test_one_fast_step_resets_continuous_hold_counter(self):
        episode = PlacementEpisode(3)
        for value in (metrics(), metrics(), metrics(speed=.3), metrics(), metrics()):
            episode.add(value)
        self.assertEqual(episode.summary()["stable_success_any"], 0)
        episode.add(metrics())
        self.assertEqual(episode.summary()["stable_success_final"], 1)

    def test_new_configs_are_valid_and_control_matches_except_reward(self):
        stable = validate(load_settings(ROOT / "configs/stable.yaml"))
        control = validate(load_settings(ROOT / "configs/stable_control.yaml"))
        smoke = validate(load_settings(ROOT / "configs/stable_smoke.yaml"))
        self.assertEqual(smoke["steps"], 4000)
        self.assertEqual({**stable, "reward_mode": "original"}, control)
        for overrides in ({"max_speed_mps": 0.}, {"hold_steps": 501},
                          {"max_tilt_deg": float("nan")}, {"unknown": 1.}):
            with self.assertRaises(ValueError):
                validate({**stable, "stability": overrides})
        with self.assertRaises(ValueError):
            validate({**stable, "observation_mode": "original"})


class RealStableEnvironmentTests(unittest.TestCase):
    def test_resting_mug_can_satisfy_velocity_and_dwell_thresholds(self):
        settings = load_settings(ROOT / "configs/stable_smoke.yaml")
        env = CoffeePushEnv(settings, seed=201)
        try:
            env.reset()
            # Move only the METRIC target to the stationary mug. No cup state,
            # actions, friction, or machine geometry are modified by this test.
            env.raw.unwrapped._target_pos = np.array(env.scene()["cup"])
            episode = PlacementEpisode(50)
            for _ in range(500):
                _, _, _, _, info = env.step(np.zeros(4, dtype=np.float32))
                episode.add(info["placement"])
            self.assertEqual(episode.summary()["stable_success_final"], 1)
            self.assertLess(info["placement"]["cup_speed_mps"], .03)
        finally:
            env.close()

    def test_kinematics_observable_raw_action_unchanged_and_reset_clears_history(self):
        settings = load_settings(ROOT / "configs/stable_smoke.yaml")
        env = CoffeePushEnv(settings, seed=123)
        try:
            obs, _ = env.reset()
            self.assertEqual(obs.shape, (54,))
            self.assertEqual(env.observation_space.shape, obs.shape)
            np.testing.assert_array_equal(obs[-6:-2], np.zeros(4))
            action = np.array([.2, -.3, .1, -.4], dtype=np.float32)
            with patch.object(env.raw, "step", wraps=env.raw.step) as step:
                next_obs, reward, term, trunc, info = env.step(action)
                np.testing.assert_array_equal(step.call_args.args[0], action)
            self.assertTrue(np.isfinite(next_obs).all())
            self.assertFalse(term or trunc)
            np.testing.assert_array_equal(next_obs[-6:-2], action)
            self.assertAlmostEqual(info["control_dt_s"], env.raw.unwrapped.dt)
            self.assertAlmostEqual(np.linalg.norm(next_obs[39:42]), info["placement"]["cup_speed_mps"], places=5)
            self.assertAlmostEqual(reward, sum(info["reward_terms"].values()))
            self.assertIn("success", info)  # Native success definition is preserved.
            reset_obs, _ = env.reset()
            np.testing.assert_array_equal(reset_obs[-6:-2], np.zeros(4))
            np.testing.assert_array_equal(reset_obs[45:48], np.zeros(3))
        finally:
            env.close()

    def test_old_baseline_still_returns_native_reward_and_39_features(self):
        settings = load_settings(ROOT / "configs/baseline.yaml")
        env = CoffeePushEnv(settings, seed=123)
        try:
            obs, _ = env.reset()
            self.assertEqual(obs.shape, (39,))
            _, reward, _, _, info = env.step(np.zeros(4, dtype=np.float32))
            self.assertEqual(reward, info["original_reward"])
            self.assertNotIn("reward_terms", info)
        finally:
            env.close()


if __name__ == "__main__":
    unittest.main()
