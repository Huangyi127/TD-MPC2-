from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from coffee_lab.config import load_settings, validate
from coffee_lab.environment import CoffeePushEnv
from coffee_lab.evaluation import summarize
from coffee_lab.stability import DEFAULTS, PlacementEpisode, placement_metrics
from coffee_lab.upright import DEFAULTS as UPRIGHT, directed_reward

ROOT = Path(__file__).resolve().parents[1]
START, GOAL, AXIS = [-.20, 0., 0.], [0., 0., 0.], [1., 0.]


def metrics(cup, tilt):
    return placement_metrics(cup, GOAL, [0.] * 3, [0.] * 3, tilt, START, AXIS, DEFAULTS)


def terms(cup, tilt=0., previous=START, native=1.):
    return directed_reward(native, metrics(cup, tilt), previous, cup, GOAL, AXIS, .2, 15., UPRIGHT)[1]


class UprightTests(unittest.TestCase):
    def test_reach_retained_and_forward_beats_stationary_or_sideways(self):
        self.assertEqual(sum(terms(START, tilt=10., native=2.).values()), 2.)
        forward = terms([-.16, 0., 0.])
        sideways = terms([-.16, .06, 0.])
        self.assertGreater(forward["progress"], 0.)
        self.assertGreater(sum(forward.values()), sum(sideways.values()))
        self.assertLess(sideways["lateral"], 0.)
        self.assertLess(terms([.04, 0., 0.], previous=[.02, 0., 0.])["progress"], 0.)

    def test_fallen_cup_cannot_cash_in_on_native_goal_reward(self):
        upright = terms([-.02, 0., 0.], native=10.)
        fallen = terms([-.02, 0., 0.], tilt=90., native=10.)
        self.assertGreater(upright["placed"], 0.)
        self.assertEqual(fallen["original"], 0.)
        self.assertEqual(fallen["progress"], 0.)
        self.assertEqual(fallen["placed"], 0.)
        self.assertLess(sum(fallen.values()), 0.)

    def test_closest_while_upright_ignores_nearer_fallen_state(self):
        tracker = PlacementEpisode(3)
        tracker.add(metrics([-.12, 0., 0.], 0.))
        tracker.add(metrics([-.01, 0., 0.], 90.))
        summary = tracker.summary()
        self.assertAlmostEqual(summary["closest_upright_distance_xy_m"], .12)
        self.assertAlmostEqual(summary["min_distance_xy_m"], .01)
        self.assertEqual(summary["toppled_any"], 1)
        self.assertEqual(summary["placed_any"], 0)
        untouched = PlacementEpisode(3)
        untouched.add(metrics([-.02, 0., 0.], 90.))
        aggregate = summarize([{"success_any": 0, "success_final": 0, "episode_return": 0.,
                                "final_distance_m": .02, **untouched.summary()}])
        self.assertIsNone(aggregate["closest_upright_distance_xy_m"])
        self.assertEqual(aggregate["upright_distance_episodes"], 0)

    def test_matched_budget_and_actual_mujoco_step(self):
        candidate = validate(load_settings(ROOT / "configs/upright_50k.yaml"))
        control = validate(load_settings(ROOT / "configs/stable_control.yaml"))
        delta = {k for k in candidate.keys() | control.keys() if candidate.get(k) != control.get(k)}
        self.assertEqual(delta, {"reward_mode", "upright_reward", "steps"})
        self.assertEqual(candidate["steps"], 50000)
        env = CoffeePushEnv(candidate, seed=207)
        try:
            obs, _ = env.reset()
            self.assertEqual(obs.shape, (54,))
            _, reward, _, _, info = env.step(np.zeros(4, dtype=np.float32))
            self.assertAlmostEqual(reward, sum(info["reward_terms"].values()))
            self.assertEqual(info["reward_terms"]["original"], info["original_reward"])
        finally:
            env.close()


if __name__ == "__main__":
    unittest.main()
