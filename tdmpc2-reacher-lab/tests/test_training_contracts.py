"""CPU checks for collection correctness, independent of the unavailable GPU."""

from pathlib import Path
from types import SimpleNamespace
import json
import random
import sys
import tempfile
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from coffee_lab.config import load_settings, validate
from coffee_lab.evaluation import evaluate
from coffee_lab.io import save_weights
from coffee_lab.randomness import isolated_evaluation, seed_all
from coffee_lab.training import Episode, train_loop


class FakeSpace:
    shape = (1,)

    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)

    def sample(self):
        return self.rng.uniform(-1, 1, size=(1,)).astype(np.float32)


class FakeEnv:
    def __init__(self, settings, seed=0, render=False, terminate=False):
        self.limit = settings["max_episode_steps"]
        self.action_space = FakeSpace(seed)
        self.initial = (seed % 100) / 100
        self.closed = False
        self.terminate = terminate

    def reset(self):
        self.t = 0
        return np.zeros(3, dtype=np.float32), {}

    def step(self, action):
        self.t += 1
        return (np.full(3, self.t, dtype=np.float32), 1.,
                self.terminate and self.t == 1, self.t == self.limit,
                {"success": self.t == self.limit})

    def scene(self):
        return {"cup": [self.initial, self.t / 100, 0], "target": [0, .5, 0], "tcp": [0, 0, 0]}

    def close(self):
        self.closed = True


class FakeAgent:
    def __init__(self):
        self.cfg = SimpleNamespace(mpc=True)
        self._prev_mean = torch.ones(3, 1)
        self.first_flags = []
        self.update_count = 0

    def act(self, obs, t0=False, eval_mode=False):
        self.first_flags.append(t0)
        self._prev_mean.add_(1)
        return torch.zeros(1)

    def update(self, buffer):
        if not buffer.episodes:
            raise AssertionError("Update without replay data")
        self.update_count += 1
        return {"total_loss": torch.tensor(1.)}

    def save(self, path):
        Path(path).write_bytes(b"test-weights")


class FakeBuffer:
    def __init__(self):
        self.episodes = []

    def add(self, episode):
        self.episodes.append(episode)


def settings():
    return {"steps": 8, "max_episode_steps": 3, "seed_steps": 3,
            "warmup_updates": 2, "horizon": 2, "episodic": False,
            "eval_freq": 4, "checkpoint_freq": 4, "log_freq": 2}


class TrainingContractTests(unittest.TestCase):
    def test_reset_row_and_successor_alignment(self):
        episode = Episode(np.zeros(2), (1,))
        episode.add(np.ones(2), np.array([.3]), 7., False)
        self.assertTrue(np.isnan(episode.actions[0]).all())
        self.assertTrue(np.isnan(episode.rewards[0]))
        self.assertEqual(episode.rewards[1], 7.)
        np.testing.assert_array_equal(episode.observations[1], np.ones(2))
        self.assertEqual(episode.terminated[1], 0.)

    def test_truncation_is_not_terminal_and_updates_use_completed_replay(self):
        cfg, agent, buffer = settings(), FakeAgent(), FakeBuffer()
        checkpoints = []
        with tempfile.TemporaryDirectory() as directory:
            result = train_loop(cfg, FakeEnv(cfg), agent, buffer, directory,
                                pack_episode=lambda episode: episode,
                                checkpoint_callback=lambda *args: checkpoints.append(args[2]))
            self.assertEqual(result["updates"], 7)
            self.assertEqual(result["completed_episodes"], 2)
            self.assertEqual(result["trailing_episode_steps_not_in_replay"], 2)
            self.assertEqual(len(buffer.episodes), 2)
            for episode in buffer.episodes:
                self.assertEqual(episode.steps, 3)
                self.assertEqual(episode.terminated[1:], [0., 0., 0.])
            self.assertEqual(agent.first_flags, [True, False, False, True, False])
            self.assertIn("final", checkpoints)

    def test_unexpected_true_termination_is_reported_not_erased(self):
        cfg = settings()
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(RuntimeError, "true termination"):
                train_loop(cfg, FakeEnv(cfg, terminate=True), FakeAgent(), FakeBuffer(), directory,
                           checkpoint_callback=lambda *args: None)
            status = json.loads((Path(directory) / "status.json").read_text())
            self.assertEqual(status["status"], "failed")
            self.assertEqual(status["updates"], 0)

    def test_evaluation_does_not_change_training_rng_or_plan(self):
        seed_all(123)
        expected = (random.random(), np.random.rand(), torch.rand(1))
        seed_all(123)
        agent = FakeAgent()
        with tempfile.TemporaryDirectory() as directory:
            rows = evaluate(settings(), agent, [21, 22], directory, env_factory=FakeEnv)
            self.assertEqual(len(rows), 2)
        actual = (random.random(), np.random.rand(), torch.rand(1))
        self.assertEqual(expected[:2], actual[:2])
        torch.testing.assert_close(expected[2], actual[2])
        torch.testing.assert_close(agent._prev_mean, torch.ones(3, 1))
        self.assertTrue(agent.cfg.mpc)

    def test_paired_scene_geometry_across_controllers(self):
        agent = FakeAgent()
        with tempfile.TemporaryDirectory() as directory:
            learned = evaluate(settings(), agent, [21], Path(directory) / "learned", env_factory=FakeEnv)
            random_rows = evaluate(settings(), None, [21], Path(directory) / "random", mode="random", env_factory=FakeEnv)
        for key in learned[0]:
            if key.startswith("initial_"):
                self.assertEqual(learned[0][key], random_rows[0][key])

    def test_same_output_cannot_silently_duplicate_trajectory(self):
        with tempfile.TemporaryDirectory() as directory:
            evaluate(settings(), None, [21], directory, mode="random", env_factory=FakeEnv)
            with self.assertRaises(FileExistsError):
                evaluate(settings(), None, [21], directory, mode="random", env_factory=FakeEnv)

    def test_atomic_checkpoint_has_hash_and_resume_limitation(self):
        with tempfile.TemporaryDirectory() as directory:
            path = save_weights(FakeAgent(), directory, "final", 8, 7)
            metadata = json.loads(path.with_suffix(".json").read_text())
            self.assertEqual(metadata["step"], 8)
            self.assertIn("not a full", metadata["kind"])
            self.assertEqual(len(metadata["sha256"]), 64)
            self.assertFalse(path.with_suffix(".pt.tmp").exists())

    def test_configs_have_actual_updates_and_same_planner(self):
        root = Path(__file__).resolve().parents[1]
        smoke = validate(load_settings(root / "configs/smoke.yaml"))
        baseline = validate(load_settings(root / "configs/baseline.yaml"))
        self.assertGreater(smoke["steps"], smoke["seed_steps"])
        self.assertEqual(baseline["warmup_updates"], baseline["seed_steps"])
        for key in ("task", "model_size", "horizon", "iterations", "num_samples"):
            self.assertEqual(smoke[key], baseline[key])

    def test_config_inheritance_cycle_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cycle.yaml"
            path.write_text("extends: cycle.yaml\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Circular"):
                load_settings(path)

    def test_state_is_restored_even_if_evaluation_fails(self):
        agent = FakeAgent()
        with self.assertRaises(RuntimeError):
            with isolated_evaluation(agent):
                agent._prev_mean.add_(10)
                raise RuntimeError("test failure")
        torch.testing.assert_close(agent._prev_mean, torch.ones(3, 1))


if __name__ == "__main__":
    unittest.main()
