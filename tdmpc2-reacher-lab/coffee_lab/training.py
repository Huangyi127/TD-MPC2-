"""Online collection around official TDMPC2/Buffer, using Gymnasium V3 directly."""

from pathlib import Path
import time

import numpy as np
import torch

from coffee_lab.io import append_csv, save_weights, write_json
from coffee_lab.stability import PlacementEpisode, parameters


class Episode:
    """Reset row plus successor-aligned actions/rewards, as upstream Buffer expects."""
    def __init__(self, obs, action_shape):
        self.observations = [np.asarray(obs, dtype=np.float32).copy()]
        self.actions = [np.full(action_shape, np.nan, dtype=np.float32)]
        self.rewards = [float("nan")]
        self.terminated = [float("nan")]

    def add(self, obs, action, reward, terminated):
        self.observations.append(np.asarray(obs, dtype=np.float32).copy())
        self.actions.append(np.asarray(action, dtype=np.float32).copy())
        self.rewards.append(float(reward))
        self.terminated.append(float(terminated))

    @property
    def steps(self):
        return len(self.rewards) - 1

    def as_tensordict(self):
        from tensordict import TensorDict
        return TensorDict({
            "obs": torch.from_numpy(np.stack(self.observations)),
            "action": torch.from_numpy(np.stack(self.actions)),
            "reward": torch.tensor(self.rewards, dtype=torch.float32),
            "terminated": torch.tensor(self.terminated, dtype=torch.float32),
        }, batch_size=(self.steps + 1,))


def train_loop(settings, env, agent, buffer, run_dir, eval_callback=None,
               pack_episode=None, checkpoint_callback=save_weights):
    run_dir = Path(run_dir)
    pack_episode = pack_episode or (lambda ep: ep.as_tensordict())
    started = time.perf_counter()
    updates, step, episode_idx, completed_episodes = 0, 0, 0, 0
    obs, _ = env.reset()
    episode = Episode(obs, env.action_space.shape)
    latest_metrics = {}
    success_any, first_success = False, None
    placement = PlacementEpisode(parameters(settings)["hold_steps"])
    original_return = 0.0
    try:
        for step in range(1, settings["steps"] + 1):
            if step <= settings["seed_steps"]:
                action = env.action_space.sample()
            else:
                with torch.no_grad():
                    action = agent.act(torch.as_tensor(obs), t0=episode.steps == 0).detach().cpu().numpy()
            next_obs, reward, terminated, truncated, info = env.step(action)
            if terminated and not settings["episodic"]:
                raise RuntimeError("Unexpected true termination; inspect the environment protocol.")
            episode.add(next_obs, action, reward, terminated)
            success = bool(info["success"])
            success_any = success_any or success
            original_return += float(info.get("original_reward", reward))
            if "placement" in info:
                placement.add(info["placement"])
            if success and first_success is None:
                first_success = episode.steps
            obs = next_obs
            done = terminated or truncated
            if done:
                if episode.steps < settings["horizon"]:
                    raise RuntimeError("Episode shorter than the replay sequence horizon.")
                buffer.add(pack_episode(episode))
                completed_episodes += 1
                scene = env.scene()
                append_csv(run_dir / "train_episodes.csv", {
                    "step": step, "episode": episode_idx, "env_steps": episode.steps,
                    "episode_return": sum(episode.rewards[1:]), "success_any": int(success_any),
                    "success_final": int(success), "first_success_step": first_success,
                    "original_episode_return": original_return,
                    **placement.summary(),
                    "final_distance_m": float(np.linalg.norm(np.asarray(scene["cup"]) - scene["target"])),
                    "terminated": int(terminated), "truncated": int(truncated),
                })
                episode_idx += 1

            if step >= settings["seed_steps"]:
                if not completed_episodes:
                    raise RuntimeError("Replay has no complete episode before the first update.")
                count = settings["warmup_updates"] if step == settings["seed_steps"] else 1
                for _ in range(count):
                    raw_metrics = agent.update(buffer)
                    latest_metrics = {key: float(value) for key, value in raw_metrics.items()}
                    if not all(np.isfinite(value) for value in latest_metrics.values()):
                        raise FloatingPointError("Non-finite training loss or gradient metric.")
                    updates += 1

            if step % settings["log_freq"] == 0 or step == settings["steps"]:
                elapsed = time.perf_counter() - started
                append_csv(run_dir / "progress.csv", {
                    "step": step, "updates": updates, "elapsed_seconds": elapsed,
                    "steps_per_second": step / max(elapsed, 1e-6),
                    **{key: latest_metrics.get(key) for key in
                       ("total_loss", "consistency_loss", "reward_loss", "value_loss", "pi_loss", "grad_norm")},
                })
                print(f"step={step}/{settings['steps']} updates={updates} elapsed={elapsed/60:.1f}min", flush=True)

            if step % settings["checkpoint_freq"] == 0:
                checkpoint_callback(agent, run_dir, f"step_{step:08d}", step, updates)
            if eval_callback and (step % settings["eval_freq"] == 0 or step == settings["steps"]):
                eval_callback(agent, step)
            if done and step < settings["steps"]:
                obs, _ = env.reset()
                episode = Episode(obs, env.action_space.shape)
                success_any, first_success = False, None
                placement = PlacementEpisode(parameters(settings)["hold_steps"])
                original_return = 0.0

        if updates == 0:
            raise RuntimeError("Training ended without a parameter update.")
        # A trailing incomplete episode is intentionally not inserted into SliceSampler.
        checkpoint_callback(agent, run_dir, "final", step, updates)
        result = {"status": "completed", "step": step, "updates": updates,
                  "completed_episodes": completed_episodes,
                  "trailing_episode_steps_not_in_replay": 0 if done else episode.steps,
                  "elapsed_seconds": time.perf_counter() - started}
        write_json(run_dir / "status.json", result)
        return result
    except BaseException as error:
        # Do not mask the original error if a best-effort checkpoint also fails.
        try:
            checkpoint_callback(agent, run_dir, "interrupted" if isinstance(error, KeyboardInterrupt) else "failed", step, updates)
        except Exception as checkpoint_error:
            print(f"Could not save failure checkpoint: {checkpoint_error}", flush=True)
        write_json(run_dir / "status.json", {
            "status": "interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
            "step": step, "updates": updates, "error": str(error),
        })
        raise
