"""Closed-loop evaluation with paired initial scenes and optional streaming video."""

from contextlib import nullcontext
import hashlib
from pathlib import Path
import time

import numpy as np
import torch

from coffee_lab.environment import CoffeePushEnv
from coffee_lab.io import append_csv
from coffee_lab.randomness import isolated_evaluation, seed_all
from coffee_lab.stability import PlacementEpisode, parameters


def observation_tensor(obs):
    return torch.as_tensor(obs, dtype=torch.float32)


def synchronize():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def action_for(agent, obs, first, mode):
    # mpc=False is a same-checkpoint ablation, not an independently trained SAC.
    agent.cfg.mpc = mode == "mpc"
    with torch.no_grad():
        return agent.act(observation_tensor(obs), t0=first, eval_mode=True).detach().cpu().numpy()


def evaluate(settings, agent, seeds, output_dir, mode="mpc", video=False,
             train_step=0, env_factory=CoffeePushEnv, measure_latency=False):
    if mode not in {"mpc", "policy", "random"}:
        raise ValueError("mode must be mpc, policy, or random.")
    if mode != "random" and agent is None:
        raise ValueError("A learned controller needs a checkpoint.")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    original_mpc = agent.cfg.mpc if agent is not None else None
    rows = []
    with isolated_evaluation(agent):
        try:
            if measure_latency and mode != "random":
                # Warm up in a separate scene, then discard its state and RNG.
                warm = env_factory(settings, seed=987654, render=False)
                try:
                    seed_all(987654)
                    obs, _ = warm.reset()
                    for t in range(10):
                        action = action_for(agent, obs, t == 0, mode)
                        obs, _, term, trunc, _ = warm.step(action)
                        if term or trunc:
                            obs, _ = warm.reset()
                            action_for(agent, obs, True, mode)
                    synchronize()
                finally:
                    warm.close()
            for scene_seed in seeds:
                seed_all(int(scene_seed) + 1_000_000)
                env = env_factory(settings, seed=int(scene_seed), render=video)
                writer_context = nullcontext(None)
                try:
                    obs, _ = env.reset()
                    initial = env.scene()
                    initial_state_hash = hashlib.sha256(np.asarray(obs, dtype=np.float32).tobytes()).hexdigest()
                    if video:
                        import imageio.v2 as imageio
                        video_path = output_dir / f"{mode}_scene_{scene_seed}.mp4"
                        writer_context = imageio.get_writer(str(video_path), fps=settings["video_fps"])
                    total_reward, success_any, first_success = 0.0, False, None
                    success_tail, latencies = [], []
                    placement = PlacementEpisode(parameters(settings)["hold_steps"])
                    original_return = 0.0
                    terminated = truncated = False
                    trajectory_path = output_dir / f"{mode}_scene_{scene_seed}_trajectory.csv"
                    if trajectory_path.exists():
                        raise FileExistsError(f"Refusing to append to an old trajectory: {trajectory_path}")
                    with writer_context as writer:
                        if writer is not None:
                            writer.append_data(env.render())
                        for t in range(settings["max_episode_steps"]):
                            if measure_latency:
                                synchronize()
                                started = time.perf_counter()
                            action = env.action_space.sample() if mode == "random" else action_for(agent, obs, t == 0, mode)
                            if measure_latency:
                                synchronize()
                                latencies.append((time.perf_counter() - started) * 1000)
                            obs, reward, terminated, truncated, info = env.step(action)
                            total_reward += reward
                            original_return += float(info.get("original_reward", reward))
                            physical = info.get("placement", {})
                            if physical:
                                placement.add(physical)
                            success = bool(info["success"])
                            success_any = success_any or success
                            success_tail.append(success)
                            if success and first_success is None:
                                first_success = t + 1
                            scene = env.scene()
                            distance = float(np.linalg.norm(np.asarray(scene["cup"]) - scene["target"]))
                            append_csv(trajectory_path, {
                                "step": t + 1, "reward": reward, "success": int(success),
                                "distance_m": distance,
                                "original_reward": float(info.get("original_reward", reward)),
                                **physical,
                                **{f"action_{i}": float(value) for i, value in enumerate(action)},
                                **{f"reward_{key}": value for key, value in info.get("reward_terms", {}).items()},
                                **{f"{part}_{axis}": values[i] for part, values in scene.items()
                                   for i, axis in enumerate("xyz")},
                            })
                            if writer is not None:
                                writer.append_data(env.render())
                            if terminated or truncated:
                                break
                    row = {
                        "train_step": train_step, "scene_seed": int(scene_seed), "mode": mode,
                        "initial_state_sha256": initial_state_hash,
                        "episode_return": total_reward, "env_steps": t + 1,
                        "original_episode_return": original_return,
                        "control_dt_s": info.get("control_dt_s"),
                        "required_hold_steps": placement.required,
                        **placement.summary(),
                        "success_any": int(success_any), "success_final": int(success_tail[-1]),
                        # This is only target occupancy, not upright/stable placement.
                        "last20_target_occupancy": int(len(success_tail) >= 20 and all(success_tail[-20:])),
                        "first_success_step": first_success, "final_distance_m": distance,
                        "latency_mean_ms": float(np.mean(latencies)) if latencies else None,
                        "latency_p95_ms": float(np.percentile(latencies, 95)) if latencies else None,
                        "terminated": int(terminated), "truncated": int(truncated),
                        **{f"initial_{part}_{axis}": values[i] for part, values in initial.items()
                           for i, axis in enumerate("xyz")},
                    }
                    append_csv(output_dir / "episodes.csv", row)
                    rows.append(row)
                    print(f"Eval {mode}, scene={scene_seed}: final={row['success_final']}, distance={distance:.3f}m", flush=True)
                finally:
                    env.close()
        finally:
            if agent is not None:
                agent.cfg.mpc = original_mpc
    return rows


def summarize(rows):
    summary = {
        "episodes": len(rows),
        "success_any": float(np.mean([row["success_any"] for row in rows])),
        "success_final": float(np.mean([row["success_final"] for row in rows])),
        "episode_return": float(np.mean([row["episode_return"] for row in rows])),
        "final_distance_m": float(np.mean([row["final_distance_m"] for row in rows])),
    }
    for key in ("stable_success_any", "stable_success_final", "stable_tail_fraction",
                "longest_stable_steps", "goal_exits", "max_overshoot_m", "final_distance_xy_m",
                "final_speed_mps", "final_angular_speed_radps", "final_tilt_deg", "original_episode_return",
                "min_distance_xy_m", "max_tilt_deg", "toppled_any", "placed_any"):
        if all(key in row for row in rows):
            summary[key] = float(np.mean([row[key] for row in rows]))
    if all("closest_upright_distance_xy_m" in row for row in rows):
        distances = [row["closest_upright_distance_xy_m"] for row in rows
                     if row["closest_upright_distance_xy_m"] is not None]
        summary["upright_distance_episodes"] = len(distances)
        summary["closest_upright_distance_xy_m"] = float(np.mean(distances)) if distances else None
    return summary
