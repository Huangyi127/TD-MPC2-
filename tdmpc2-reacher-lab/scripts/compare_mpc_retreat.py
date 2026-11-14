"""Simulation A/B test for one-shot retreat or near-goal slowing before retreat."""

import argparse
from collections import deque
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path

from _paths import ROOT


XY_RADIUS = .025
TILT_LIMIT = 15.
HEIGHT_LIMIT = .015
ARRIVAL_SPEED = .12
SETTLED_SPEED = .03
ARRIVAL_STEPS = 3
OPEN_STEPS = 4
LIFT_STEPS_MAX = 64
LIFT_CLEARANCE = .08
CUP_CLEARANCE = .06
HOLD_STEPS = 50
SAMPLES = 1024
SLOW_RADIUS = .08
NEAR_XY_CAP = .15  # Normalized actuator command, not a velocity in m/s.


def slow_xy_action(action, distance_xy):
    """Keep XYZ direction in the horizontal plane; leave Z and grip unchanged."""
    if distance_xy >= SLOW_RADIUS:
        return action, None, False
    blend = min(1., max(0., (distance_xy - XY_RADIUS) / (SLOW_RADIUS - XY_RADIUS)))
    cap = NEAR_XY_CAP + (math.sqrt(2.) - NEAR_XY_CAP) * blend
    magnitude = math.hypot(float(action[0]), float(action[1]))
    if magnitude <= cap:
        return action, cap, False
    limited = action.copy()
    limited[:2] *= cap / magnitude
    return limited, cap, True


class Retreat:
    def __init__(self, enabled):
        self.enabled = enabled
        self.phase = "mpc"
        self.consecutive = 0
        self.phase_steps = 0
        self.trigger_step = None
        self.clear_step = None
        self.lift_timed_out = False
        self.anchor_z = None

    def override(self):
        if self.phase == "mpc":
            return None
        return (0., 0., .35 if self.phase == "lift" else 0., -1.)

    def update(self, step, arrival, tcp_z, cup_z):
        if not self.enabled:
            return
        if self.phase == "mpc":
            self.consecutive = self.consecutive + 1 if arrival else 0
            if self.consecutive >= ARRIVAL_STEPS:
                self.trigger_step, self.anchor_z = step, tcp_z
                self.phase, self.phase_steps = "open", 0
        elif self.phase == "open":
            self.phase_steps += 1
            if self.phase_steps >= OPEN_STEPS:
                self.phase, self.phase_steps = "lift", 0
        elif self.phase == "lift":
            self.phase_steps += 1
            if tcp_z - self.anchor_z >= LIFT_CLEARANCE and tcp_z - cup_z >= CUP_CLEARANCE:
                self.clear_step = step
                self.phase = "hold"
            elif self.phase_steps >= LIFT_STEPS_MAX:
                self.lift_timed_out = True
                self.phase = "hold"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default="original_300k_s1")
    parser.add_argument("--samples", type=int, choices=(512, 1024), default=SAMPLES)
    parser.add_argument("--best", action="store_true", help="Use the validation-selected best.pt.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[3004, 3013])
    parser.add_argument("--slowdown", action="store_true",
                        help="Compare existing retreat vs. XY slowing plus the same retreat rule.")
    parser.add_argument("--video", action="store_true")
    parser.add_argument("--flip-video", action="store_true", help="Flip vertically for upside-down EGL rendering.")
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or min(args.seeds) < 0:
        parser.error("Give unique, nonnegative scene seeds.")
    if args.flip_video and not args.video:
        parser.error("--flip-video requires --video.")

    run = Path(args.run).expanduser()
    if not run.is_absolute():
        run = ROOT / "runs" / run
    run = run.resolve()
    settings, cfg, manifest = (read(run / n) for n in ("settings.json", "agent_config.json", "manifest.json"))
    expected_dim = 54 if settings.get("observation_mode") == "kinematics" else 39
    if (settings["task"] != "coffee-push-v3"
            or cfg["obs_shape"] != {"state": [expected_dim]} or cfg["action_dim"] != 4
            or not cfg["mpc"] or cfg["compile"]):
        raise ValueError("Use a compatible Coffee Push run with MPC and compile=false.")
    checkpoint = run / "checkpoints" / ("best.pt" if args.best else "final.pt")
    with checkpoint.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    sidecar = checkpoint.with_suffix(".json")
    if sidecar.is_file() and read(sidecar)["sha256"] != digest:
        raise ValueError("Checkpoint SHA256 does not match its metadata.")

    os.environ.setdefault("MUJOCO_GL", settings["render_backend"])
    import numpy as np
    import torch
    from contextlib import nullcontext
    from coffee_lab.environment import CoffeePushEnv
    from coffee_lab.evaluation import action_for
    from coffee_lab.io import append_csv, write_json
    from coffee_lab.randomness import isolated_evaluation, seed_all
    from coffee_lab.upstream import activate_source, specification

    if not torch.cuda.is_available():
        raise RuntimeError("The official MPC requires CUDA.")
    if manifest["upstream"]["revision"] != specification()["revision"]:
        raise ValueError("The source run used a different upstream revision.")
    activate_source()
    from common.parser import cfg_to_dataclass
    from omegaconf import OmegaConf
    from tdmpc2 import TDMPC2

    torch.set_float32_matmul_precision(manifest.get("float32_matmul_precision", "high"))
    agent = TDMPC2(cfg_to_dataclass(OmegaConf.create({**cfg, "num_samples": args.samples})))
    agent.load(torch.load(checkpoint, map_location="cpu", weights_only=True))
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    output = run / "retreat_comparison" / stamp
    output.mkdir(parents=True, exist_ok=False)
    modes = ("retreat", "slow_retreat") if args.slowdown else ("mpc", "retreat")
    write_json(output / "manifest.json", {
        "checkpoint": str(checkpoint), "checkpoint_sha256": digest,
        "seeds": args.seeds, "mpc_samples": args.samples,
        "modes": modes,
        "slowdown": ({"start_xy_m": SLOW_RADIUS, "full_slow_xy_m": XY_RADIUS,
                      "min_normalized_xy_norm": NEAR_XY_CAP,
                      "interpolation": "linear up to sqrt(2) at 8 cm",
                      "applies_to": "MPC XY commands only, before retreat"}
                     if args.slowdown else None),
        "arrival": {"xy_m": XY_RADIUS, "tilt_deg": TILT_LIMIT, "height_m": HEIGHT_LIMIT,
                    "linear_speed_mps": ARRIVAL_SPEED, "consecutive_steps": ARRIVAL_STEPS},
        "retreat": {"open_steps": OPEN_STEPS, "max_lift_steps": LIFT_STEPS_MAX,
                    "lift_from_trigger_m": LIFT_CLEARANCE, "vertical_cup_clearance_m": CUP_CLEARANCE},
        "tail": {"steps": HOLD_STEPS, "linear_speed_mps": SETTLED_SPEED},
        "speed_estimator": "3D displacement divided by elapsed simulation time over up to four control steps",
        "video": args.video, "flip_video": args.flip_video,
    })
    print(f"Output: {output}", flush=True)

    def episode(seed, mode):
        folder = output / mode
        folder.mkdir(exist_ok=True)
        with isolated_evaluation(agent):
            seed_all(seed + 1_000_000)
            env = CoffeePushEnv(settings, seed=seed, render=args.video)
            gate = Retreat(mode != "mpc")
            try:
                obs, _ = env.reset()
                digest_obs = hashlib.sha256(np.asarray(obs, dtype=np.float32).tobytes()).hexdigest()
                base = env.raw.unwrapped
                initial_cup = np.array(env.scene()["cup"])
                current_xy = float(np.linalg.norm(initial_cup[:2] - np.asarray(env.scene()["target"])[:2]))
                positions = deque([(float(base.data.time), initial_cup)], maxlen=5)
                tail = deque(maxlen=HOLD_STEPS)
                any_native = False
                best_xy = float("inf")
                entry_step, entry_speed = None, None
                clipped_steps = 0
                context = nullcontext(None)
                if args.video:
                    import imageio.v2 as imageio
                    context = imageio.get_writer(str(folder / f"scene_{seed}.mp4"), fps=settings["video_fps"])

                def frame(writer):
                    if writer is not None:
                        rgb = env.raw.render()
                        writer.append_data(np.ascontiguousarray(rgb[::-1]) if args.flip_video else rgb)

                with context as writer:
                    frame(writer)
                    for step in range(1, settings["max_episode_steps"] + 1):
                        phase = gate.phase
                        override = gate.override()
                        action = (action_for(agent, obs, step == 1, "mpc") if override is None else
                                  np.asarray(override, dtype=np.float32))
                        raw_xy_norm = math.hypot(float(action[0]), float(action[1]))
                        cap, clipped = None, False
                        if mode == "slow_retreat" and override is None:
                            action, cap, clipped = slow_xy_action(action, current_xy)
                        clipped_steps += int(clipped)
                        obs, _, term, trunc, info = env.step(action)
                        scene = env.scene()
                        cup, tcp, target = (np.asarray(scene[key]) for key in ("cup", "tcp", "target"))
                        xy = float(np.linalg.norm(cup[:2] - target[:2]))
                        height = abs(float(cup[2] - initial_cup[2]))
                        z_up = base.data.body("obj").xmat.reshape(3, 3)[2, 2]
                        tilt = float(math.degrees(math.acos(float(np.clip(z_up, -1., 1.)))))
                        positions.append((float(base.data.time), cup))
                        t0, p0 = positions[0]
                        dt = positions[-1][0] - t0
                        if dt <= 0:
                            raise RuntimeError("Simulation time did not advance.")
                        speed = float(np.linalg.norm(cup - p0) / dt)
                        if entry_step is None and xy <= XY_RADIUS:
                            entry_step, entry_speed = step, speed
                        placed = xy <= XY_RADIUS and height <= HEIGHT_LIMIT and tilt <= TILT_LIMIT
                        settled = placed and speed <= SETTLED_SPEED
                        hand_clear = float(tcp[2] - cup[2]) >= CUP_CLEARANCE
                        native = bool(info["success"])
                        any_native |= native
                        best_xy = min(best_xy, xy)
                        tail.append((settled, hand_clear, gate.clear_step is not None and phase == "hold"))
                        gate.update(step, placed and speed <= ARRIVAL_SPEED, float(tcp[2]), float(cup[2]))
                        append_csv(folder / f"scene_{seed}_trajectory.csv", {
                            "step": step, "phase_executed": phase, "phase_next": gate.phase,
                            "success": int(native), "goal_distance_xy_m": xy, "cup_tilt_deg": tilt,
                            "cup_height_error_m": height, "cup_speed_mps": speed,
                            "vertical_clearance_m": float(tcp[2] - cup[2]),
                            "strict_settled": int(settled),
                            "xy_error_before_action_m": current_xy,
                            "raw_xy_action_norm": raw_xy_norm,
                            "xy_action_cap": cap, "xy_action_clipped": int(clipped),
                            **{f"action_{i}": float(v) for i, v in enumerate(action)},
                            **{f"{part}_{axis}": float(v) for part, values in scene.items()
                               for axis, v in zip("xyz", values)},
                        })
                        current_xy = xy
                        frame(writer)
                        if term or trunc:
                            break
                result = {
                    "scene_seed": seed, "initial_state_sha256": digest_obs,
                    "native_success_any": int(any_native), "native_success_final": int(native),
                    "best_xy_m": best_xy, "final_xy_m": xy, "final_tilt_deg": tilt,
                    "final_vertical_clearance_m": float(tcp[2] - cup[2]),
                    "strict_hold_final": int(len(tail) == HOLD_STEPS and all(s for s, _, _ in tail)),
                    "strict_hold_hand_clear": int(len(tail) == HOLD_STEPS and all(s and h for s, h, _ in tail)),
                    "retreated_and_held": int(len(tail) == HOLD_STEPS and all(s and h and c for s, h, c in tail)),
                    "trigger_step": gate.trigger_step, "clear_step": gate.clear_step,
                    "lift_timed_out": gate.lift_timed_out, "steps": step,
                    "first_xy_entry_step": entry_step, "first_xy_entry_speed_mps": entry_speed,
                    "xy_clipped_steps": clipped_steps,
                }
                append_csv(folder / "episodes.csv", result)
                print(f"{mode} scene={seed}: {json.dumps(result)}", flush=True)
                return result
            finally:
                env.close()

    pairs = []
    for seed in args.seeds:
        a, b = (episode(seed, mode) for mode in modes)
        if a["initial_state_sha256"] != b["initial_state_sha256"]:
            raise ValueError(f"Unpaired initial state for scene {seed}.")
        pairs.append({"scene_seed": seed, modes[0]: a, modes[1]: b})
    result = {"pairs": pairs}
    for mode in modes:
        result[mode] = {key: sum(p[mode][key] for p in pairs) for key in (
            "native_success_final", "strict_hold_final", "strict_hold_hand_clear", "retreated_and_held")}
    write_json(output / "summary.json", result)
    print(f"Results: {output}", flush=True)


if __name__ == "__main__":
    main()
