"""Replay a recorded strict validation success and export it as an MP4."""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path

from _paths import ROOT


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def select_scene(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = [row for row in csv.DictReader(stream)
                if row["mode"] == "mpc" and int(row["stable_success_final"]) == 1]
    if not rows:
        raise ValueError(f"No recorded strict MPC success in {path}")
    return min(rows, key=lambda row: (float(row["final_distance_xy_m"]), int(row["scene_seed"])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default="approach_settle_300k_s1")
    parser.add_argument("--no-flip", action="store_true", help="Keep native EGL frame orientation.")
    args = parser.parse_args()
    run = Path(args.run).expanduser()
    if not run.is_absolute():
        run = ROOT / "runs" / run
    best = read_json(run / "best_validation.json")
    step = int(best["step"])
    recorded = select_scene(run / "validation" / f"step_{step:08d}" / "episodes.csv")
    seed = int(recorded["scene_seed"])
    settings = read_json(run / "settings.json")
    cfg = read_json(run / "agent_config.json")
    manifest = read_json(run / "manifest.json")
    checkpoint = run / "checkpoints/best.pt"
    sidecar = read_json(checkpoint.with_suffix(".json"))
    with checkpoint.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if int(sidecar["step"]) != step or sidecar["sha256"] != digest:
        raise ValueError("best.pt does not match its validation step or checksum.")
    if not cfg["mpc"] or cfg["compile"]:
        raise ValueError("Expected the recorded MPC configuration with compile disabled.")
    os.environ.setdefault("MUJOCO_GL", settings["render_backend"])
    os.environ["COFFEE_VIDEO_FLIP_VERTICAL"] = "0" if args.no_flip else "1"

    import imageio.v2 as imageio
    import imageio_ffmpeg
    import torch
    from coffee_lab.evaluation import evaluate
    from coffee_lab.io import write_json
    from coffee_lab.upstream import activate_source, specification

    imageio_ffmpeg.get_ffmpeg_version()
    if manifest["upstream"]["revision"] != specification()["revision"]:
        raise ValueError("The run used a different upstream revision.")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required to replay the learned planner.")
    torch.set_float32_matmul_precision(manifest.get("float32_matmul_precision", "high"))
    activate_source()
    from common.parser import cfg_to_dataclass
    from omegaconf import OmegaConf
    from tdmpc2 import TDMPC2

    agent = TDMPC2(cfg_to_dataclass(OmegaConf.create(cfg)))
    agent.load(torch.load(checkpoint, weights_only=True, map_location="cpu"))
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    output = run / "demo_exports" / stamp
    output.mkdir(parents=True, exist_ok=False)
    print(f"Recording validation scene {seed}, checkpoint step {step}, {cfg['num_samples']} MPC samples.", flush=True)
    row, = evaluate(settings, agent, [seed], output, mode="mpc", video=True, train_step=step)
    mp4 = output / f"mpc_scene_{seed}.mp4"
    with imageio.get_reader(str(mp4), format="FFMPEG") as reader:
        frames = reader.count_frames()
        reader.get_data(frames - 1)
    if frames != row["env_steps"] + 1:
        raise RuntimeError(f"Incomplete video: expected {row['env_steps'] + 1} frames, got {frames}.")
    reproduced = (row["initial_state_sha256"] == recorded["initial_state_sha256"]
                  and row["stable_success_final"] == 1)
    write_json(output / "demo_summary.json", {
        "selection": "Recorded validation success; demonstration only, not an independent test.",
        "checkpoint_step": step, "checkpoint_sha256": digest, "num_samples": cfg["num_samples"],
        "recorded_final_xy_m": float(recorded["final_distance_xy_m"]),
        "reproduced_strict_success": reproduced, "frames": frames, "episode": row,
    })
    if not reproduced:
        raise SystemExit(f"Recorded strict success did not reproduce; diagnostic clip: {mp4.resolve()}")
    demo = output / f"coffee_push_stable_{step}_scene_{seed}.mp4"
    mp4.rename(demo)
    print(f"Video: {demo.resolve()}")
    print(f"Summary: {(output / 'demo_summary.json').resolve()}")


if __name__ == "__main__":
    main()
