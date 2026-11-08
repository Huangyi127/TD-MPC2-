"""Evaluate a saved run on paired test scenes and optionally export video."""

import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path

from _paths import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, help="Run name printed by train.py, or an absolute run path")
    parser.add_argument("--checkpoint", help="Defaults to checkpoints/final.pt inside the run")
    parser.add_argument("--best", action="store_true", help="Use weights selected by validation stability metrics")
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--seed-start", type=int, default=1001)
    parser.add_argument("--modes", nargs="+", choices=["mpc", "policy", "random"], default=["mpc", "policy", "random"])
    parser.add_argument("--video", action="store_true", help="Record all requested episodes; use a small --episodes")
    parser.add_argument("--latency", action="store_true", help="Warm up and measure synchronized inference latency")
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be positive")
    if args.best and args.checkpoint:
        parser.error("Use either --best or --checkpoint")
    if len(set(args.modes)) != len(args.modes):
        parser.error("Do not repeat a mode")
    run_dir = Path(args.run)
    if not run_dir.is_absolute():
        run_dir = ROOT / "runs" / run_dir
    settings = json.loads((run_dir / "settings.json").read_text(encoding="utf-8"))
    os.environ.setdefault("MUJOCO_GL", settings["render_backend"])

    import numpy as np
    import torch
    from coffee_lab.evaluation import evaluate, summarize
    from coffee_lab.io import package_versions, write_json
    from coffee_lab.upstream import activate_source, specification

    agent = None
    torch.set_float32_matmul_precision("high")
    label = "best.pt" if args.best else "final.pt"
    checkpoint = Path(args.checkpoint).resolve() if args.checkpoint else run_dir / "checkpoints" / label
    digest = None
    if any(mode != "random" for mode in args.modes):
        if not torch.cuda.is_available():
            raise RuntimeError("Learned TD-MPC2 evaluation requires CUDA; random-only checks do not.")
        activate_source()
        manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
        if manifest["upstream"]["revision"] != specification()["revision"]:
            raise RuntimeError("Checkpoint source version differs from this project.")
        from common.parser import cfg_to_dataclass
        from omegaconf import OmegaConf
        from tdmpc2 import TDMPC2
        cfg_dict = json.loads((run_dir / "agent_config.json").read_text(encoding="utf-8"))
        cfg = cfg_to_dataclass(OmegaConf.create(cfg_dict))
        agent = TDMPC2(cfg)
        digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        sidecar = checkpoint.with_suffix(".json")
        if sidecar.exists() and json.loads(sidecar.read_text(encoding="utf-8"))["sha256"] != digest:
            raise RuntimeError("Checkpoint SHA256 does not match its metadata.")
        agent.load(checkpoint)

    output = run_dir / "evaluation" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    seeds = list(range(args.seed_start, args.seed_start + args.episodes))
    summaries, reference_scenes, reference_states = {}, None, None
    for mode in args.modes:
        rows = evaluate(settings, agent, seeds, output / mode, mode=mode,
                        video=args.video, measure_latency=args.latency)
        scenes = [[row[key] for key in sorted(row) if key.startswith("initial_") and not key.endswith("sha256")] for row in rows]
        states = [row["initial_state_sha256"] for row in rows]
        if reference_scenes is None:
            reference_scenes = scenes
            reference_states = states
        elif states != reference_states or not np.allclose(reference_scenes, scenes, rtol=0, atol=1e-8):
            raise RuntimeError("Initial scenes differ between methods; results are not paired.")
        summaries[mode] = summarize(rows)
    write_json(output / "summary.json", summaries)
    write_json(output / "manifest.json", {
        "settings": settings, "packages": package_versions(), "scene_seeds": seeds,
        "checkpoint": str(checkpoint) if digest else None, "checkpoint_sha256": digest,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU random controller",
        "latency_measured": args.latency,
    })
    print(json.dumps(summaries, indent=2))
    print(f"Results: {output}")


if __name__ == "__main__":
    main()
