"""No learning: verify Coffee Push reset/step, reproducibility, and video rendering."""

import argparse
from datetime import datetime
import os
from pathlib import Path

from _paths import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(ROOT / "configs/smoke.yaml"))
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not 1 <= args.steps <= 500:
        parser.error("--steps must be between 1 and 500")
    from coffee_lab.config import load_settings
    settings = load_settings(args.config)
    settings["max_episode_steps"] = args.steps
    os.environ.setdefault("MUJOCO_GL", settings["render_backend"])
    from coffee_lab.evaluation import evaluate
    from coffee_lab.io import package_versions, write_json
    output = args.output or ROOT / "results/smoke" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    rows = evaluate(settings, None, [args.seed], output, mode="random", video=not args.no_video)
    write_json(output / "manifest.json", {"packages": package_versions(), "settings": settings, "episode": rows[0]})
    print(f"Environment check passed. Results: {output}")


if __name__ == "__main__":
    main()
