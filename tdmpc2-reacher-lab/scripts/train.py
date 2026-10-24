"""Train the unchanged official TD-MPC2 on Coffee Push V3 (CUDA required)."""

import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import sys

from _paths import ROOT


def main(default_config="smoke.yaml"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(ROOT / "configs" / default_config))
    parser.add_argument("--steps", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--run", help="New run directory name, e.g. first_smoke; never overwrites")
    args = parser.parse_args()

    from coffee_lab.config import agent_config, load_settings, validate
    settings = load_settings(args.config)
    for key in ("steps", "seed"):
        value = getattr(args, key)
        if value is not None:
            settings[key] = value
    validate(settings)
    os.environ.setdefault("MUJOCO_GL", settings["render_backend"])

    import torch
    from coffee_lab.environment import CoffeePushEnv
    from coffee_lab.evaluation import evaluate, summarize
    from coffee_lab.io import append_csv, package_versions, write_json
    from coffee_lab.randomness import seed_all
    from coffee_lab.training import train_loop
    from coffee_lab.upstream import activate_source, specification, git

    if not torch.cuda.is_available():
        raise RuntimeError(f"CUDA is required by official TDMPC2. Python: {sys.executable}")
    torch.set_float32_matmul_precision("high")
    actual = package_versions()
    expected = {"torch": "2.7.1", "metaworld": "3.1.1", "gymnasium": "1.1.1",
                "mujoco": "3.3.0", "tensordict": "0.8.3", "torchrl": "0.8.1"}
    mismatches = {key: actual[key] for key, version in expected.items() if actual[key].split("+")[0] != version}
    if mismatches:
        raise RuntimeError(f"Dependency versions differ: {mismatches}. Install requirements-train.txt first.")
    activate_source()
    from common.buffer import Buffer
    from tdmpc2 import TDMPC2

    run_name = args.run or f"{Path(args.config).stem}_seed{settings['seed']}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    if Path(run_name).name != run_name or run_name in {".", ".."}:
        raise ValueError("--run must be a single directory name.")
    run_dir = ROOT / "runs" / run_name
    if run_dir.exists():
        raise FileExistsError(f"Run already exists: {run_dir}; choose a new --run name.")

    seed_all(settings["seed"])
    env = CoffeePushEnv(settings, settings["seed"])
    try:
        cfg = agent_config(settings, env, run_dir)
        agent = TDMPC2(cfg)
        buffer = Buffer(cfg)
        run_dir.mkdir(parents=True)
        write_json(run_dir / "settings.json", settings)
        write_json(run_dir / "agent_config.json", vars(cfg))
        write_json(run_dir / "manifest.json", {
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "python_executable": sys.executable, "packages": actual,
            "gpu": torch.cuda.get_device_name(0), "upstream": specification(),
            "project_revision": git("rev-parse", "HEAD", cwd=ROOT),
            "project_dirty": bool(git("status", "--porcelain", cwd=ROOT)),
            "action_repeat": 1, "normalization": "raw state and original reward",
            "float32_matmul_precision": torch.get_float32_matmul_precision(),
            "checkpoint_kind": "evaluation weights, not full resume state",
        })
        print(f"Python: {sys.executable}\nGPU: {torch.cuda.get_device_name(0)}\nRun: {run_dir}", flush=True)

        def validation(controller, step):
            rows = evaluate(settings, controller,
                            range(settings["eval_seed_start"], settings["eval_seed_start"] + settings["eval_episodes"]),
                            run_dir / "validation" / f"step_{step:08d}", train_step=step)
            summary = summarize(rows)
            append_csv(run_dir / "validation.csv", {"step": step, **summary})
            print(f"Validation at {step}: {summary}", flush=True)

        result = train_loop(settings, env, agent, buffer, run_dir, validation)
        print(f"Training finished: {result}\nEvaluate: python scripts/evaluate.py --run {run_name}", flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    main()
