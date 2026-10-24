"""Small local logs and atomic evaluation-only weight checkpoints."""

import csv
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def append_csv(path, row):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists() and path.stat().st_size > 0
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def package_versions():
    names = ["torch", "numpy", "metaworld", "mujoco", "gymnasium", "tensordict", "torchrl"]
    values = {"python": platform.python_version(), "platform": platform.platform()}
    for name in names:
        try:
            values[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            values[name] = "not-installed"
    return values


def save_weights(agent, run_dir, label, step, updates):
    path = Path(run_dir) / "checkpoints" / f"{label}.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".pt.tmp")
    agent.save(temporary)
    os.replace(temporary, path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    write_json(path.with_suffix(".json"), {
        "step": step, "updates": updates, "sha256": digest,
        "kind": "model weights for evaluation; not a full training-resume snapshot",
    })
    print(f"Checkpoint: {path}", flush=True)
    return path
