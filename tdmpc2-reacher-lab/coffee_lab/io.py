"""Small local logs and atomic evaluation-only weight checkpoints."""

import csv
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess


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


def project_provenance(root):
    """Track actual code even for an extracted source ZIP without a .git directory."""
    root = Path(root)
    paths = sorted([*root.glob("coffee_lab/*.py"), *root.glob("scripts/*.py"),
                    *root.glob("scripts/*.sh"), *root.glob("configs/*.yaml"),
                    root / "requirements-train.txt", root / "upstream.json"])
    file_hashes = {path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
                   for path in paths if path.is_file()}
    snapshot = hashlib.sha256(json.dumps(file_hashes, sort_keys=True).encode()).hexdigest()
    def query(*args):
        try:
            result = subprocess.run(["git", "-C", str(root), *args], text=True,
                                    capture_output=True, check=False)
            return result.stdout.strip() if result.returncode == 0 else None
        except OSError:
            return None
    revision = query("rev-parse", "HEAD")
    status = query("status", "--porcelain") if revision else None
    return {"project_revision": revision, "project_dirty": bool(status) if status is not None else None,
            "code_sha256": snapshot, "code_files_sha256": file_hashes}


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
