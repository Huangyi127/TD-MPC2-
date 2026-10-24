"""Locate and verify an explicitly pinned, separately licensed dependency."""

import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def specification():
    return json.loads((ROOT / "upstream.json").read_text(encoding="utf-8"))


def git(*args, cwd=None):
    return subprocess.check_output(
        ["git", *args], cwd=cwd, text=True, encoding="utf-8", errors="replace"
    ).strip()


def verified_source():
    spec = specification()
    source = ROOT / spec["directory"]
    if not (source / ".git").exists():
        raise RuntimeError("Missing TD-MPC2 source. Run: python scripts/bootstrap_upstream.py")
    if git("rev-parse", "HEAD", cwd=source) != spec["revision"]:
        raise RuntimeError("TD-MPC2 revision differs from upstream.json; do not mix versions.")
    if git("status", "--porcelain", cwd=source):
        raise RuntimeError("Upstream has local modifications. Preserve and review them first.")
    if not (source / "LICENSE").is_file():
        raise RuntimeError("Upstream LICENSE is missing.")
    return source


def activate_source():
    source = verified_source()
    module_dir = str(source / "tdmpc2")
    if module_dir not in sys.path:
        sys.path.insert(0, module_dir)
    return source
