"""Download the exact official dependency; do not install or edit it automatically."""

import argparse
import subprocess

from _paths import ROOT
from coffee_lab.upstream import specification, verified_source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    spec = specification()
    destination = ROOT / spec["directory"]
    if destination.exists():
        verified_source()
        print(f"Verified existing source: {destination}")
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "clone", "--no-checkout", "--depth", "1", spec["repository"], str(destination)], check=True)
    current = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=destination, text=True).strip()
    if current != spec["revision"]:
        subprocess.run(["git", "fetch", "--depth", "1", "origin", spec["revision"]], cwd=destination, check=True)
    subprocess.run(["git", "checkout", "--detach", spec["revision"]], cwd=destination, check=True)
    verified_source()
    print(f"TD-MPC2 ready: {destination}\nRevision: {spec['revision']}")


if __name__ == "__main__":
    main()
