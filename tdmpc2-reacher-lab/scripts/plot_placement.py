"""Plot a REAL evaluation trajectory: XY path, speed, distance and dwell state."""

import argparse
import csv
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trajectory", type=Path)
    args = parser.parse_args()
    with args.trajectory.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows or "cup_speed_mps" not in rows[0]:
        parser.error("Use a trajectory recorded by the updated evaluator.")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    values = lambda key: [float(row[key]) for row in rows]
    steps = values("step")
    figure, axes = plt.subplots(1, 3, figsize=(14, 4))
    axes[0].plot(values("cup_x"), values("cup_y"), label="Cup")
    axes[0].scatter(float(rows[0]["cup_x"]), float(rows[0]["cup_y"]), label="Start")
    axes[0].scatter(float(rows[0]["target_x"]), float(rows[0]["target_y"]), marker="x", label="Target")
    axes[0].set(xlabel="X (m)", ylabel="Y (m)", title="Cup path", aspect="equal")
    axes[0].legend()
    axes[1].plot(steps, values("goal_distance_xy_m"), label="XY distance (m)")
    axes[1].plot(steps, values("overshoot_m"), label="Overshoot (m)")
    axes[1].set(xlabel="Control step", title="Placement error")
    axes[1].legend()
    axes[2].plot(steps, values("cup_speed_mps"), label="Cup speed (m/s)")
    axes[2].plot(steps, values("stable"), alpha=.5, label="Strict stable state (0/1)")
    axes[2].set(xlabel="Control step", title="Motion and dwell")
    axes[2].legend()
    figure.tight_layout()
    path = args.trajectory.with_suffix(".png")
    figure.savefig(path, dpi=160)
    plt.close(figure)
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
