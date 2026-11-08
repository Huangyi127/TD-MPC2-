"""Plot only saved experiment data; no synthetic success curves."""

import argparse
import csv
from pathlib import Path

from _paths import ROOT


def read_rows(path):
    with Path(path).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    args = parser.parse_args()
    run = Path(args.run)
    if not run.is_absolute():
        run = ROOT / "runs" / run
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    output = run / "figures"
    output.mkdir(parents=True, exist_ok=True)
    rows = read_rows(run / "progress.csv")
    losses = [row for row in rows if row["total_loss"]]
    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    if losses:
        axes[0].plot([int(row["step"]) for row in losses], [float(row["total_loss"]) for row in losses])
    axes[0].set(xlabel="Environment steps", ylabel="Total loss", title="Training loss")
    validation = run / "validation.csv"
    if validation.exists():
        val = read_rows(validation)
        x = [int(row["step"]) for row in val]
        for key, label in (("success_any", "Ever reached (native)"),
                           ("success_final", "Final reached (native)"),
                           ("stable_success_final", "Final stable hold (strict)")):
            if val and key in val[0]:
                axes[1].plot(x, [float(row[key]) for row in val], marker="o", label=label)
        if val:
            axes[1].legend(fontsize=8)
    axes[1].set(xlabel="Environment steps", ylabel="Final success fraction", ylim=(-0.05, 1.05), title="Validation (one training seed)")
    figure.tight_layout()
    figure.savefig(output / "learning_curve.png", dpi=160)
    plt.close(figure)
    if validation.exists() and val and "max_overshoot_m" in val[0]:
        figure, axes = plt.subplots(1, 3, figsize=(13, 4))
        for ax, key, label in zip(axes,
                ("max_overshoot_m", "goal_exits", "final_speed_mps"),
                ("Mean maximum overshoot (m)", "Mean goal exits", "Mean final cup speed (m/s)")):
            ax.plot(x, [float(row[key]) for row in val], marker="o")
            ax.set(xlabel="Environment steps", ylabel=label)
        figure.tight_layout()
        figure.savefig(output / "placement_metrics.png", dpi=160)
        plt.close(figure)
    print(f"Figure saved: {output / 'learning_curve.png'}")


if __name__ == "__main__":
    main()
