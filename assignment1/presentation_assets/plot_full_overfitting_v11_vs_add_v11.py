#!/usr/bin/env python3
"""Plot normalized train/validation loss trends for v11 and add_v11 Full."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent.parent
OUTPUT_PNG = ROOT / "presentation_assets/full_overfitting_v11_vs_add_v11.png"
EXPERIMENTS = {
    "original": ROOT / "output2/v11/full_finetuning/runs",
    "PQA-A +50": ROOT / "output2/add_v11/full_finetuning/runs",
}


def mean_losses(run_root: Path, suffix: str) -> tuple[list[int], list[float], list[float], list[int]]:
    per_epoch: dict[int, list[tuple[float, float]]] = {}
    pattern = f"*/epoch_metrics_{suffix}.csv"
    for path in sorted(run_root.glob(pattern)):
        with path.open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                epoch = int(row["epoch"])
                per_epoch.setdefault(epoch, []).append(
                    (float(row["train_loss"]), float(row["validation_loss"]))
                )

    if not per_epoch:
        raise FileNotFoundError(f"No epoch loss logs found under {run_root}")

    epochs = sorted(per_epoch)
    train = [float(np.mean([pair[0] for pair in per_epoch[e]])) for e in epochs]
    validation = [float(np.mean([pair[1] for pair in per_epoch[e]])) for e in epochs]
    seed_counts = [len(per_epoch[e]) for e in epochs]
    return epochs, train, validation, seed_counts


def normalized(values: list[float]) -> list[float]:
    return [value / values[0] * 100 for value in values]


def main() -> None:
    # Show relative trajectories (each curve starts at 1.0) so train and
    # validation trends remain legible despite their different raw scales.
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.7), dpi=220, sharey=True)
    colors = {"Train loss": "#5797D1", "Validation loss": "#E64B3C"}
    fig.patch.set_facecolor("white")

    for ax, (name, run_root) in zip(axes, EXPERIMENTS.items()):
        suffix = "v11" if name == "original" else "add_v11"
        epochs, train, validation, seed_counts = mean_losses(run_root, suffix)
        train_index = [value / train[0] for value in train]
        validation_index = [value / validation[0] for value in validation]

        ax.set_facecolor("#FBFCFD")

        ax.plot(
            epochs, train_index, marker="o", linewidth=2.8, markersize=6,
            color=colors["Train loss"], label="Train loss",
        )
        ax.plot(
            epochs, validation_index, marker="o", linewidth=2.8, markersize=6,
            color=colors["Validation loss"], label="Validation loss",
        )
        ax.axhline(1.0, color="#9AA3AD", linewidth=1.0, linestyle="--", alpha=0.7)
        ax.set_title(name, fontsize=13, fontweight="bold", pad=8)
        ax.set_xlabel("Epoch", fontsize=11)
        ax.set_xticks(epochs)
        ax.set_xlim(min(epochs) - 0.1, max(epochs) + 0.1)
        ax.set_ylim(0, 1.55)
        ax.set_yticks([0, 0.5, 1.0, 1.5])
        ax.grid(axis="y", color="#DDE3E8", linewidth=0.8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#343A40")
        ax.spines["bottom"].set_color("#343A40")
        ax.tick_params(colors="#343A40", labelsize=9)

    axes[0].set_ylabel("Relative loss", fontsize=11)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="upper center", ncol=2,
               bbox_to_anchor=(0.5, 0.99), fontsize=9, handlelength=2.2)
    fig.subplots_adjust(left=0.10, right=0.99, bottom=0.17, top=0.82, wspace=0.08)
    fig.savefig(OUTPUT_PNG, bbox_inches="tight")
    print(f"Saved: {OUTPUT_PNG}")


if __name__ == "__main__":
    main()
