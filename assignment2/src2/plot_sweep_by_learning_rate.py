"""Plot the 144-run LoRA sweep as one figure per learning rate.

x axis : rank / alpha-ratio combination (9 points)
y axis : test accuracy
lines  : target-module group (all-linear, MLP, attention, Q/V)

All four figures share the same y range so they can be compared side by side.
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
SUMMARY = ROOT / "checkpoints2/sweep_summary_fold0_seed42.csv"

LEARNING_RATES = (5e-6, 1e-5, 2e-5, 1e-4)
RANKS = (16, 32, 64)
ALPHA_RATIOS = (1, 2, 4)

# (key in summary, legend label, color, marker)
MODULES = (
    ("all-linear", "All-linear", "#2F6DB5", "o"),
    ("mlp", "MLP", "#3E9E6A", "s"),
    ("attention", "Attention", "#D9822B", "^"),
    ("q-v", "Q·V", "#B03A6E", "D"),
)


def format_learning_rate(value: float) -> str:
    return f"{value:.0e}".replace("e-0", "e-").replace("e+0", "e+")


def read_summary() -> dict[tuple[str, int, int, float], float]:
    if not SUMMARY.is_file():
        raise FileNotFoundError(f"Sweep summary not found: {SUMMARY}")

    accuracies = {}
    with SUMMARY.open(encoding="utf-8") as file:
        for row in csv.DictReader(file):
            if row["status"] != "done":
                raise ValueError(f"Unfinished run in summary: {row['output_dir']}")
            key = (
                row["module_group"],
                int(row["rank"]),
                int(row["alpha_ratio"]),
                float(row["learning_rate"]),
            )
            accuracies[key] = float(row["test_accuracy"])

    expected = len(MODULES) * len(RANKS) * len(ALPHA_RATIOS) * len(LEARNING_RATES)
    if len(accuracies) != expected:
        raise ValueError(f"Expected {expected} runs, found {len(accuracies)}")
    return accuracies


def plot_learning_rate(
    accuracies: dict[tuple[str, int, int, float], float],
    learning_rate: float,
    y_limits: tuple[float, float],
) -> Path:
    combinations = [(rank, ratio) for rank in RANKS for ratio in ALPHA_RATIOS]
    positions = list(range(len(combinations)))
    labels = [f"{ratio}x" for _, ratio in combinations]

    fig, axis = plt.subplots(figsize=(9.2, 5.0))
    for module, name, color, marker in MODULES:
        values = [
            accuracies[(module, rank, ratio, learning_rate)]
            for rank, ratio in combinations
        ]
        axis.plot(
            positions,
            values,
            color=color,
            marker=marker,
            markersize=7,
            linewidth=2.0,
            label=name,
            zorder=3,
        )

    # Label only the best run in this figure.
    best_module, best_name, best_color, _ = max(
        MODULES,
        key=lambda item: max(
            accuracies[(item[0], rank, ratio, learning_rate)]
            for rank, ratio in combinations
        ),
    )
    best_index, best_value = max(
        enumerate(
            accuracies[(best_module, rank, ratio, learning_rate)]
            for rank, ratio in combinations
        ),
        key=lambda item: item[1],
    )
    axis.annotate(
        f"{best_value:.3f}",
        (best_index, best_value),
        xytext=(0, 10),
        textcoords="offset points",
        ha="center",
        fontsize=10,
        fontweight="bold",
        color="#333333",
    )

    # Separate the three rank groups.
    for boundary in (2.5, 5.5):
        axis.axvline(boundary, color="#DDDDDD", linewidth=0.8, zorder=0)

    # Two-level x axis: alpha ratio on the ticks, rank centred under each group.
    axis.set_xticks(positions, labels, fontsize=10)
    group_size = len(ALPHA_RATIOS)
    for index, rank in enumerate(RANKS):
        center = index * group_size + (group_size - 1) / 2
        axis.text(
            center,
            -0.11,
            f"r = {rank}",
            transform=axis.get_xaxis_transform(),
            ha="center",
            va="top",
            fontsize=11,
            fontweight="bold",
        )
    axis.set_xlabel("α/r ratio  ·  LoRA rank", fontsize=11, labelpad=26)
    axis.set_ylabel("Test accuracy", fontsize=12)
    axis.set_ylim(*y_limits)
    axis.grid(axis="y", color="#DDDDDD", linewidth=0.8, zorder=0)
    axis.set_axisbelow(True)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.spines["left"].set_color("#BBBBBB")
    # Module legend, headed by the learning rate, in the empty lower-right corner.
    axis.legend(
        title=f"Learning rate = {format_learning_rate(learning_rate)}",
        title_fontproperties={"size": 11, "weight": "bold"},
        loc="lower right",
        ncol=2,
        frameon=True,
        facecolor="white",
        edgecolor="#DDDDDD",
        framealpha=1.0,
        fontsize=10,
    )

    fig.tight_layout()
    output = (
        ROOT / "figures2" / f"sweep_lr{format_learning_rate(learning_rate)}_by_module.png"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return output


def main() -> None:
    accuracies = read_summary()

    # Same y range for every figure so the four learning rates are comparable.
    low, high = min(accuracies.values()), max(accuracies.values())
    y_limits = (low - 0.02, high + 0.01)

    for learning_rate in LEARNING_RATES:
        output = plot_learning_rate(accuracies, learning_rate, y_limits)
        print(f"Saved PNG: {output}")


if __name__ == "__main__":
    main()
