"""Compare target-module groups by average and best test accuracy.

For each module (36 runs each), draws two bars: the mean test accuracy over
all runs and the best test accuracy, with the best setting written under the
module name.
"""

from __future__ import annotations

import statistics

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from plot_sweep_by_learning_rate import (
    ALPHA_RATIOS,
    LEARNING_RATES,
    MODULES,
    RANKS,
    ROOT,
    format_learning_rate,
    read_summary,
)


AVERAGE_COLOR = "#B8B8B8"
BEST_COLOR = "#75A7D3"


def main() -> None:
    accuracies = read_summary()
    settings = [
        (rank, ratio, lr)
        for rank in RANKS
        for ratio in ALPHA_RATIOS
        for lr in LEARNING_RATES
    ]

    averages: list[float] = []
    bests: list[float] = []
    tick_labels: list[str] = []
    for module, module_name, _, _ in MODULES:
        values = {
            setting: accuracies[(module, setting[0], setting[1], setting[2])]
            for setting in settings
        }
        best_value = max(values.values())
        best_settings = [s for s, value in values.items() if value == best_value]
        rank, ratio, lr = best_settings[0]

        averages.append(statistics.mean(values.values()))
        bests.append(best_value)
        setting_label = f"r{rank} · {ratio}x · {format_learning_rate(lr)}"
        if len(best_settings) > 1:
            setting_label += f"\n(+{len(best_settings) - 1} ties)"
        tick_labels.append(f"{module_name}\n{setting_label}")

    x_positions = np.arange(len(MODULES))
    bar_width = 0.32

    fig, axis = plt.subplots(figsize=(9.2, 5.6))
    for offset, values, name, color in (
        (-bar_width / 2, averages, "Average (36 runs)", AVERAGE_COLOR),
        (bar_width / 2, bests, "Best", BEST_COLOR),
    ):
        bars = axis.bar(
            x_positions + offset,
            values,
            width=bar_width,
            label=name,
            color=color,
            edgecolor="white",
            linewidth=0.8,
            zorder=3,
        )
        axis.bar_label(
            bars,
            labels=[f"{value:.3f}" for value in values],
            padding=4,
            fontsize=11,
            fontweight="semibold",
        )

    axis.set_ylabel("Test accuracy", fontsize=12)
    axis.set_xticks(x_positions, tick_labels, fontsize=10)
    axis.set_ylim(0.0, 1.0)
    axis.set_yticks(np.arange(0.0, 1.01, 0.1))
    axis.grid(axis="y", color="#DDDDDD", linewidth=0.8, zorder=0)
    axis.set_axisbelow(True)

    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.spines["left"].set_color("#BBBBBB")
    axis.spines["bottom"].set_color("#BBBBBB")
    axis.tick_params(axis="y", colors="#555555")
    axis.legend(
        loc="upper right",
        bbox_to_anchor=(0.99, 0.99),
        ncol=2,
        frameon=False,
        fontsize=11,
        borderaxespad=0.2,
    )

    fig.tight_layout()
    output = ROOT / "figures2" / "sweep_module_average_vs_best.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved PNG: {output}")


if __name__ == "__main__":
    main()
