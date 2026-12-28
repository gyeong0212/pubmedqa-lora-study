"""Plot test accuracy against the share of trainable parameters.

x axis : trainable parameters as % of all parameters (log scale)
y axis : test accuracy
points : all 144 sweep runs, colored by target-module group
line   : full fine-tuning (100% trainable) as the reference

Runs with the same module and rank have the same parameter count, so their
12 points (4 learning rates x 3 alpha ratios) are spread slightly sideways.
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

from plot_sweep_by_learning_rate import (
    ALPHA_RATIOS,
    LEARNING_RATES,
    MODULES,
    RANKS,
    ROOT,
    read_summary,
)


FULL_FINETUNE_RESULTS = ROOT / "checkpoints2/qwen25-1.5b_full_lr1e-5/results.json"

# Qwen2.5-1.5B: 28 blocks, hidden 1536, MLP 8960, key/value width 256 (GQA).
NUM_LAYERS = 28
BASE_PARAMETERS = 1_543_714_304
LAYER_SHAPES = {
    "q_proj": (1536, 1536),
    "k_proj": (1536, 256),
    "v_proj": (1536, 256),
    "o_proj": (1536, 1536),
    "gate_proj": (1536, 8960),
    "up_proj": (1536, 8960),
    "down_proj": (8960, 1536),
}
MODULE_TARGETS = {
    "all-linear": tuple(LAYER_SHAPES),
    "mlp": ("gate_proj", "up_proj", "down_proj"),
    "attention": ("q_proj", "k_proj", "v_proj", "o_proj"),
    "q-v": ("q_proj", "v_proj"),
}


X_TICKS = (0.1, 0.2, 0.5, 1, 2, 5)


def trainable_percent(module: str, rank: int) -> float:
    # LoRA adds A (r x in) and B (out x r) to every targeted layer.
    per_layer = sum(
        rank * (LAYER_SHAPES[name][0] + LAYER_SHAPES[name][1])
        for name in MODULE_TARGETS[module]
    )
    trainable = per_layer * NUM_LAYERS
    return 100 * trainable / (BASE_PARAMETERS + trainable)


def read_full_finetune_accuracy() -> float:
    if not FULL_FINETUNE_RESULTS.is_file():
        raise FileNotFoundError(f"Result file not found: {FULL_FINETUNE_RESULTS}")
    result = json.loads(FULL_FINETUNE_RESULTS.read_text(encoding="utf-8"))
    return float(result["test"]["test_accuracy"])


def main() -> None:
    accuracies = read_summary()
    full_accuracy = read_full_finetune_accuracy()

    settings = [(ratio, lr) for ratio in ALPHA_RATIOS for lr in LEARNING_RATES]
    # Multiplicative sideways spread, since the x axis is logarithmic.
    spreads = [
        1 + 0.06 * (index - (len(settings) - 1) / 2) / len(settings)
        for index in range(len(settings))
    ]

    fig, axis = plt.subplots(figsize=(9.2, 5.6))
    for module, name, color, marker in MODULES:
        xs, ys = [], []
        for rank in RANKS:
            percent = trainable_percent(module, rank)
            for (ratio, lr), spread in zip(settings, spreads):
                xs.append(percent * spread)
                ys.append(accuracies[(module, rank, ratio, lr)])
        axis.scatter(
            xs,
            ys,
            color=color,
            marker=marker,
            s=36,
            alpha=0.8,
            edgecolors="white",
            linewidths=0.6,
            label=name,
            zorder=3,
        )

    axis.axhline(
        full_accuracy,
        color="#555555",
        linestyle="--",
        linewidth=1.4,
        zorder=2,
    )
    axis.text(
        0.99,
        full_accuracy,
        f"Full fine-tuning (100%) = {full_accuracy:.3f}",
        transform=axis.get_yaxis_transform(),
        ha="right",
        va="bottom",
        fontsize=10,
        color="#555555",
    )

    axis.set_xscale("log")
    axis.set_xticks(X_TICKS)
    axis.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}%"))
    axis.xaxis.set_minor_formatter(FuncFormatter(lambda value, _: ""))
    axis.set_xlim(0.1, 6)
    axis.set_xlabel("Trainable parameters (% of total, log scale)", fontsize=12)
    axis.set_ylabel("Test accuracy", fontsize=12)
    axis.grid(color="#DDDDDD", linewidth=0.8, zorder=0)
    axis.set_axisbelow(True)

    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.spines["left"].set_color("#BBBBBB")
    axis.spines["bottom"].set_color("#BBBBBB")
    axis.tick_params(colors="#555555")
    axis.legend(
        loc="lower right",
        ncol=2,
        frameon=True,
        facecolor="white",
        edgecolor="#DDDDDD",
        framealpha=1.0,
        fontsize=10,
    )

    fig.tight_layout()
    output = ROOT / "figures2" / "sweep_parameter_efficiency.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved PNG: {output}")


if __name__ == "__main__":
    main()
