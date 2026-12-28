"""Compare Zero-shot, Full Fine-tuning, and all-linear LoRA performance.

The script reads saved ``results.json`` files and visualizes performance only:
Test Accuracy and Test Macro F1. It does not include parameter counts, memory,
runtime, or validation metrics.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]

BASELINE_COLOR = "#B8B8B8"
FULL_COLOR = "#8BC7A3"
ALL_LINEAR_COLOR = "#75A7D3"


def read_test_metrics(path: Path) -> tuple[float, float]:
    if not path.is_file():
        raise FileNotFoundError(f"Result file not found: {path}")

    with path.open(encoding="utf-8") as file:
        result = json.load(file)

    test = result.get("test")
    if not isinstance(test, dict):
        raise KeyError(f"{path} does not contain a 'test' metrics object")

    # Zero-shot uses accuracy/macro_f1. Training results use the test_ prefix.
    accuracy = test.get("test_accuracy", test.get("accuracy"))
    macro_f1 = test.get("test_macro_f1", test.get("macro_f1"))
    if accuracy is None or macro_f1 is None:
        raise KeyError(
            f"Could not find test accuracy and macro F1 in {path}"
        )
    return float(accuracy), float(macro_f1)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare Zero-shot, Full FT, and all-linear LoRA."
    )
    parser.add_argument(
        "--baseline-results",
        type=Path,
        default=(
            ROOT
            / "checkpoints2"
            / "qwen25-1.5b_zero-shot"
            / "results.json"
        ),
    )
    parser.add_argument(
        "--full-results",
        type=Path,
        default=(
            ROOT
            / "checkpoints2"
            / "qwen25-1.5b_full_lr1e-5"
            / "results.json"
        ),
    )
    parser.add_argument(
        "--all-linear-results",
        type=Path,
        default=(
            ROOT
            / "checkpoints2"
            / "all-linear_r32_a128_lr2e-5"
            / "results.json"
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "figures" / "baseline_full_all_linear_r32_a128.png",
    )
    args = parser.parse_args()

    experiment_names = [
        "Baseline",
        "Full Fine-tuning",
        "LoRA",
    ]
    colors = [BASELINE_COLOR, FULL_COLOR, ALL_LINEAR_COLOR]
    metrics = [
        read_test_metrics(args.baseline_results),
        read_test_metrics(args.full_results),
        read_test_metrics(args.all_linear_results),
    ]

    # Rows: experiments, columns: Accuracy and Macro F1.
    values = np.asarray(metrics, dtype=float)
    metric_names = ["Accuracy", "Macro F1"]
    x_positions = np.arange(len(metric_names))
    bar_width = 0.23

    fig, axis = plt.subplots(figsize=(9.2, 5.6))
    for index, (name, color) in enumerate(zip(experiment_names, colors)):
        offset = (index - 1) * bar_width
        bars = axis.bar(
            x_positions + offset,
            values[index],
            width=bar_width,
            label=name,
            color=color,
            edgecolor="white",
            linewidth=0.8,
            zorder=3,
        )
        axis.bar_label(
            bars,
            labels=[f"{value:.3f}" for value in values[index]],
            padding=4,
            fontsize=11,
            fontweight="semibold",
        )

    axis.set_ylabel("Score", fontsize=12)
    axis.set_xticks(x_positions, metric_names, fontsize=12)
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
        ncol=3,
        frameon=False,
        fontsize=11,
        borderaxespad=0.2,
    )

    fig.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(
        args.output.with_suffix(".pdf"),
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(fig)

    print(f"Saved PNG: {args.output}")
    print(f"Saved PDF: {args.output.with_suffix('.pdf')}")


if __name__ == "__main__":
    main()
