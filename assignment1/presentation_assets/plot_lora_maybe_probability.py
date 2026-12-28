#!/usr/bin/env python3
"""Plot the composition of LoRA's Maybe predictions as stacked bars."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent.parent
BASE_PATH = (
    ROOT
    / "output2/v11/lora/test_soft_voting/soft_voting_predictions_v11.json"
)
AUGMENTED_PATH = (
    ROOT
    / "output2/add_v11/lora/test_soft_voting/soft_voting_predictions_add_v11.json"
)
OUTPUT_PNG = ROOT / "presentation_assets/lora_maybe_prediction_composition.png"


def load_predictions(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        rows = json.load(handle)
    if len(rows) != 500:
        raise ValueError(f"Expected 500 test predictions in {path}, found {len(rows)}")
    return rows


def maybe_prediction_counts(rows: list[dict]) -> tuple[int, int, int]:
    maybe_rows = [row for row in rows if row["prediction"] == "maybe"]
    correct = sum(row["gold"] == "maybe" for row in maybe_rows)
    false_positive_yes = sum(row["gold"] == "yes" for row in maybe_rows)
    false_positive_no = sum(row["gold"] == "no" for row in maybe_rows)
    return correct, false_positive_yes, false_positive_no


def main() -> None:
    baseline_rows = load_predictions(BASE_PATH)
    augmented_rows = load_predictions(AUGMENTED_PATH)

    baseline = maybe_prediction_counts(baseline_rows)
    augmented = maybe_prediction_counts(augmented_rows)

    labels = ("Original", "PQA-A +50")
    correct = [baseline[0], augmented[0]]
    false_positive_yes = [baseline[1], augmented[1]]
    false_positive_no = [baseline[2], augmented[2]]
    x = [0.0, 0.72]

    fig, ax = plt.subplots(figsize=(5.8, 3.6), dpi=180)
    width = 0.38
    correct_bars = ax.bar(
        x,
        correct,
        width,
        color="#4C9C83",
        label="Correct Maybe",
    )
    false_positive_yes_bars = ax.bar(
        x,
        false_positive_yes,
        width,
        bottom=correct,
        color="#577DA8",
        label="False positive (Yes)",
    )
    false_positive_no_bars = ax.bar(
        x,
        false_positive_no,
        width,
        bottom=[
            correct_count + yes_count
            for correct_count, yes_count in zip(correct, false_positive_yes)
        ],
        color="#E5A458",
        label="False positive (No)",
    )

    ax.bar_label(correct_bars, label_type="center", color="white", fontsize=10)
    ax.bar_label(
        false_positive_yes_bars,
        labels=[f"Yes {count}" for count in false_positive_yes],
        label_type="center",
        color="white",
        fontsize=10,
    )
    ax.bar_label(
        false_positive_no_bars,
        labels=[f"No {count}" for count in false_positive_no],
        label_type="center",
        color="#222222",
        fontsize=10,
    )

    ax.set_xlabel("Training data")
    ax.set_ylabel("Number of Maybe predictions")
    ax.set_xticks(x, labels)
    ax.set_xlim(-0.38, 1.10)
    ax.set_ylim(0, 20)
    ax.set_yticks([0, 5, 10, 15, 20])
    ax.grid(axis="y", alpha=0.22)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()

    fig.savefig(OUTPUT_PNG, bbox_inches="tight")
    print(f"Saved: {OUTPUT_PNG}")

    print(
        f"Original: correct={baseline[0]}, false_positive_yes={baseline[1]}, "
        f"false_positive_no={baseline[2]}, total={sum(baseline)}"
    )
    print(
        f"PQA-A +50: correct={augmented[0]}, "
        f"false_positive_yes={augmented[1]}, "
        f"false_positive_no={augmented[2]}, total={sum(augmented)}"
    )


if __name__ == "__main__":
    main()
