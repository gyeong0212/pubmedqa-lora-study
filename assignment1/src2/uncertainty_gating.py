"""Validation-selected uncertainty gating for existing PubMedQA ensembles.

The threshold is selected exclusively on validation predictions. Test labels are
used only once, after selection, to report the fixed rule's final metrics.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from statistics import fmean
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_ROOT / "output2" / "uncertainty_gating"
LABELS = ("yes", "no", "maybe")
THRESHOLDS = tuple(index / 100 for index in range(101))
EXPERIMENTS = (
    ("v11", "lora", "lora", "1e-5", "v11"),
    ("v11", "full", "full_finetuning", "2e-5", "v11"),
    ("add_v11", "lora", "lora", "1e-5", "add_v11"),
    ("add_v11", "full", "full_finetuning", "2e-5", "add_v11"),
)


def read_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def calculate_metrics(gold: list[str], predicted: list[str]) -> dict[str, Any]:
    confusion = [[0] * len(LABELS) for _ in LABELS]
    for answer, prediction in zip(gold, predicted):
        confusion[LABELS.index(answer)][LABELS.index(prediction)] += 1
    per_class = {}
    for index, label in enumerate(LABELS):
        true_positive = confusion[index][index]
        support = sum(confusion[index])
        predicted_count = sum(row[index] for row in confusion)
        precision = true_positive / predicted_count if predicted_count else 0.0
        recall = true_positive / support if support else 0.0
        f1 = (
            2 * true_positive / (support + predicted_count)
            if support + predicted_count
            else 0.0
        )
        per_class[label] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
            "predicted_count": predicted_count,
        }
    accuracy = sum(confusion[i][i] for i in range(len(LABELS))) / len(gold)
    macro_f1 = fmean(per_class[label]["f1"] for label in LABELS)
    minimum_class_f1 = min(per_class[label]["f1"] for label in LABELS)
    balanced_accuracy = fmean(per_class[label]["recall"] for label in LABELS)
    selection_score = 0.4 * accuracy + 0.4 * macro_f1 + 0.2 * minimum_class_f1
    return {
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "weighted_f1": sum(
            per_class[label]["f1"] * per_class[label]["support"] for label in LABELS
        ) / len(gold),
        "minimum_class_f1": minimum_class_f1,
        "balanced_accuracy": balanced_accuracy,
        "selection_score": selection_score,
        "per_class": per_class,
        "confusion_matrix_labels": list(LABELS),
        "confusion_matrix": confusion,
        "num_samples": len(gold),
    }


def gated_prediction(row: dict[str, Any], threshold: float) -> str:
    probabilities = row["mean_class_probabilities"]
    yes_probability = float(probabilities["yes"])
    no_probability = float(probabilities["no"])
    denominator = yes_probability + no_probability
    conditional_gap = (
        abs(yes_probability - no_probability) / denominator if denominator else 0.0
    )
    if conditional_gap <= threshold:
        return "maybe"
    return "yes" if yes_probability >= no_probability else "no"


def evaluate(rows: list[dict[str, Any]], threshold: float) -> tuple[list[str], dict[str, Any]]:
    predictions = [gated_prediction(row, threshold) for row in rows]
    metrics = calculate_metrics([row["gold"] for row in rows], predictions)
    return predictions, metrics


def select_threshold(validation_rows: list[dict[str, Any]]) -> dict[str, Any]:
    candidates = []
    for threshold in THRESHOLDS:
        _, metrics = evaluate(validation_rows, threshold)
        candidates.append({"threshold": threshold, "metrics": metrics})
    selected = max(
        candidates,
        key=lambda row: (
            row["metrics"]["selection_score"],
            row["metrics"]["macro_f1"],
            row["metrics"]["accuracy"],
            -row["threshold"],
        ),
    )
    return {"selected": selected, "candidates": candidates}


def run_experiment(version: str, method: str, directory: str, lr: str, suffix: str):
    method_root = PROJECT_ROOT / "output2" / version / directory
    validation_path = (
        method_root
        / "validation_summary"
        / f"validation_soft_voting_lr{lr}_ls0p02_{suffix}.json"
    )
    test_path = method_root / "test_soft_voting" / f"soft_voting_predictions_{suffix}.json"
    validation_artifact = read_json(validation_path)
    validation_rows = validation_artifact["predictions"]
    test_rows = read_json(test_path)
    selection = select_threshold(validation_rows)
    threshold = selection["selected"]["threshold"]
    test_predictions, test_metrics = evaluate(test_rows, threshold)
    prediction_rows = [
        {
            "pmid": row["pmid"],
            "gold": row["gold"],
            "prediction": prediction,
            "conditional_yes_no_gap": (
                abs(
                    row["mean_class_probabilities"]["yes"]
                    - row["mean_class_probabilities"]["no"]
                )
                / (
                    row["mean_class_probabilities"]["yes"]
                    + row["mean_class_probabilities"]["no"]
                )
            ),
            "mean_class_probabilities": row["mean_class_probabilities"],
        }
        for row, prediction in zip(test_rows, test_predictions)
    ]
    name = f"{version}_{method}"
    write_json(OUTPUT_DIR / f"{name}_test_predictions.json", prediction_rows)
    return {
        "version": version,
        "method": method,
        "rule": (
            "predict maybe when abs(p_yes-p_no)/(p_yes+p_no) <= threshold; "
            "otherwise predict argmax over yes/no"
        ),
        "selection_data": "validation only",
        "threshold_grid": {"minimum": 0.0, "maximum": 1.0, "step": 0.01},
        "selected_threshold": threshold,
        "validation_metrics": selection["selected"]["metrics"],
        "ungated_test_metrics": read_json(
            method_root / "test_soft_voting" / f"soft_voting_metrics_{suffix}.json"
        )["metrics"],
        "gated_test_metrics": test_metrics,
        "validation_candidates": selection["candidates"],
    }


def main() -> None:
    results = [run_experiment(*experiment) for experiment in EXPERIMENTS]
    output = {
        "method": "validation-selected conditional yes/no uncertainty gating",
        "test_labels_used_for_selection": False,
        "results": results,
    }
    write_json(OUTPUT_DIR / "uncertainty_gating_results.json", output)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with (OUTPUT_DIR / "uncertainty_gating_summary.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        fields = [
            "version", "method", "selected_threshold",
            "validation_selection_score", "test_accuracy_before", "test_accuracy_after",
            "test_macro_f1_before", "test_macro_f1_after", "test_maybe_f1_before",
            "test_maybe_f1_after", "test_selection_score_before",
            "test_selection_score_after",
        ]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in results:
            before = row["ungated_test_metrics"]
            after = row["gated_test_metrics"]
            writer.writerow({
                "version": row["version"],
                "method": row["method"],
                "selected_threshold": row["selected_threshold"],
                "validation_selection_score": row["validation_metrics"]["selection_score"],
                "test_accuracy_before": before["accuracy"],
                "test_accuracy_after": after["accuracy"],
                "test_macro_f1_before": before["macro_f1"],
                "test_macro_f1_after": after["macro_f1"],
                "test_maybe_f1_before": before["per_class"]["maybe"]["f1"],
                "test_maybe_f1_after": after["per_class"]["maybe"]["f1"],
                "test_selection_score_before": before["selection_score"],
                "test_selection_score_after": after["selection_score"],
            })


if __name__ == "__main__":
    main()
