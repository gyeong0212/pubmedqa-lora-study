"""Generate immutable v1-v2 metric, loss-curve, and overfitting comparisons."""

from __future__ import annotations

import csv
import io
import statistics
from pathlib import Path
from typing import Any

from config_v2 import (
    LABELS,
    LEARNING_RATES,
    OUTPUT_ROOT,
    SEEDS,
    V1_OUTPUT_ROOT,
    learning_rate_name,
)
from data_v2 import read_json, write_json_new, write_json_once_or_validate


METHOD_FOLDERS = {"lora": "lora", "full": "full_finetuning"}


def _weighted_f1(metrics: dict[str, Any]) -> float:
    if "weighted_f1" in metrics:
        return float(metrics["weighted_f1"])
    total = sum(metrics["per_class"][label]["support"] for label in LABELS)
    return sum(
        metrics["per_class"][label]["f1"] * metrics["per_class"][label]["support"]
        for label in LABELS
    ) / total


def _compact_metrics(metrics: dict[str, Any]) -> dict[str, Any]:
    return {
        "accuracy": metrics["accuracy"],
        "macro_f1": metrics["macro_f1"],
        "weighted_f1": _weighted_f1(metrics),
        "per_class_f1": {
            label: metrics["per_class"][label]["f1"] for label in LABELS
        },
    }


def _run_summary(root: Path, folder: str, version: str, seed: int, lr: float):
    name = f"{version}_seed{seed}_lr{learning_rate_name(lr)}"
    return read_json(root / folder / "runs" / name / f"training_summary_{version}.json")


def _v1_train_losses(root: Path, folder: str, seed: int, lr: float) -> dict[int, float]:
    name = f"v1_seed{seed}_lr{learning_rate_name(lr)}"
    rows = read_json(root / folder / "runs" / name / "trainer_log_history_v1.json")
    return {
        int(round(float(row["epoch"]))): float(row["loss"])
        for row in rows if "loss" in row and "eval_loss" not in row
    }


def _curve(version: str, method: str, seed: int, lr: float) -> dict[str, Any]:
    root = V1_OUTPUT_ROOT if version == "v1" else OUTPUT_ROOT
    folder = METHOD_FOLDERS[method]
    summary = _run_summary(root, folder, version, seed, lr)
    if version == "v1":
        train_losses = _v1_train_losses(root, folder, seed, lr)
        epochs = [{
            "epoch": row["epoch"],
            "train_loss": train_losses.get(row["epoch"]),
            "validation_loss": row["eval_loss"],
            "validation_minus_train_loss": (
                row["eval_loss"] - train_losses[row["epoch"]]
                if row["epoch"] in train_losses else None
            ),
        } for row in summary["epoch_metrics"]]
        max_gpu = summary.get("peak_gpu_allocated_gb")
    else:
        epochs = [{
            "epoch": row["epoch"],
            "train_loss": row["train_loss"],
            "validation_loss": row["validation_loss"],
            "validation_minus_train_loss": row["validation_loss"] - row["train_loss"],
        } for row in summary["epoch_metrics"]]
        max_gpu = summary.get("maximum_gpu_allocated_gb")
    losses = [row["validation_loss"] for row in epochs]
    return {
        "seed": seed,
        "learning_rate": lr,
        "selected_epoch": summary["checkpoint_selection"]["selected_epoch"],
        "epochs": epochs,
        "minimum_validation_loss": min(losses),
        "final_minus_minimum_validation_loss": losses[-1] - min(losses),
        "training_wall_seconds": summary["timing"]["total_wall_seconds"],
        "maximum_gpu_allocated_gb": max_gpu,
    }


def _write_text_once(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_text(encoding="utf-8") != value:
            raise RuntimeError(f"Existing comparison differs; refusing to overwrite: {path}")
        return
    with path.open("x", encoding="utf-8", newline="") as handle:
        handle.write(value)


def generate_v1_v2_comparison(resume: bool = False) -> dict[str, Any]:
    v1_final_path = V1_OUTPUT_ROOT / "comparison" / "final_test_comparison_v1.json"
    v2_final_path = OUTPUT_ROOT / "comparison" / "final_test_comparison_v2.json"
    if not v1_final_path.is_file() or not v2_final_path.is_file():
        raise FileNotFoundError("Both v1 and v2 final test comparison files are required.")
    finals = {
        "v1": read_json(v1_final_path)["results"],
        "v2": read_json(v2_final_path)["results"],
    }
    comparison: dict[str, Any] = {
        "versions": ["v1", "v2"],
        "requested_primary_training_change": "label_smoothing=0.05 in v2",
        "loss_comparability_note": (
            "The existing v1 code supervised only the answer token. The v2 request explicitly "
            "supervises the answer plus response-termination tokens, so absolute v1/v2 loss "
            "levels are not strictly like-for-like; within-version epoch loss growth remains valid."
        ),
        "methods": {},
    }
    csv_rows = []
    for method, folder in METHOD_FOLDERS.items():
        method_result: dict[str, Any] = {"versions": {}}
        for version in ("v1", "v2"):
            final = finals[version][method]
            lr = float(final["selected_learning_rate"])
            individuals = {
                str(seed): _compact_metrics(final["individual"][str(seed)]["metrics"])
                for seed in SEEDS
            }
            voting = _compact_metrics(final["soft_voting"]["metrics"])
            curves = [_curve(version, method, seed, lr) for seed in SEEDS]
            curves_by_lr = {
                learning_rate_name(candidate_lr): [
                    _curve(version, method, seed, candidate_lr) for seed in SEEDS
                ]
                for candidate_lr in LEARNING_RATES
            }
            method_result["versions"][version] = {
                "selected_learning_rate": lr,
                "individual_test": individuals,
                "soft_voting_test": voting,
                "test_seed_stability": {
                    "accuracy_mean": statistics.fmean(row["accuracy"] for row in individuals.values()),
                    "accuracy_sample_std": statistics.stdev(row["accuracy"] for row in individuals.values()),
                    "macro_f1_mean": statistics.fmean(row["macro_f1"] for row in individuals.values()),
                    "macro_f1_sample_std": statistics.stdev(row["macro_f1"] for row in individuals.values()),
                },
                "selected_lr_loss_curves": curves,
                "loss_curves_by_learning_rate": curves_by_lr,
                "mean_final_minus_minimum_validation_loss": statistics.fmean(
                    row["final_minus_minimum_validation_loss"] for row in curves
                ),
                "mean_training_wall_seconds": statistics.fmean(
                    row["training_wall_seconds"] for row in curves
                ),
                "mean_maximum_gpu_allocated_gb": statistics.fmean(
                    row["maximum_gpu_allocated_gb"] for row in curves
                    if row["maximum_gpu_allocated_gb"] is not None
                ),
            }
            for seed in SEEDS:
                row = individuals[str(seed)]
                csv_rows.append({
                    "version": version, "method": method, "scope": "individual",
                    "seed": seed, "selected_learning_rate": lr,
                    "accuracy": row["accuracy"], "macro_f1": row["macro_f1"],
                    "weighted_f1": row["weighted_f1"],
                    **{f"{label}_f1": row["per_class_f1"][label] for label in LABELS},
                })
            csv_rows.append({
                "version": version, "method": method, "scope": "soft_voting",
                "seed": "42+43+44", "selected_learning_rate": lr,
                "accuracy": voting["accuracy"], "macro_f1": voting["macro_f1"],
                "weighted_f1": voting["weighted_f1"],
                **{f"{label}_f1": voting["per_class_f1"][label] for label in LABELS},
            })
        v1 = method_result["versions"]["v1"]
        v2 = method_result["versions"]["v2"]
        method_result["v2_minus_v1_soft_voting"] = {
            key: v2["soft_voting_test"][key] - v1["soft_voting_test"][key]
            for key in ("accuracy", "macro_f1", "weighted_f1")
        }
        method_result["v2_minus_v1_soft_voting"]["per_class_f1"] = {
            label: v2["soft_voting_test"]["per_class_f1"][label]
            - v1["soft_voting_test"]["per_class_f1"][label]
            for label in LABELS
        }
        method_result["validation_loss_spike_reduced"] = (
            v2["mean_final_minus_minimum_validation_loss"]
            < v1["mean_final_minus_minimum_validation_loss"]
        )
        method_result["accuracy_maintained_or_improved"] = (
            v2["soft_voting_test"]["accuracy"] >= v1["soft_voting_test"]["accuracy"]
        )
        method_result["macro_f1_maintained_or_improved"] = (
            v2["soft_voting_test"]["macro_f1"] >= v1["soft_voting_test"]["macro_f1"]
        )
        method_result["maybe_f1_improved"] = (
            v2["soft_voting_test"]["per_class_f1"]["maybe"]
            > v1["soft_voting_test"]["per_class_f1"]["maybe"]
        )
        method_result["overfitting_overconfidence_proxy_reduced"] = method_result[
            "validation_loss_spike_reduced"
        ]
        method_result["validation_loss_spike_by_same_learning_rate"] = {}
        for lr in LEARNING_RATES:
            name = learning_rate_name(lr)
            v1_rise = statistics.fmean(
                row["final_minus_minimum_validation_loss"]
                for row in v1["loss_curves_by_learning_rate"][name]
            )
            v2_rise = statistics.fmean(
                row["final_minus_minimum_validation_loss"]
                for row in v2["loss_curves_by_learning_rate"][name]
            )
            method_result["validation_loss_spike_by_same_learning_rate"][name] = {
                "v1_mean_final_minus_minimum": v1_rise,
                "v2_mean_final_minus_minimum": v2_rise,
                "v2_minus_v1": v2_rise - v1_rise,
                "reduced": v2_rise < v1_rise,
            }
        comparison["methods"][method] = method_result

    lora_std = comparison["methods"]["lora"]["versions"]["v2"]["test_seed_stability"]
    full_std = comparison["methods"]["full"]["versions"]["v2"]["test_seed_stability"]
    comparison["v2_more_seed_stable_method"] = (
        "lora" if lora_std["macro_f1_sample_std"] < full_std["macro_f1_sample_std"] else "full"
    )
    comparison_dir = OUTPUT_ROOT / "comparison"
    write_json_once_or_validate(comparison_dir / "v1_vs_v2_metrics.json", comparison)

    buffer = io.StringIO()
    fieldnames = [
        "version", "method", "scope", "seed", "selected_learning_rate",
        "accuracy", "macro_f1", "weighted_f1", "yes_f1", "no_f1", "maybe_f1",
    ]
    writer = csv.DictWriter(buffer, fieldnames=fieldnames, lineterminator="\n")
    writer.writeheader()
    writer.writerows(csv_rows)
    _write_text_once(comparison_dir / "v1_vs_v2_metrics.csv", buffer.getvalue())

    lines = ["v1 vs v2 (label smoothing 0.05) comparison", ""]
    for method in ("lora", "full"):
        row = comparison["methods"][method]
        delta = row["v2_minus_v1_soft_voting"]
        lines.extend([
            f"[{method}]",
            f"Soft-voting Accuracy change: {delta['accuracy']:+.6f}",
            f"Soft-voting Macro-F1 change: {delta['macro_f1']:+.6f}",
            f"Soft-voting Maybe-F1 change: {delta['per_class_f1']['maybe']:+.6f}",
            "Validation-loss spike reduced: " + str(row["validation_loss_spike_reduced"]),
            "Accuracy maintained/improved: " + str(row["accuracy_maintained_or_improved"]),
            "Macro-F1 maintained/improved: " + str(row["macro_f1_maintained_or_improved"]),
            "Maybe-F1 improved: " + str(row["maybe_f1_improved"]),
            "Overfitting/overconfidence proxy reduced: "
            + str(row["overfitting_overconfidence_proxy_reduced"]),
            "",
        ])
    lines.append("More seed-stable v2 method by test Macro-F1 SD: "
                 + comparison["v2_more_seed_stable_method"])
    _write_text_once(comparison_dir / "v1_vs_v2_summary.txt", "\n".join(lines) + "\n")
    return comparison


if __name__ == "__main__":
    generate_v1_v2_comparison()
