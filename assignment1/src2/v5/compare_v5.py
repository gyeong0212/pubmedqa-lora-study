"""Create v5 method and v1/v2/v3/v4/v5 comparisons without prior-output writes."""

from __future__ import annotations

import csv
import io
import statistics
from pathlib import Path
from typing import Any

from config_v5 import LABELS, OUTPUT_ROOT, PRIOR_OUTPUT_ROOTS, SEEDS, method_output_dir
from data_v5 import read_json, write_json_once_or_validate


def _weighted_f1(metrics: dict[str, Any]) -> float:
    if "weighted_f1" in metrics:
        return float(metrics["weighted_f1"])
    total = sum(metrics["per_class"][label]["support"] for label in LABELS)
    return sum(
        metrics["per_class"][label]["f1"] * metrics["per_class"][label]["support"]
        for label in LABELS
    ) / total


def _balanced_accuracy(metrics: dict[str, Any]) -> float:
    if "balanced_accuracy" in metrics:
        return float(metrics["balanced_accuracy"])
    return statistics.fmean(metrics["per_class"][label]["recall"] for label in LABELS)


def _compact(metrics: dict[str, Any]) -> dict[str, Any]:
    minimum = metrics.get(
        "minimum_class_f1", min(metrics["per_class"][label]["f1"] for label in LABELS)
    )
    return {
        "accuracy": metrics["accuracy"], "macro_f1": metrics["macro_f1"],
        "weighted_f1": _weighted_f1(metrics), "minimum_class_f1": minimum,
        "balanced_accuracy": _balanced_accuracy(metrics),
        "per_class_f1": {label: metrics["per_class"][label]["f1"] for label in LABELS},
    }


def _directory_size(path: Path) -> int:
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())


def _write_text_once(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_text(encoding="utf-8") != text:
            raise RuntimeError(f"Existing comparison differs; refusing to overwrite: {path}")
        return
    with path.open("x", encoding="utf-8", newline="") as handle:
        handle.write(text)


def _csv_text(rows: list[dict[str, Any]], fields: list[str]) -> str:
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue()


def _v5_resource_summary(method: str, result: dict[str, Any]) -> dict[str, Any]:
    chosen = result["selected_setting"]
    resources = []
    for seed in SEEDS:
        checkpoint = Path(chosen["seed_best_checkpoints"][str(seed)])
        run_name = checkpoint.parent.name
        summary = read_json(method_output_dir(method) / "runs" / run_name / "training_summary_v5.json")
        losses = [float(row["validation_loss"]) for row in summary["epoch_metrics"]]
        resources.append({
            "seed": seed,
            "selected_epoch": summary["checkpoint_selection"]["selected_epoch"],
            "training_wall_seconds": summary["timing"]["total_wall_seconds"],
            "maximum_gpu_allocated_gb": summary["maximum_gpu_allocated_gb"],
            "trainable_parameters": summary["parameter_counts"]["trainable"],
            "total_parameters": summary["parameter_counts"]["total"],
            "checkpoint_size_bytes": _directory_size(checkpoint),
            "inference_wall_seconds": result["individual"][str(seed)]["inference_wall_seconds"],
            "validation_loss_by_epoch": losses,
            "minimum_validation_loss": min(losses),
            "final_minus_minimum_validation_loss": losses[-1] - min(losses),
        })
    return {
        "per_seed": resources,
        "mean_training_wall_seconds": statistics.fmean(x["training_wall_seconds"] for x in resources),
        "mean_maximum_gpu_allocated_gb": statistics.fmean(x["maximum_gpu_allocated_gb"] for x in resources),
        "trainable_parameters": resources[0]["trainable_parameters"],
        "total_parameters": resources[0]["total_parameters"],
        "mean_checkpoint_size_bytes": statistics.fmean(x["checkpoint_size_bytes"] for x in resources),
        "mean_inference_wall_seconds": statistics.fmean(x["inference_wall_seconds"] for x in resources),
        "mean_final_minus_minimum_validation_loss": statistics.fmean(
            x["final_minus_minimum_validation_loss"] for x in resources
        ),
    }


def generate_v5_method_comparison(v5_final: dict[str, Any]) -> dict[str, Any]:
    comparison = {"version": "v5", "methods": {}}
    csv_rows = []
    for method in ("lora", "full"):
        result = v5_final["results"][method]
        individual = {
            str(seed): _compact(result["individual"][str(seed)]["metrics"]) for seed in SEEDS
        }
        voting = _compact(result["soft_voting"]["metrics"])
        comparison["methods"][method] = {
            "selected_learning_rate": result["selected_setting"]["learning_rate"],
            "selected_label_smoothing": result["selected_setting"]["label_smoothing"],
            "selected_epochs": result["selected_setting"]["seed_selected_epochs"],
            "individual_test": individual,
            "seed_statistics": result["seed_summary"],
            "soft_voting_test": voting,
            "resources": _v5_resource_summary(method, result),
            "maybe_collapsed_in_soft_voting": voting["per_class_f1"]["maybe"] == 0.0,
        }
        for seed in SEEDS:
            row = individual[str(seed)]
            csv_rows.append({
                "method": method, "scope": "individual", "seed": seed,
                "accuracy": row["accuracy"], "macro_f1": row["macro_f1"],
                "weighted_f1": row["weighted_f1"],
                "minimum_class_f1": row["minimum_class_f1"],
                "balanced_accuracy": row["balanced_accuracy"],
                **{f"{label}_f1": row["per_class_f1"][label] for label in LABELS},
            })
        csv_rows.append({
            "method": method, "scope": "soft_voting", "seed": "42+43+44",
            "accuracy": voting["accuracy"], "macro_f1": voting["macro_f1"],
            "weighted_f1": voting["weighted_f1"],
            "minimum_class_f1": voting["minimum_class_f1"],
            "balanced_accuracy": voting["balanced_accuracy"],
            **{f"{label}_f1": voting["per_class_f1"][label] for label in LABELS},
        })
    lora = comparison["methods"]["lora"]["soft_voting_test"]
    full = comparison["methods"]["full"]["soft_voting_test"]
    comparison["full_minus_lora_soft_voting"] = {
        key: full[key] - lora[key]
        for key in ("accuracy", "macro_f1", "weighted_f1", "minimum_class_f1", "balanced_accuracy")
    }
    comparison["full_minus_lora_soft_voting"]["per_class_f1"] = {
        label: full["per_class_f1"][label] - lora["per_class_f1"][label]
        for label in LABELS
    }
    output = OUTPUT_ROOT / "comparison"
    write_json_once_or_validate(output / "v5_lora_vs_full.json", comparison)
    fields = [
        "method", "scope", "seed", "accuracy", "macro_f1", "weighted_f1",
        "minimum_class_f1", "balanced_accuracy", "yes_f1", "no_f1", "maybe_f1",
    ]
    _write_text_once(output / "v5_lora_vs_full.csv", _csv_text(csv_rows, fields))
    return comparison


def _load_prior_final(version: str) -> dict[str, Any]:
    filename = (
        f"final_test_{version}.json"
        if version in {"v3", "v4"}
        else f"final_test_comparison_{version}.json"
    )
    path = PRIOR_OUTPUT_ROOTS[version] / "comparison" / filename
    return read_json(path)["results"]


def _version_method_result(version: str, method: str, finals: dict[str, Any]):
    final = finals[method]
    individual = {
        str(seed): _compact(final["individual"][str(seed)]["metrics"]) for seed in SEEDS
    }
    voting = _compact(final["soft_voting"]["metrics"])
    resources = []
    for seed in SEEDS:
        checkpoint = Path(final["individual"][str(seed)]["checkpoint"])
        if version in {"v3", "v4"}:
            method_dir = "lora" if method == "lora" else "full_finetuning"
            run_dir = PRIOR_OUTPUT_ROOTS[version] / method_dir / "runs" / checkpoint.parent.name
        else:
            run_dir = checkpoint.parents[1]
        summary = read_json(run_dir / f"training_summary_{version}.json")
        loss_key = "eval_loss" if version == "v1" else "validation_loss"
        losses = [float(row[loss_key]) for row in summary["epoch_metrics"]]
        resources.append({
            "seed": seed,
            "selected_epoch": summary["checkpoint_selection"]["selected_epoch"],
            "validation_loss_by_epoch": losses,
            "minimum_validation_loss": min(losses),
            "final_minus_minimum_validation_loss": losses[-1] - min(losses),
            "training_wall_seconds": summary["timing"]["total_wall_seconds"],
            "maximum_gpu_allocated_gb": summary.get(
                "maximum_gpu_allocated_gb", summary.get("peak_gpu_allocated_gb")
            ),
            "trainable_parameters": summary["parameter_counts"]["trainable"],
            "total_parameters": summary["parameter_counts"]["total"],
            "checkpoint_size_bytes": _directory_size(checkpoint),
            "inference_wall_seconds": final["individual"][str(seed)].get(
                "inference_wall_seconds",
                final["individual"][str(seed)].get("evaluation_wall_seconds"),
            ),
        })
    return {
        "individual_test": individual,
        "soft_voting_test": voting,
        "seed_stability": {
            "accuracy_mean": statistics.fmean(x["accuracy"] for x in individual.values()),
            "accuracy_sample_std": statistics.stdev(x["accuracy"] for x in individual.values()),
            "macro_f1_mean": statistics.fmean(x["macro_f1"] for x in individual.values()),
            "macro_f1_sample_std": statistics.stdev(x["macro_f1"] for x in individual.values()),
        },
        "selected_epochs": {str(row["seed"]): row["selected_epoch"] for row in resources},
        "resources": {
            "per_seed": resources,
            "mean_training_wall_seconds": statistics.fmean(
                row["training_wall_seconds"] for row in resources
            ),
            "mean_maximum_gpu_allocated_gb": statistics.fmean(
                row["maximum_gpu_allocated_gb"] for row in resources
            ),
            "mean_checkpoint_size_bytes": statistics.fmean(
                row["checkpoint_size_bytes"] for row in resources
            ),
            "mean_inference_wall_seconds": statistics.fmean(
                row["inference_wall_seconds"] for row in resources
            ),
            "mean_final_minus_minimum_validation_loss": statistics.fmean(
                row["final_minus_minimum_validation_loss"] for row in resources
            ),
        },
        "maybe_collapsed_in_soft_voting": voting["per_class_f1"]["maybe"] == 0.0,
    }


def generate_five_version_comparison(
    v5_final: dict[str, Any], v5_method: dict[str, Any]
) -> dict[str, Any]:
    finals = {
        version: _load_prior_final(version) for version in ("v1", "v2", "v3", "v4")
    }
    comparison = {
        "versions": ["v1", "v2", "v3", "v4", "v5"],
        "interpretation_note": (
            "v5 uses one supervised class token, a full-vocabulary softmax denominator, "
            "0.02 smoothing mass only across yes/no/maybe, and a training-only 0.25-weighted "
            "maybe/non-maybe auxiliary loss. Absolute loss values are "
            "not directly comparable across differing objectives; compare within-version trends."
        ),
        "methods": {},
    }
    csv_rows = []
    for method in ("lora", "full"):
        by_version = {
            "v1": _version_method_result("v1", method, finals["v1"]),
            "v2": _version_method_result("v2", method, finals["v2"]),
            "v3": _version_method_result("v3", method, finals["v3"]),
            "v4": _version_method_result("v4", method, finals["v4"]),
            "v5": {
                "individual_test": v5_method["methods"][method]["individual_test"],
                "soft_voting_test": v5_method["methods"][method]["soft_voting_test"],
                "seed_stability": {
                    "accuracy_mean": v5_final["results"][method]["seed_summary"]["accuracy"]["mean"],
                    "accuracy_sample_std": v5_final["results"][method]["seed_summary"]["accuracy"]["sample_std"],
                    "macro_f1_mean": v5_final["results"][method]["seed_summary"]["macro_f1"]["mean"],
                    "macro_f1_sample_std": v5_final["results"][method]["seed_summary"]["macro_f1"]["sample_std"],
                },
                "maybe_collapsed_in_soft_voting": v5_method["methods"][method]["maybe_collapsed_in_soft_voting"],
                "selected_learning_rate": v5_method["methods"][method]["selected_learning_rate"],
                "selected_label_smoothing": v5_method["methods"][method]["selected_label_smoothing"],
                "selected_epochs": v5_method["methods"][method]["selected_epochs"],
                "resources": v5_method["methods"][method]["resources"],
            },
        }
        comparison["methods"][method] = {"versions": by_version}
        for version, result in by_version.items():
            voting = result["soft_voting_test"]
            csv_rows.append({
                "version": version, "method": method, "accuracy": voting["accuracy"],
                "macro_f1": voting["macro_f1"], "weighted_f1": voting["weighted_f1"],
                "minimum_class_f1": voting["minimum_class_f1"],
                "balanced_accuracy": voting["balanced_accuracy"],
                **{f"{label}_f1": voting["per_class_f1"][label] for label in LABELS},
                "maybe_collapsed": result["maybe_collapsed_in_soft_voting"],
            })
        for prior in ("v1", "v2", "v3", "v4"):
            prior_metrics = by_version[prior]["soft_voting_test"]
            v5_metrics = by_version["v5"]["soft_voting_test"]
            comparison["methods"][method][f"v5_minus_{prior}"] = {
                key: v5_metrics[key] - prior_metrics[key]
                for key in (
                    "accuracy", "macro_f1", "weighted_f1", "minimum_class_f1",
                    "balanced_accuracy",
                )
            }
            comparison["methods"][method][f"v5_minus_{prior}"]["per_class_f1"] = {
                label: v5_metrics["per_class_f1"][label]
                - prior_metrics["per_class_f1"][label] for label in LABELS
            }
        selection = read_json(
            method_output_dir(method) / "validation_summary" / "hyperparameter_selection_v5.json"
        )
        comparison["methods"][method]["v5_learning_rate_results"] = [
            {
                "learning_rate": row["learning_rate"],
                "label_smoothing": row["label_smoothing"],
                "seed_statistics": row["seed_statistics"],
                "validation_ensemble_metrics": row["validation_ensemble_metrics"],
            }
            for row in selection["all_settings"]
        ]
    output = OUTPUT_ROOT / "comparison"
    write_json_once_or_validate(output / "v1_v2_v3_v4_v5_comparison.json", comparison)
    fields = [
        "version", "method", "accuracy", "macro_f1", "weighted_f1",
        "minimum_class_f1", "balanced_accuracy", "yes_f1", "no_f1", "maybe_f1",
        "maybe_collapsed",
    ]
    _write_text_once(output / "v1_v2_v3_v4_v5_comparison.csv", _csv_text(csv_rows, fields))
    return comparison


def generate_all_comparisons() -> dict[str, Any]:
    final_path = OUTPUT_ROOT / "comparison" / "final_test_v5.json"
    if not final_path.is_file():
        raise FileNotFoundError(f"Complete v5 final testing first: {final_path}")
    v5_final = read_json(final_path)
    method_comparison = generate_v5_method_comparison(v5_final)
    five_versions = generate_five_version_comparison(v5_final, method_comparison)
    lines = ["PubMedQA v5 final summary", ""]
    for method in ("lora", "full"):
        row = method_comparison["methods"][method]
        metrics = row["soft_voting_test"]
        lines.extend([
            f"[{method}]",
            f"Selected LR: {row['selected_learning_rate']}",
            f"Selected smoothing: {row['selected_label_smoothing']}",
            f"Accuracy: {metrics['accuracy']:.6f}",
            f"Macro-F1: {metrics['macro_f1']:.6f}",
            f"Minimum Class F1: {metrics['minimum_class_f1']:.6f}",
            f"Maybe F1: {metrics['per_class_f1']['maybe']:.6f}",
            f"Maybe collapsed: {row['maybe_collapsed_in_soft_voting']}",
            "",
        ])
    for method in ("lora", "full"):
        for prior in ("v1", "v2", "v3", "v4"):
            delta = five_versions["methods"][method][f"v5_minus_{prior}"]
            lines.append(
                f"{method} v5-vs-{prior}: Accuracy {delta['accuracy']:+.6f}, "
                f"Macro-F1 {delta['macro_f1']:+.6f}, Maybe-F1 "
                f"{delta['per_class_f1']['maybe']:+.6f}"
            )
    _write_text_once(OUTPUT_ROOT / "comparison" / "final_summary.txt", "\n".join(lines) + "\n")
    return {"v5": method_comparison, "versions": five_versions}


if __name__ == "__main__":
    generate_all_comparisons()
