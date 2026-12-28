"""Compare v4 with v6 ContextDrop without changing prior outputs."""

from __future__ import annotations

import csv
import io
import statistics
from pathlib import Path
from typing import Any

from config_v6 import LABELS, OUTPUT_ROOT, SEEDS, V4_OUTPUT_ROOT, ExperimentConfig
from data_v6 import read_json, write_json_once_or_validate

COMPARISON_DIR = OUTPUT_ROOT / "comparison"
METRIC_KEYS = (
    "accuracy", "macro_f1", "weighted_f1", "minimum_class_f1",
    "balanced_accuracy", "selection_score",
)


def _write_text_once(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_text(encoding="utf-8") != text:
            raise RuntimeError(f"Existing report differs; refusing to overwrite: {path}")
        return
    with path.open("x", encoding="utf-8", newline="") as handle:
        handle.write(text)


def _csv_text(rows: list[dict[str, Any]]) -> str:
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue()


def _compact(metrics: dict[str, Any]) -> dict[str, float]:
    result = {key: float(metrics[key]) for key in METRIC_KEYS}
    for label in LABELS:
        result[f"{label}_f1"] = float(metrics["per_class"][label]["f1"])
    result["maybe_precision"] = float(metrics["per_class"]["maybe"]["precision"])
    result["maybe_recall"] = float(metrics["per_class"]["maybe"]["recall"])
    return result


def _difference(current, reference):
    return {key: current[key] - reference[key] for key in current}


def _v6_resources(method: str, result: dict[str, Any]) -> dict[str, float]:
    selected = result["selected_setting"]
    summaries = [
        read_json(
            ExperimentConfig(
                method, "contextdrop", seed, selected["learning_rate"]
            ).run_dir / "training_summary_v6.json"
        )
        for seed in SEEDS
    ]
    return {
        "training_wall_seconds_mean": statistics.fmean(
            row["timing"]["total_wall_seconds"] for row in summaries
        ),
        "peak_gpu_memory_gb_mean": statistics.fmean(
            row["maximum_gpu_allocated_gb"] for row in summaries
        ),
        "validation_loss_rise_mean": statistics.fmean(
            row["epoch_metrics"][-1]["validation_loss"]
            - min(epoch["validation_loss"] for epoch in row["epoch_metrics"])
            for row in summaries
        ),
    }


def _v4_resources(method: str, result: dict[str, Any]) -> dict[str, float]:
    directory = "lora" if method == "lora" else "full_finetuning"
    summaries = []
    for seed in SEEDS:
        checkpoint = Path(result["individual"][str(seed)]["checkpoint"])
        run_name = checkpoint.parent.name
        summaries.append(read_json(
            V4_OUTPUT_ROOT / directory / "runs" / run_name / "training_summary_v4.json"
        ))
    return {
        "training_wall_seconds_mean": statistics.fmean(
            row["timing"]["total_wall_seconds"] for row in summaries
        ),
        "peak_gpu_memory_gb_mean": statistics.fmean(
            row["maximum_gpu_allocated_gb"] for row in summaries
        ),
        "validation_loss_rise_mean": statistics.fmean(
            row["epoch_metrics"][-1]["validation_loss"]
            - min(epoch["validation_loss"] for epoch in row["epoch_metrics"])
            for row in summaries
        ),
    }


def generate_v4_vs_v6(final: dict[str, Any], v4_final: dict[str, Any]):
    report = {
        "reference": "v4 full-vocabulary one-token CE",
        "experiment": "v6 = identical v4 classification objective + ContextDrop + JS",
        "methods": {},
    }
    rows = []
    for method in ("lora", "full"):
        reference_result = v4_final["results"][method]
        current_result = final["results"][method]["contextdrop"]
        reference = _compact(reference_result["soft_voting"]["metrics"])
        current = _compact(current_result["soft_voting"]["metrics"])
        changes = _difference(current, reference)
        v4_resources = _v4_resources(method, reference_result)
        v6_resources = _v6_resources(method, current_result)
        report["methods"][method] = {
            "v4": reference,
            "v6_contextdrop": current,
            "v6_minus_v4": changes,
            "v4_resources": v4_resources,
            "v6_resources": v6_resources,
            "resource_changes": _difference(v6_resources, v4_resources),
            "v4_selected_learning_rate": reference_result["selected_setting"]["learning_rate"],
            "v6_selected_learning_rate": current_result["selected_setting"]["learning_rate"],
            "seed_macro_f1_std_change": (
                current_result["seed_summary"]["macro_f1"]["sample_std"]
                - reference_result["seed_summary"]["macro_f1"]["sample_std"]
            ),
        }
        for version, metrics in (("v4", reference), ("v6_contextdrop", current)):
            rows.append({"method": method, "version": version, **metrics})
    write_json_once_or_validate(COMPARISON_DIR / "v4_vs_v6.json", report)
    _write_text_once(COMPARISON_DIR / "v4_vs_v6.csv", _csv_text(rows))
    return report


def generate_lora_vs_full(final: dict[str, Any]):
    lora = _compact(final["results"]["lora"]["contextdrop"]["soft_voting"]["metrics"])
    full = _compact(final["results"]["full"]["contextdrop"]["soft_voting"]["metrics"])
    report = {
        "version": "v6", "experiment": "contextdrop",
        "lora": lora, "full_finetuning": full,
        "full_minus_lora": _difference(full, lora),
    }
    write_json_once_or_validate(COMPARISON_DIR / "lora_vs_full.json", report)
    _write_text_once(COMPARISON_DIR / "lora_vs_full.csv", _csv_text([
        {"method": "lora", **lora}, {"method": "full", **full},
    ]))
    return report


def generate_robustness(final: dict[str, Any]):
    lora = final["results"]["lora"]["contextdrop"]["robustness"]["metrics"]
    full = final["results"]["full"]["contextdrop"]["robustness"]["metrics"]
    report = {
        "version": "v6", "experiment": "contextdrop",
        "lora": lora, "full_finetuning": full,
        "eligible_consistency_full_minus_lora": (
            full["eligible_samples_only"].get("prediction_consistency_rate", 0.0)
            - lora["eligible_samples_only"].get("prediction_consistency_rate", 0.0)
        ),
    }
    write_json_once_or_validate(COMPARISON_DIR / "robustness_comparison.json", report)
    return report


def generate_all_comparisons() -> dict[str, Any]:
    final_path = COMPARISON_DIR / "final_test_v6.json"
    v4_path = V4_OUTPUT_ROOT / "comparison" / "final_test_v4.json"
    if not final_path.is_file():
        raise FileNotFoundError(f"Complete v6 final testing first: {final_path}")
    if not v4_path.is_file():
        raise FileNotFoundError(f"Required read-only v4 reference is missing: {v4_path}")
    final, v4_final = read_json(final_path), read_json(v4_path)
    outputs = {
        "v4_vs_v6": generate_v4_vs_v6(final, v4_final),
        "lora_vs_full": generate_lora_vs_full(final),
        "robustness": generate_robustness(final),
    }
    lines = [
        "PubMedQA v4 vs v6 ContextDrop summary",
        "======================================",
        "v6 retains the v4 full-vocabulary one-token CE and adds only ContextDrop/JS.",
        "All LR/checkpoint choices used validation only.", "",
    ]
    for method in ("lora", "full"):
        result = outputs["v4_vs_v6"]["methods"][method]
        lines.append(
            f"{method}: accuracy change={result['v6_minus_v4']['accuracy']:+.4f}, "
            f"macro_f1 change={result['v6_minus_v4']['macro_f1']:+.4f}, "
            f"maybe_f1 change={result['v6_minus_v4']['maybe_f1']:+.4f}"
        )
    _write_text_once(COMPARISON_DIR / "final_summary.txt", "\n".join(lines) + "\n")
    return outputs
