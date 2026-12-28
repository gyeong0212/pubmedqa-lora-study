"""Re-select existing v9 LoRA and v10 Full checkpoints by selection score only."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parent.parent
V10_SOURCE = PROJECT_ROOT / "src2" / "v10"
sys.path.insert(0, str(V10_SOURCE))

from train_v10 import (  # noqa: E402
    LABELS,
    SEEDS,
    load_final_test,
    load_fixed_holdout,
    score_test_checkpoint,
    soft_vote,
)


OUTPUT_ROOT = PROJECT_ROOT / "output2" / "selection_rule_a"
EXPERIMENTS = {
    "lora_v9": {
        "version": "v9",
        "method_dir": "lora",
        "method": "lora",
        "learning_rate": 1e-5,
    },
    "full_v10": {
        "version": "v10",
        "method_dir": "full_finetuning",
        "method": "full",
        "learning_rate": 2e-5,
    },
}


def read_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def write_json_new(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def find_summary(
    version: str, method_dir: str, seed: int, learning_rate: float
) -> tuple[Path, dict[str, Any]]:
    pattern = f"{version}_seed{seed}_lr*_ls0p02/training_summary_{version}.json"
    candidates = sorted(
        (PROJECT_ROOT / "output2" / version / method_dir / "runs").glob(pattern)
    )
    matches = [
        path for path in candidates
        if float(read_json(path)["learning_rate"]) == learning_rate
    ]
    if len(matches) != 1:
        raise RuntimeError(f"Expected one completed source run for {pattern}: {matches}")
    return matches[0], read_json(matches[0])


def select_by_score(summary: dict[str, Any], checkpoint_root: Path) -> dict[str, Any]:
    maximum = max(float(row["selection_score"]) for row in summary["epoch_metrics"])
    tied = [
        row for row in summary["epoch_metrics"]
        if abs(float(row["selection_score"]) - maximum) <= 1e-12
    ]
    selected = min(tied, key=lambda row: (float(row["validation_loss"]), row["epoch"]))
    checkpoint = checkpoint_root / f"checkpoint-{selected['optimizer_step']}"
    if not checkpoint.is_dir():
        raise FileNotFoundError(f"Selected checkpoint is missing: {checkpoint}")
    return {
        "metric": "selection_score",
        "accuracy_prefilter": False,
        "maximum_selection_score": maximum,
        "tie_breaker": "lower validation loss, then earlier epoch",
        "selected_epoch": selected["epoch"],
        "selected_checkpoint": str(checkpoint),
        "selected_metrics": selected,
    }


def source_test_paths(version: str, method_dir: str, seed: int) -> tuple[Path, Path]:
    directory = PROJECT_ROOT / "output2" / version / method_dir / "test_individual"
    return (
        directory / f"seed{seed}_test_predictions_{version}.json",
        directory / f"seed{seed}_test_metrics_{version}.json",
    )


def evaluate_experiment(name: str, spec: dict[str, Any], test_rows) -> dict[str, Any]:
    selections: dict[str, Any] = {}
    predictions_by_seed = []
    individual: dict[str, Any] = {}
    for seed in SEEDS:
        _, summary = find_summary(
            spec["version"], spec["method_dir"], seed, spec["learning_rate"]
        )
        old_checkpoint = Path(summary["checkpoint_selection"]["selected_checkpoint"])
        selection = select_by_score(summary, old_checkpoint.parent)
        checkpoint = Path(selection["selected_checkpoint"])
        source_predictions, source_metrics = source_test_paths(
            spec["version"], spec["method_dir"], seed
        )
        if checkpoint.resolve() == old_checkpoint.resolve():
            predictions = read_json(source_predictions)
            old_result = read_json(source_metrics)
            metrics = old_result["metrics"]
            inference_seconds = old_result.get("inference_wall_seconds")
            provenance = "reused existing test result; selected checkpoint unchanged"
        else:
            predictions, metrics, inference_seconds = score_test_checkpoint(
                spec["method"], checkpoint, test_rows, summary["label_token_ids"]
            )
            provenance = "new inference from re-selected existing checkpoint"

        result = {
            "experiment": name,
            "source_version": spec["version"],
            "method": spec["method"],
            "seed": seed,
            "selection": selection,
            "previous_selected_epoch": summary["checkpoint_selection"]["selected_epoch"],
            "previous_selected_checkpoint": str(old_checkpoint),
            "inference_provenance": provenance,
            "inference_wall_seconds": inference_seconds,
            "metrics": metrics,
        }
        directory = OUTPUT_ROOT / name / "test_individual"
        write_json_new(directory / f"seed{seed}_predictions.json", predictions)
        write_json_new(directory / f"seed{seed}_metrics.json", result)
        selections[str(seed)] = selection
        predictions_by_seed.append(predictions)
        individual[str(seed)] = result

    voting_predictions, voting_metrics = soft_vote(
        predictions_by_seed, include_seed_probabilities=True
    )
    voting = {
        "experiment": name,
        "source_version": spec["version"],
        "method": spec["method"],
        "seeds": list(SEEDS),
        "selection_metric": "selection_score",
        "accuracy_prefilter": False,
        "metrics": voting_metrics,
    }
    directory = OUTPUT_ROOT / name / "test_soft_voting"
    write_json_new(directory / "soft_voting_predictions.json", voting_predictions)
    write_json_new(directory / "soft_voting_metrics.json", voting)
    write_json_new(OUTPUT_ROOT / name / "selection_manifest.json", selections)
    return {"selection": selections, "individual": individual, "soft_voting": voting}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    if OUTPUT_ROOT.exists():
        raise FileExistsError(f"Refusing to overwrite existing results: {OUTPUT_ROOT}")
    train_rows, validation_rows = load_fixed_holdout()
    test_rows = load_final_test(train_rows, validation_rows)
    results = {
        name: evaluate_experiment(name, spec, test_rows)
        for name, spec in EXPERIMENTS.items()
    }
    write_json_new(OUTPUT_ROOT / "comparison.json", {
        "experiment": "selection_rule_a",
        "description": (
            "No retraining. Existing v9 LoRA and v10 Full checkpoints are selected "
            "by maximum validation selection_score without an accuracy prefilter."
        ),
        "selection_score_formula": (
            "0.4*accuracy + 0.4*macro_f1 + 0.2*minimum_class_f1"
        ),
        "training_loss": "existing full-vocabulary one-token cross entropy",
        "results": results,
    })


if __name__ == "__main__":
    main()
