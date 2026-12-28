"""Reconstruct v4 Full seed 42 epoch 2 and evaluate selection rule A."""

from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch
from transformers import TrainerCallback


PROJECT_ROOT = Path(__file__).resolve().parent.parent
V4_SOURCE = PROJECT_ROOT / "src2" / "v4"
sys.path.insert(0, str(V4_SOURCE))

import config_v4 as _config_v4  # noqa: E402

_config_v4.PROJECT_ROOT = PROJECT_ROOT
_config_v4.TRAIN_VALIDATION_DIR = PROJECT_ROOT / "pubmedqa_official" / "data" / "pqal_fold3"
_config_v4.TEST_DATA_PATH = PROJECT_ROOT / "pubmedqa_official" / "data" / "test_set.json"
_config_v4.V1_SPLIT_MANIFEST = PROJECT_ROOT / "output2" / "v1" / "data_split_manifest_v1.json"
_config_v4.OUTPUT_ROOT = PROJECT_ROOT / "output2" / "v4"

from config_v4 import CLASS_WEIGHTS, LABEL_SMOOTHING, MAX_LENGTH, ExperimentConfig  # noqa: E402
from data_v4 import (  # noqa: E402
    ClassTokenCollator,
    load_final_test,
    load_fixed_holdout,
    prepare_dataset,
)
from train_v4 import (  # noqa: E402
    FullVocabularyOneTokenTrainer,
    build_model_and_arguments,
    metric_functions,
    score_test_checkpoint,
    soft_vote,
)


OUTPUT_ROOT = PROJECT_ROOT / "output2" / "selection_rule_a_v4_full"
RECONSTRUCTED_CHECKPOINTS = OUTPUT_ROOT / "reconstructed_seed42_checkpoints"
SOURCE_ROOT = PROJECT_ROOT / "output2" / "v4" / "full_finetuning"
TARGET_EPOCH = 2
TARGET_STEP = 114
METRIC_KEYS = (
    "accuracy",
    "macro_f1",
    "weighted_f1",
    "minimum_class_f1",
    "balanced_accuracy",
    "selection_score",
)


def read_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def write_json_new(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


class StopAfterTargetEpoch(TrainerCallback):
    def on_evaluate(self, args, state, control, **kwargs):
        if int(round(float(state.epoch))) >= TARGET_EPOCH:
            control.should_training_stop = True
        return control


def evaluation_metrics(log_history) -> dict[str, float]:
    rows = [
        row for row in log_history
        if int(round(float(row.get("epoch", 0)))) == TARGET_EPOCH
        and "eval_selection_score" in row
    ]
    if len(rows) != 1:
        raise RuntimeError(f"Expected one epoch-{TARGET_EPOCH} evaluation: {rows}")
    return {
        key: float(rows[0][f"eval_{key}"])
        for key in METRIC_KEYS
    } | {"validation_loss": float(rows[0]["eval_loss"])}


def validate_reconstruction(observed: dict[str, float]) -> dict[str, Any]:
    source_summary = read_json(
        SOURCE_ROOT
        / "runs"
        / "v4_seed42_lr2e-5_ls0p02"
        / "training_summary_v4.json"
    )
    expected = next(
        row for row in source_summary["epoch_metrics"] if row["epoch"] == TARGET_EPOCH
    )
    differences = {
        key: observed[key] - float(expected[key])
        for key in observed
    }
    return {
        "bitwise_metric_match": all(abs(value) <= 1e-9 for value in differences.values()),
        "note": "Small differences are expected from nondeterministic GPU kernels.",
        "expected": {key: expected[key] for key in observed},
        "observed": observed,
        "observed_minus_expected": differences,
    }


def main() -> None:
    started = time.perf_counter()
    train_rows, validation_rows = load_fixed_holdout()
    checkpoint = RECONSTRUCTED_CHECKPOINTS / f"checkpoint-{TARGET_STEP}"
    if checkpoint.is_dir():
        if (OUTPUT_ROOT / "comparison.json").exists():
            raise FileExistsError(f"Completed results already exist: {OUTPUT_ROOT}")
        token_ids = read_json(
            SOURCE_ROOT
            / "runs"
            / "v4_seed42_lr2e-5_ls0p02"
            / "label_token_ids_v4.json"
        )["token_ids"]
        state = read_json(checkpoint / "trainer_state.json")
        validation_check = validate_reconstruction(
            evaluation_metrics(state["log_history"])
        )
    else:
        if OUTPUT_ROOT.exists():
            raise FileExistsError(f"Incomplete output without checkpoint: {OUTPUT_ROOT}")
        config = ExperimentConfig("full", 42, 2e-5)
        model, tokenizer, arguments, token_validation = build_model_and_arguments(config)
        arguments.output_dir = str(RECONSTRUCTED_CHECKPOINTS)
        arguments.save_total_limit = 1
        token_ids = token_validation["token_ids"]
        train_data = prepare_dataset(train_rows, tokenizer, MAX_LENGTH, token_ids)
        validation_data = prepare_dataset(validation_rows, tokenizer, MAX_LENGTH, token_ids)
        preprocess_logits, compute_metrics, _ = metric_functions(token_ids)
        trainer = FullVocabularyOneTokenTrainer(
            model=model,
            args=arguments,
            train_dataset=train_data,
            eval_dataset=validation_data,
            data_collator=ClassTokenCollator(tokenizer),
            compute_metrics=compute_metrics,
            preprocess_logits_for_metrics=preprocess_logits,
            class_token_ids=token_ids,
            class_weights=CLASS_WEIGHTS,
            smoothing=LABEL_SMOOTHING,
            callbacks=[StopAfterTargetEpoch()],
        )
        trainer.train()
        if int(round(float(trainer.state.epoch))) != TARGET_EPOCH:
            raise RuntimeError(
                f"Training did not stop at epoch {TARGET_EPOCH}: {trainer.state.epoch}"
            )
        if not checkpoint.is_dir():
            raise FileNotFoundError(f"Reconstructed checkpoint missing: {checkpoint}")
        validation_check = validate_reconstruction(
            evaluation_metrics(trainer.state.log_history)
        )
        del trainer, model, tokenizer, train_data, validation_data
        gc.collect()
        torch.cuda.empty_cache()

    test_rows = load_final_test(train_rows, validation_rows)
    predictions42, metrics42, inference_seconds = score_test_checkpoint(
        "full", checkpoint, test_rows, token_ids
    )
    predictions_by_seed = [predictions42]
    individual = {
        "42": {
            "seed": 42,
            "selected_epoch": TARGET_EPOCH,
            "checkpoint": str(checkpoint),
            "provenance": "retrained v4 Full seed 42 through epoch 2",
            "inference_wall_seconds": inference_seconds,
            "metrics": metrics42,
        }
    }
    write_json_new(OUTPUT_ROOT / "test_individual" / "seed42_predictions.json", predictions42)
    write_json_new(OUTPUT_ROOT / "test_individual" / "seed42_metrics.json", individual["42"])

    for seed in (43, 44):
        prediction_path = (
            SOURCE_ROOT / "test_individual" / f"seed{seed}_test_predictions_v4.json"
        )
        metric_path = SOURCE_ROOT / "test_individual" / f"seed{seed}_test_metrics_v4.json"
        predictions = read_json(prediction_path)
        source_result = read_json(metric_path)
        predictions_by_seed.append(predictions)
        individual[str(seed)] = {
            **source_result,
            "provenance": "reused existing v4 test result; selected checkpoint unchanged",
        }
        write_json_new(
            OUTPUT_ROOT / "test_individual" / f"seed{seed}_predictions.json", predictions
        )
        write_json_new(
            OUTPUT_ROOT / "test_individual" / f"seed{seed}_metrics.json",
            individual[str(seed)],
        )

    voting_predictions, voting_metrics = soft_vote(
        predictions_by_seed, include_seed_probabilities=True
    )
    voting_result = {
        "experiment": "selection_rule_a_v4_full",
        "method": "full",
        "source_version": "v4",
        "selection_metric": "selection_score",
        "accuracy_prefilter": False,
        "selected_epochs": {"42": 2, "43": 2, "44": 2},
        "metrics": voting_metrics,
    }
    write_json_new(
        OUTPUT_ROOT / "test_soft_voting" / "soft_voting_predictions.json",
        voting_predictions,
    )
    write_json_new(
        OUTPUT_ROOT / "test_soft_voting" / "soft_voting_metrics.json", voting_result
    )
    write_json_new(OUTPUT_ROOT / "comparison.json", {
        "experiment": "selection_rule_a_v4_full",
        "description": (
            "v4 Full checkpoints selected by maximum validation selection_score "
            "without an accuracy prefilter; only missing seed 42 epoch 2 was retrained."
        ),
        "training_loss": "full-vocabulary one-token cross entropy",
        "validation_reconstruction": validation_check,
        "individual": individual,
        "soft_voting": voting_result,
        "total_wall_seconds": time.perf_counter() - started,
    })


if __name__ == "__main__":
    main()
