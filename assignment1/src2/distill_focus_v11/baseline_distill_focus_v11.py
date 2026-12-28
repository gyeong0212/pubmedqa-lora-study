"""Evaluate the unchanged distill_focus_v11 base model on the distill_focus_v11 final test set.

This is an inference-only baseline: it performs no training, adaptation,
calibration, checkpoint selection, or seed ensembling.  The prompt builder,
tokenization, truncation, class-token decision rule, and final-test ordering are
imported from distill_focus_v11 so that the comparison differs only in model weights.
"""

from __future__ import annotations

import argparse
import gc
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer

from config_distill_focus_v11 import EVAL_BATCH_SIZE, LABELS, MAX_LENGTH, MODEL_NAME, OUTPUT_ROOT
from data_distill_focus_v11 import (
    IGNORE_INDEX,
    SYSTEM_PROMPT,
    ClassTokenCollator,
    load_final_test,
    load_fixed_holdout,
    prepare_dataset,
    read_json,
    validate_label_tokens,
    write_json_new,
)
from train_distill_focus_v11 import calculate_metrics, require_single_bf16_gpu


BASELINE_DIR = OUTPUT_ROOT / "baseline"
CONFIG_PATH = BASELINE_DIR / "base_model_config_distill_focus_v11.json"
PREDICTIONS_PATH = BASELINE_DIR / "base_model_test_predictions_distill_focus_v11.json"
METRICS_PATH = BASELINE_DIR / "base_model_test_metrics_distill_focus_v11.json"
COMPARISON_PATH = OUTPUT_ROOT / "comparison" / "baseline_comparison_distill_focus_v11.json"


def _write_or_validate(path: Path, value: object) -> None:
    if path.exists():
        if read_json(path) != value:
            raise RuntimeError(f"Existing artifact differs; refusing to overwrite: {path}")
        return
    write_json_new(path, value)


def _score(model, tokenizer, rows, token_ids):
    dataset = prepare_dataset(rows, tokenizer, MAX_LENGTH, token_ids)
    loader = DataLoader(
        dataset,
        batch_size=EVAL_BATCH_SIZE,
        shuffle=False,
        collate_fn=ClassTokenCollator(tokenizer),
    )
    ordered_ids = [token_ids[label] for label in LABELS]
    predictions = []
    offset = 0
    with torch.inference_mode():
        for batch in loader:
            labels = batch.pop("labels")
            batch.pop("class_index")
            inputs = {key: value.to("cuda") for key, value in batch.items()}
            class_scores = model(**inputs).logits[:, :-1, ordered_ids].float().cpu()
            shifted_labels = labels[:, 1:]
            for index in range(labels.shape[0]):
                positions = torch.nonzero(
                    shifted_labels[index] != IGNORE_INDEX, as_tuple=False
                ).flatten()
                if positions.numel() != 1:
                    raise RuntimeError("Baseline test sample must have one class position.")
                logits = class_scores[index, int(positions[0])]
                probabilities = torch.softmax(logits, dim=0)
                original = rows[offset]
                predictions.append({
                    "pmid": original["pmid"],
                    "gold": original["label"],
                    "prediction": LABELS[int(torch.argmax(probabilities))],
                    "class_logits": {
                        label: float(logits[label_index])
                        for label_index, label in enumerate(LABELS)
                    },
                    "class_probabilities": {
                        label: float(probabilities[label_index])
                        for label_index, label in enumerate(LABELS)
                    },
                })
                offset += 1
    if offset != len(rows):
        raise RuntimeError("Baseline prediction count differs from the test set.")
    return predictions


def _comparison(baseline_metrics):
    trained_paths = {
        "lora_soft_voting": (
            OUTPUT_ROOT / "lora" / "test_soft_voting" / "soft_voting_metrics_distill_focus_v11.json"
        ),
        "full_finetuning_soft_voting": (
            OUTPUT_ROOT
            / "full_finetuning"
            / "test_soft_voting"
            / "soft_voting_metrics_distill_focus_v11.json"
        ),
    }
    keys = (
        "accuracy",
        "macro_f1",
        "weighted_f1",
        "minimum_class_f1",
        "balanced_accuracy",
        "selection_score",
    )
    models = {
        "base_model": {key: baseline_metrics[key] for key in keys},
    }
    deltas = {}
    for name, path in trained_paths.items():
        trained = read_json(path)["metrics"]
        models[name] = {key: trained[key] for key in keys}
        deltas[name] = {
            f"{key}_minus_base": trained[key] - baseline_metrics[key] for key in keys
        }
    return {
        "version": "distill_focus_v11",
        "test_set_size": baseline_metrics["num_samples"],
        "comparison_note": (
            "The base model is one deterministic inference-only model; each trained "
            "result is the existing equal-probability soft vote over three seed models."
        ),
        "models": models,
        "trained_minus_base_deltas": deltas,
    }


def run(resume: bool) -> dict:
    existing = [CONFIG_PATH.exists(), PREDICTIONS_PATH.exists(), METRICS_PATH.exists()]
    if all(existing):
        if not resume:
            raise FileExistsError("Completed baseline exists; use --resume to validate it.")
        predictions = read_json(PREDICTIONS_PATH)
        result = read_json(METRICS_PATH)
        metrics = calculate_metrics(
            [row["gold"] for row in predictions],
            [row["prediction"] for row in predictions],
        )
        if result["metrics"] != metrics:
            raise RuntimeError("Stored baseline predictions and metrics disagree.")
        _write_or_validate(COMPARISON_PATH, _comparison(metrics))
        return result
    if any(existing):
        raise RuntimeError("Baseline artifacts are incomplete; refusing a mixed rerun.")

    require_single_bf16_gpu()
    started_at = datetime.now(timezone.utc)
    started_perf = time.perf_counter()
    train_rows, validation_rows = load_fixed_holdout()
    test_rows = load_final_test(train_rows, validation_rows)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    token_validation = validate_label_tokens(tokenizer, train_rows[0])
    token_ids = token_validation["token_ids"]

    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.bfloat16)
    model.to("cuda").eval()
    model_revision = getattr(model.config, "_commit_hash", None)
    predictions = _score(model, tokenizer, test_rows, token_ids)
    metrics = calculate_metrics(
        [row["gold"] for row in predictions],
        [row["prediction"] for row in predictions],
    )
    elapsed = time.perf_counter() - started_perf

    config = {
        "version": "distill_focus_v11",
        "method": "inference_only_base_model",
        "model_name": MODEL_NAME,
        "model_revision": model_revision,
        "training_performed": False,
        "adapter_loaded": False,
        "fine_tuned_checkpoint_loaded": False,
        "calibration_applied": False,
        "ensemble_applied": False,
        "random_seed": None,
        "determinism_note": "eval mode; argmax over base-model class logits; no sampling",
        "system_prompt": SYSTEM_PROMPT,
        "prompt_builder": "src2/distill_focus_v11/data_distill_focus_v11.py:build_messages",
        "test_source": "pubmedqa_official/data/test_set.json",
        "test_size": len(test_rows),
        "max_sequence_length": MAX_LENGTH,
        "truncation": "leftmost prompt tokens dropped; class token retained",
        "eval_batch_size_per_device": EVAL_BATCH_SIZE,
        "precision": "bfloat16",
        "labels_in_tie_order": list(LABELS),
        "decision_rule": (
            "argmax of yes/no/maybe logits at the first assistant answer-token position"
        ),
        "label_token_ids": token_ids,
        "label_token_diagnostics": token_validation["diagnostics"],
    }
    result = {
        "version": "distill_focus_v11",
        "method": "inference_only_base_model",
        "model_name": MODEL_NAME,
        "model_revision": model_revision,
        "inference_wall_seconds": elapsed,
        "started_at_utc": started_at.isoformat(),
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        "metrics": metrics,
    }
    _write_or_validate(CONFIG_PATH, config)
    _write_or_validate(PREDICTIONS_PATH, predictions)
    _write_or_validate(METRICS_PATH, result)
    _write_or_validate(COMPARISON_PATH, _comparison(metrics))

    del model, tokenizer
    gc.collect()
    torch.cuda.empty_cache()
    return result


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def main() -> None:
    result = run(parse_args().resume)
    metrics = result["metrics"]
    print(
        f"base distill_focus_v11: accuracy={metrics['accuracy']:.6f}, "
        f"macro_f1={metrics['macro_f1']:.6f}, "
        f"selection_score={metrics['selection_score']:.6f}"
    )


if __name__ == "__main__":
    main()
