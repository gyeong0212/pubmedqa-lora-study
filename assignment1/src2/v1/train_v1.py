"""Train v1 LoRA/full models on one shared pqal_fold3 450/50 hold-out split."""

from __future__ import annotations

import argparse
import gc
import json
import os
import random
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)

from config_v1 import (
    CLASS_WEIGHTS,
    EPOCHS,
    EVAL_BATCH_SIZE,
    GRADIENT_ACCUMULATION_STEPS,
    LABELS,
    LEARNING_RATES,
    LORA_ALPHA,
    LORA_DROPOUT,
    LORA_R,
    LORA_TARGET_MODULES,
    MAX_GRAD_NORM,
    MAX_LENGTH,
    MODEL_NAME,
    OUTPUT_ROOT,
    SEEDS,
    TRAIN_BATCH_SIZE,
    VERSION,
    WARMUP_STEPS,
    WEIGHT_DECAY,
    ExperimentConfig,
    learning_rate_name,
    method_output_dir,
)
from data_v1 import (
    IGNORE_INDEX,
    CausalLMDataCollator,
    ensure_split_manifest,
    load_final_test,
    load_fixed_holdout,
    prepare_dataset,
    write_json_new,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def label_token_ids(tokenizer) -> dict[str, int]:
    result: dict[str, int] = {}
    for label in LABELS:
        token_ids = tokenizer.encode(label, add_special_tokens=False)
        if len(token_ids) != 1:
            raise ValueError(f"Expected one token for {label!r}, got {token_ids}.")
        result[label] = token_ids[0]
    if len(set(result.values())) != len(LABELS):
        raise ValueError("The three answer labels must map to distinct tokens.")
    return result


def calculate_metrics(gold: list[str], predicted: list[str]) -> dict[str, Any]:
    confusion = [[0] * len(LABELS) for _ in LABELS]
    for answer, prediction in zip(gold, predicted):
        confusion[LABELS.index(answer)][LABELS.index(prediction)] += 1
    per_class: dict[str, dict[str, float | int]] = {}
    for index, label in enumerate(LABELS):
        true_positive = confusion[index][index]
        support = sum(confusion[index])
        predicted_count = sum(row[index] for row in confusion)
        precision = true_positive / predicted_count if predicted_count else 0.0
        recall = true_positive / support if support else 0.0
        denominator = support + predicted_count
        f1 = 2 * true_positive / denominator if denominator else 0.0
        per_class[label] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
        }
    accuracy = sum(confusion[i][i] for i in range(len(LABELS))) / len(gold)
    macro_f1 = sum(float(per_class[label]["f1"]) for label in LABELS) / len(LABELS)
    return {
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "minimum_class_f1": min(float(per_class[label]["f1"]) for label in LABELS),
        "per_class": per_class,
        "confusion_matrix_labels": list(LABELS),
        "confusion_matrix": confusion,
    }


class ClassWeightedTrainer(Trainer):
    """Apply final_decision weights to each sample's answer-token loss."""

    def __init__(self, *args, class_weights, answer_token_ids, **kwargs):
        self.class_weights = class_weights
        self.answer_token_ids = answer_token_ids
        super().__init__(*args, **kwargs)

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs["labels"]
        outputs = model(**{key: value for key, value in inputs.items() if key != "labels"})
        shifted_logits = outputs.logits[:, :-1, :].contiguous()
        shifted_targets = labels[:, 1:].contiguous()
        token_losses = F.cross_entropy(
            shifted_logits.transpose(1, 2),
            shifted_targets,
            ignore_index=IGNORE_INDEX,
            reduction="none",
        )
        valid = shifted_targets.ne(IGNORE_INDEX)
        token_counts = valid.sum(dim=1)
        if bool((token_counts != 1).any()):
            raise ValueError("Each sample must contain exactly one supervised answer token.")
        sample_losses = (token_losses * valid).sum(dim=1) / token_counts
        answer_targets = shifted_targets.masked_fill(~valid, 0).sum(dim=1)
        sample_weights = torch.ones_like(sample_losses)
        for label, token_id in self.answer_token_ids.items():
            sample_weights[answer_targets == token_id] = self.class_weights[label]
        # Class weights affect optimization only. Validation loss and all
        # validation metrics retain the natural hold-out distribution.
        loss = (
            (sample_losses * sample_weights).mean()
            if model.training
            else sample_losses.mean()
        )
        return (loss, outputs) if return_outputs else loss


class ProgressArtifactCallback(TrainerCallback):
    """Persist timing and metrics immediately after every epoch evaluation."""

    def __init__(self, run_dir: Path, run_started_perf: float):
        self.progress_dir = run_dir / "epoch_results_v1"
        self.run_started_perf = run_started_perf
        self.previous_epoch_perf = run_started_perf
        self.training_started_perf = run_started_perf

    def on_train_begin(self, args, state, control, **kwargs):
        current_perf = time.perf_counter()
        self.training_started_perf = current_perf
        self.previous_epoch_perf = current_perf
        return control

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        current_perf = time.perf_counter()
        epoch = int(round(float(state.epoch)))
        values = {
            key: float(value) if isinstance(value, (int, float, np.number)) else value
            for key, value in (metrics or {}).items()
        }
        write_json_new(
            self.progress_dir / f"epoch_{epoch:02d}_evaluation_v1.json",
            {
                "version": VERSION,
                "epoch": epoch,
                "optimizer_step": int(state.global_step),
                "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
                "epoch_wall_seconds": current_perf - self.previous_epoch_perf,
                "training_elapsed_seconds": current_perf - self.training_started_perf,
                "total_elapsed_seconds": current_perf - self.run_started_perf,
                "expected_checkpoint": str(
                    Path(args.output_dir) / f"checkpoint-{state.global_step}"
                ),
                "metrics": values,
            },
        )
        self.previous_epoch_perf = current_perf
        return control


def metric_functions(tokenizer):
    token_ids = label_token_ids(tokenizer)
    ordered_ids = [token_ids[label] for label in LABELS]
    inverse_ids = {token_id: label for label, token_id in token_ids.items()}

    def preprocess_logits(logits, labels):
        if isinstance(logits, tuple):
            logits = logits[0]
        return logits[:, :-1, ordered_ids]

    def extract(predictions, label_ids):
        scores = np.asarray(predictions)
        targets = np.asarray(label_ids)[:, 1:]
        rows = []
        for row_scores, row_targets in zip(scores, targets):
            positions = np.flatnonzero(row_targets != IGNORE_INDEX)
            if len(positions) != 1:
                raise ValueError("Expected exactly one answer target in each validation sample.")
            position = int(positions[0])
            gold = inverse_ids[int(row_targets[position])]
            label_scores = row_scores[position]
            predicted = LABELS[int(np.argmax(label_scores))]
            rows.append(
                {
                    "gold": gold,
                    "prediction": predicted,
                    "label_logits": {
                        label: float(label_scores[index])
                        for index, label in enumerate(LABELS)
                    },
                }
            )
        return rows

    def compute_metrics(evaluation):
        rows = extract(evaluation.predictions, evaluation.label_ids)
        metrics = calculate_metrics(
            [row["gold"] for row in rows], [row["prediction"] for row in rows]
        )
        result = {
            "accuracy": metrics["accuracy"],
            "macro_f1": metrics["macro_f1"],
            "minimum_class_f1": metrics["minimum_class_f1"],
        }
        for label in LABELS:
            result[f"{label}_f1"] = metrics["per_class"][label]["f1"]
        return result

    return token_ids, preprocess_logits, compute_metrics, extract


def build_model_and_arguments(config: ExperimentConfig):
    if not torch.cuda.is_available():
        raise RuntimeError("v1 training requires a CUDA GPU (BF16, or FP16 fallback).")
    set_seed(config.seed)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    use_bf16 = torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else torch.float16
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=dtype)
    model.config.use_cache = False
    if config.method == "lora":
        model = get_peft_model(
            model,
            LoraConfig(
                task_type=TaskType.CAUSAL_LM,
                r=LORA_R,
                lora_alpha=LORA_ALPHA,
                lora_dropout=LORA_DROPOUT,
                target_modules=list(LORA_TARGET_MODULES),
                bias="none",
            ),
        )
        model.enable_input_require_grads()

    arguments = TrainingArguments(
        output_dir=str(config.checkpoint_dir),
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=TRAIN_BATCH_SIZE,
        per_device_eval_batch_size=EVAL_BATCH_SIZE,
        gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
        learning_rate=config.learning_rate,
        optim="adamw_torch",
        lr_scheduler_type="linear",
        warmup_steps=WARMUP_STEPS,
        weight_decay=WEIGHT_DECAY,
        max_grad_norm=MAX_GRAD_NORM,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="epoch",
        save_total_limit=None,
        load_best_model_at_end=False,
        bf16=use_bf16,
        fp16=not use_bf16,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        report_to="none",
        seed=config.seed,
        data_seed=config.seed,
        remove_unused_columns=False,
    )
    return model, tokenizer, arguments, "bf16" if use_bf16 else "fp16"


def _epoch_metrics(log_history: list[dict[str, Any]]) -> list[dict[str, Any]]:
    result = []
    for row in log_history:
        if "eval_macro_f1" not in row:
            continue
        result.append(
            {
                "epoch": int(round(float(row["epoch"]))),
                "optimizer_step": int(row["step"]),
                "accuracy": float(row["eval_accuracy"]),
                "macro_f1": float(row["eval_macro_f1"]),
                "minimum_class_f1": float(row["eval_minimum_class_f1"]),
                "per_class_f1": {
                    label: float(row[f"eval_{label}_f1"]) for label in LABELS
                },
                "eval_loss": float(row["eval_loss"]),
            }
        )
    if len(result) != EPOCHS or [row["epoch"] for row in result] != list(range(1, EPOCHS + 1)):
        raise RuntimeError("Expected exactly one validation result after each of five epochs.")
    return result


def select_best_checkpoint(
    epoch_metrics: list[dict[str, Any]], checkpoint_dir: Path
) -> dict[str, Any]:
    highest_accuracy = max(row["accuracy"] for row in epoch_metrics)
    candidates = [
        row for row in epoch_metrics if row["accuracy"] + 1e-12 >= highest_accuracy - 0.02
    ]
    selected = max(
        candidates,
        key=lambda row: (
            row["macro_f1"],
            row["minimum_class_f1"],
            row["accuracy"],
            -row["epoch"],
        ),
    )
    checkpoint = checkpoint_dir / f"checkpoint-{selected['optimizer_step']}"
    if not checkpoint.is_dir():
        raise RuntimeError(f"Selected checkpoint is missing: {checkpoint}")
    return {
        "rule": (
            "accuracy within 0.02 of the maximum, then highest macro-F1, "
            "then highest minimum class F1"
        ),
        "maximum_accuracy": highest_accuracy,
        "candidate_epochs": [row["epoch"] for row in candidates],
        "selected_epoch": selected["epoch"],
        "selected_checkpoint": str(checkpoint),
        "selected_metrics": selected,
    }


def run_experiment(config: ExperimentConfig) -> dict[str, Any]:
    if config.run_dir.exists():
        config_path = config.run_dir / "run_config_v1.json"
        existing_files = {
            path.resolve() for path in config.run_dir.rglob("*")
            if path.is_file() or path.is_symlink()
        }
        if existing_files != {config_path.resolve()}:
            raise FileExistsError(
                "Refusing to overwrite a run that contains training artifacts: "
                f"{config.run_dir}"
            )
        with config_path.open(encoding="utf-8") as handle:
            existing_config = json.load(handle)
        if existing_config != config.as_dict():
            raise RuntimeError(
                "The incomplete run has a different configuration; refusing to reuse it: "
                f"{config.run_dir}"
            )
        print(f"Reusing pre-training failure directory without overwriting: {config.run_dir}")
    else:
        config.run_dir.mkdir(parents=True, exist_ok=False)
        write_json_new(config.run_dir / "run_config_v1.json", config.as_dict())
    run_started_perf = time.perf_counter()
    run_started_at = datetime.now(timezone.utc)

    train_rows, validation_rows = load_fixed_holdout()
    split_manifest = ensure_split_manifest(train_rows, validation_rows)
    model, tokenizer, arguments, precision = build_model_and_arguments(config)
    train_dataset = prepare_dataset(train_rows, tokenizer, MAX_LENGTH)
    validation_dataset = prepare_dataset(validation_rows, tokenizer, MAX_LENGTH)
    token_ids, preprocess_logits, compute_metrics, extract = metric_functions(tokenizer)

    trainer = ClassWeightedTrainer(
        model=model,
        args=arguments,
        train_dataset=train_dataset,
        eval_dataset=validation_dataset,
        data_collator=CausalLMDataCollator(tokenizer),
        compute_metrics=compute_metrics,
        preprocess_logits_for_metrics=preprocess_logits,
        class_weights=CLASS_WEIGHTS,
        answer_token_ids=token_ids,
        callbacks=[ProgressArtifactCallback(config.run_dir, run_started_perf)],
    )
    torch.cuda.reset_peak_memory_stats()
    trainer.train()
    peak_gpu_gb = torch.cuda.max_memory_allocated() / 1024**3

    epochs = _epoch_metrics(trainer.state.log_history)
    selection = select_best_checkpoint(epochs, config.checkpoint_dir)
    # Re-load the checkpoint chosen by the requested multi-metric rule so that
    # the saved validation predictions describe the selected model, not epoch 5.
    trainer._load_from_checkpoint(selection["selected_checkpoint"])
    prediction = trainer.predict(validation_dataset, metric_key_prefix="validation_final")
    scored = extract(prediction.predictions, prediction.label_ids)
    predictions = []
    for original, result in zip(validation_rows, scored):
        if original["label"] != result["gold"]:
            raise RuntimeError("Validation prediction order does not match the fixed split.")
        predictions.append({"pmid": original["pmid"], **result})

    parameter_counts = {
        "total": sum(parameter.numel() for parameter in model.parameters()),
        "trainable": sum(
            parameter.numel() for parameter in model.parameters() if parameter.requires_grad
        ),
    }
    run_finished_at = datetime.now(timezone.utc)
    train_runtime = next(
        (
            float(row["train_runtime"])
            for row in reversed(trainer.state.log_history)
            if "train_runtime" in row
        ),
        None,
    )
    summary = {
        **config.as_dict(),
        "precision": precision,
        "split_manifest": str(split_manifest),
        "epoch_metrics": epochs,
        "checkpoint_selection": selection,
        "parameter_counts": parameter_counts,
        "peak_gpu_allocated_gb": peak_gpu_gb,
        "timing": {
            "started_at_utc": run_started_at.isoformat(),
            "finished_at_utc": run_finished_at.isoformat(),
            "total_wall_seconds": time.perf_counter() - run_started_perf,
            "trainer_train_runtime_seconds": train_runtime,
        },
    }
    write_json_new(config.run_dir / "trainer_log_history_v1.json", trainer.state.log_history)
    write_json_new(config.run_dir / "validation_predictions_v1.json", predictions)
    write_json_new(config.run_dir / "training_summary_v1.json", summary)

    del trainer, model, tokenizer, train_dataset, validation_dataset
    gc.collect()
    torch.cuda.empty_cache()
    return summary


def select_learning_rate(
    method: str, summaries: list[dict[str, Any]]
) -> dict[str, Any]:
    """Select one LR from validation only and register its three seed checkpoints."""
    by_learning_rate = {}
    for learning_rate in LEARNING_RATES:
        matching = [row for row in summaries if row["learning_rate"] == learning_rate]
        if len(matching) != len(SEEDS):
            raise RuntimeError("Each learning rate must have exactly three seed results.")
        accuracies = [
            row["checkpoint_selection"]["selected_metrics"]["accuracy"] for row in matching
        ]
        macro_f1s = [
            row["checkpoint_selection"]["selected_metrics"]["macro_f1"] for row in matching
        ]
        by_learning_rate[learning_rate_name(learning_rate)] = {
            "seeds": list(SEEDS),
            "accuracy_mean": statistics.fmean(accuracies),
            "accuracy_sample_std": statistics.stdev(accuracies),
            "macro_f1_mean": statistics.fmean(macro_f1s),
            "macro_f1_sample_std": statistics.stdev(macro_f1s),
        }
    selected_name, selected_statistics = max(
        by_learning_rate.items(),
        key=lambda item: (
            item[1]["macro_f1_mean"],
            item[1]["accuracy_mean"],
            -item[1]["macro_f1_sample_std"],
            -float(item[0]),
        ),
    )
    selected_learning_rate = next(
        value for value in LEARNING_RATES if learning_rate_name(value) == selected_name
    )
    selected_runs = sorted(
        [row for row in summaries if row["learning_rate"] == selected_learning_rate],
        key=lambda row: row["seed"],
    )
    selection = {
        "version": VERSION,
        "method": method,
        "selection_data": "validation only; final test data was not loaded",
        "selection_rule": (
            "highest seed-mean validation macro-F1, then mean accuracy, "
            "then lower macro-F1 sample standard deviation, then lower learning rate"
        ),
        "by_learning_rate": by_learning_rate,
        "selected_learning_rate": selected_learning_rate,
        "selected_statistics": selected_statistics,
        "selected_seed_checkpoints": {
            str(row["seed"]): row["checkpoint_selection"]["selected_checkpoint"]
            for row in selected_runs
        },
    }
    method_dir = method_output_dir(method)
    summary_dir = method_dir / "validation_summary"
    write_json_new(
        summary_dir / "learning_rate_selection_v1.json",
        selection,
    )
    best_dir = method_dir / "best_checkpoints"
    best_dir.mkdir(parents=True, exist_ok=True)
    links = {}
    for row in selected_runs:
        seed = int(row["seed"])
        checkpoint = Path(row["checkpoint_selection"]["selected_checkpoint"]).resolve()
        link = best_dir / f"seed{seed}_best_checkpoint_v1"
        if link.exists() or link.is_symlink():
            raise FileExistsError(f"Refusing to overwrite best-checkpoint link: {link}")
        relative_target = os.path.relpath(checkpoint, start=best_dir)
        link.symlink_to(relative_target, target_is_directory=True)
        links[str(seed)] = {
            "link": str(link),
            "target": str(checkpoint),
            "selected_epoch": row["checkpoint_selection"]["selected_epoch"],
        }
    write_json_new(best_dir / "best_checkpoints_manifest_v1.json", {
        "version": VERSION,
        "method": method,
        "selected_learning_rate": selected_learning_rate,
        "checkpoints": links,
    })
    return selection


def _load_model_for_final_test(method: str, checkpoint: Path):
    if not torch.cuda.is_available():
        raise RuntimeError("Final v1 test evaluation requires a CUDA GPU.")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    use_bf16 = torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else torch.float16
    if method == "lora":
        base_model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=dtype)
        model = PeftModel.from_pretrained(base_model, checkpoint)
    else:
        model = AutoModelForCausalLM.from_pretrained(checkpoint, dtype=dtype)
    model.to(torch.device("cuda"))
    model.eval()
    return model, tokenizer, "bf16" if use_bf16 else "fp16"


def score_final_test_checkpoint(
    method: str, checkpoint: Path, test_rows: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], dict[str, Any], str, float]:
    started = time.perf_counter()
    model, tokenizer, precision = _load_model_for_final_test(method, checkpoint)
    token_ids = label_token_ids(tokenizer)
    ordered_ids = [token_ids[label] for label in LABELS]
    test_dataset = prepare_dataset(test_rows, tokenizer, MAX_LENGTH)
    loader = DataLoader(
        test_dataset,
        batch_size=EVAL_BATCH_SIZE,
        shuffle=False,
        collate_fn=CausalLMDataCollator(tokenizer),
    )
    predictions = []
    row_offset = 0
    with torch.inference_mode():
        for batch in loader:
            labels = batch.pop("labels")
            model_inputs = {key: value.to("cuda") for key, value in batch.items()}
            label_scores = model(**model_inputs).logits[:, :-1, ordered_ids].float().cpu()
            shifted_targets = labels[:, 1:]
            for batch_index in range(labels.shape[0]):
                positions = torch.nonzero(
                    shifted_targets[batch_index] != IGNORE_INDEX, as_tuple=False
                ).flatten()
                if positions.numel() != 1:
                    raise RuntimeError("Each test sample must have one answer position.")
                scores = label_scores[batch_index, int(positions.item())]
                original = test_rows[row_offset]
                predicted = LABELS[int(torch.argmax(scores).item())]
                probabilities = torch.softmax(scores, dim=0)
                predictions.append({
                    "pmid": original["pmid"],
                    "gold": original["label"],
                    "prediction": predicted,
                    "label_logits": {
                        label: float(scores[index].item())
                        for index, label in enumerate(LABELS)
                    },
                    "label_probabilities": {
                        label: float(probabilities[index].item())
                        for index, label in enumerate(LABELS)
                    },
                })
                row_offset += 1
    if row_offset != len(test_rows):
        raise RuntimeError("Final test prediction count does not match test_set.json.")
    metrics = calculate_metrics(
        [row["gold"] for row in predictions],
        [row["prediction"] for row in predictions],
    )
    elapsed = time.perf_counter() - started
    del model, tokenizer, test_dataset, loader
    gc.collect()
    torch.cuda.empty_cache()
    return predictions, metrics, precision, elapsed


def soft_vote(seed_predictions: list[list[dict[str, Any]]]):
    if len(seed_predictions) != len(SEEDS):
        raise ValueError("Soft voting requires exactly three seed prediction sets.")
    results = []
    for examples in zip(*seed_predictions):
        first = examples[0]
        if any(
            (row["pmid"], row["gold"]) != (first["pmid"], first["gold"])
            for row in examples
        ):
            raise RuntimeError("Seed test predictions have inconsistent ordering.")
        mean_probabilities = {
            label: statistics.fmean(
                row["label_probabilities"][label] for row in examples
            )
            for label in LABELS
        }
        prediction = max(LABELS, key=lambda label: mean_probabilities[label])
        results.append({
            "pmid": first["pmid"],
            "gold": first["gold"],
            "prediction": prediction,
            "mean_class_probabilities": mean_probabilities,
        })
    metrics = calculate_metrics(
        [row["gold"] for row in results], [row["prediction"] for row in results]
    )
    return results, metrics


def run_final_test(method: str, selection: dict[str, Any]) -> dict[str, Any]:
    """Test only the validation-selected LR's three seed checkpoints."""
    train_rows, validation_rows = load_fixed_holdout()
    test_rows = load_final_test(train_rows, validation_rows)
    method_dir = method_output_dir(method)
    individual_dir = method_dir / "test_individual"
    voting_dir = method_dir / "test_soft_voting"
    for path in (individual_dir, voting_dir):
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite final-test output: {path}")
        path.mkdir(parents=True, exist_ok=False)

    selected_lr = float(selection["selected_learning_rate"])
    predictions_by_seed = []
    individual_metrics = {}
    for seed in SEEDS:
        checkpoint = Path(selection["selected_seed_checkpoints"][str(seed)])
        predictions, metrics, precision, elapsed = score_final_test_checkpoint(
            method, checkpoint, test_rows
        )
        predictions_by_seed.append(predictions)
        result = {
            "version": VERSION,
            "method": method,
            "seed": seed,
            "selected_learning_rate": selected_lr,
            "checkpoint": str(checkpoint),
            "test_data": "pubmedqa_official/data/test_set.json",
            "precision": precision,
            "evaluation_wall_seconds": elapsed,
            "metrics": metrics,
        }
        individual_metrics[str(seed)] = result
        write_json_new(
            individual_dir / f"seed{seed}_test_predictions_v1.json", predictions
        )
        write_json_new(individual_dir / f"seed{seed}_test_metrics_v1.json", result)

    voting_started = time.perf_counter()
    voting_predictions, voting_metrics = soft_vote(predictions_by_seed)
    voting_summary = {
        "version": VERSION,
        "method": method,
        "selected_learning_rate": selected_lr,
        "seeds": list(SEEDS),
        "rule": (
            "softmax each seed's yes/no/maybe logits into class probabilities, "
            "then take the arithmetic mean of the three probability vectors"
        ),
        "evaluation_wall_seconds": time.perf_counter() - voting_started,
        "metrics": voting_metrics,
    }
    write_json_new(voting_dir / "soft_voting_predictions_v1.json", voting_predictions)
    write_json_new(voting_dir / "soft_voting_metrics_v1.json", voting_summary)
    return {
        "method": method,
        "selected_learning_rate": selected_lr,
        "individual": individual_metrics,
        "soft_voting": voting_summary,
    }


def write_comparison(test_results: dict[str, dict[str, Any]]) -> None:
    comparison_dir = OUTPUT_ROOT / "comparison"
    write_json_new(
        comparison_dir / "final_test_comparison_v1.json",
        {
            "version": VERSION,
            "test_data": "pubmedqa_official/data/test_set.json",
            "results": test_results,
        },
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", required=True, choices=("lora", "full", "all"))
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--learning-rate", type=float, choices=LEARNING_RATES)
    parser.add_argument(
        "--run-grid",
        action="store_true",
        help="Run all six seed/learning-rate combinations for the selected method(s).",
    )
    args = parser.parse_args()
    if args.run_grid and (args.seed is not None or args.learning_rate is not None):
        parser.error("Do not combine --run-grid with --seed or --learning-rate.")
    if not args.run_grid and (args.seed is None or args.learning_rate is None):
        parser.error("Provide both --seed and --learning-rate, or use --run-grid.")
    if not args.run_grid and args.method == "all":
        parser.error("--method all requires --run-grid.")
    return args


def main() -> None:
    args = parse_args()
    methods = ("lora", "full") if args.method == "all" else (args.method,)
    if args.run_grid:
        selections = {}
        for method in methods:
            summaries = [
                run_experiment(ExperimentConfig(method, seed, learning_rate))
                for seed in SEEDS
                for learning_rate in LEARNING_RATES
            ]
            selections[method] = select_learning_rate(method, summaries)

        # The final test file is first loaded here, after every requested method
        # has completed all training and validation-only model selection.
        test_results = {
            method: run_final_test(method, selections[method]) for method in methods
        }
        if args.method == "all":
            write_comparison(test_results)
    else:
        run_experiment(ExperimentConfig(args.method, args.seed, args.learning_rate))
        print(
            "Single-run training completed. Final test was not run because all six "
            "validation runs are required to select a learning rate."
        )


if __name__ == "__main__":
    main()
