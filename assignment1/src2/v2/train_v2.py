"""Run v2 label-smoothed training (relocated beside its config/data modules)."""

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
from transformers.trainer_utils import get_last_checkpoint

from config_v2 import (
    CLASS_WEIGHTS,
    EPOCHS,
    EVAL_BATCH_SIZE,
    GRADIENT_ACCUMULATION_STEPS,
    LABELS,
    LABEL_SMOOTHING,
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
from data_v2 import (
    IGNORE_INDEX,
    CausalLMDataCollator,
    load_final_test,
    load_fixed_holdout,
    prepare_dataset,
    read_json,
    write_json_new,
    write_json_once_or_validate,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def label_token_ids(tokenizer) -> dict[str, int]:
    result = {}
    for label in LABELS:
        ids = tokenizer.encode(label, add_special_tokens=False)
        if len(ids) != 1:
            raise ValueError(f"Expected one classification token for {label!r}, got {ids}.")
        result[label] = ids[0]
    if len(set(result.values())) != len(LABELS):
        raise ValueError("yes/no/maybe must map to distinct tokens.")
    return result


def calculate_metrics(gold: list[str], predicted: list[str]) -> dict[str, Any]:
    if not gold or len(gold) != len(predicted):
        raise ValueError("Gold and prediction lists must have equal nonzero length.")
    confusion = [[0] * len(LABELS) for _ in LABELS]
    for answer, prediction in zip(gold, predicted):
        confusion[LABELS.index(answer)][LABELS.index(prediction)] += 1
    per_class = {}
    for index, label in enumerate(LABELS):
        tp = confusion[index][index]
        support = sum(confusion[index])
        predicted_count = sum(row[index] for row in confusion)
        precision = tp / predicted_count if predicted_count else 0.0
        recall = tp / support if support else 0.0
        f1 = 2 * tp / (support + predicted_count) if support + predicted_count else 0.0
        per_class[label] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
            "predicted_count": predicted_count,
        }
    total = len(gold)
    return {
        "accuracy": sum(confusion[i][i] for i in range(len(LABELS))) / total,
        "macro_f1": statistics.fmean(per_class[label]["f1"] for label in LABELS),
        "weighted_f1": sum(
            per_class[label]["f1"] * per_class[label]["support"] for label in LABELS
        ) / total,
        "minimum_class_f1": min(per_class[label]["f1"] for label in LABELS),
        "per_class": per_class,
        "confusion_matrix_labels": list(LABELS),
        "confusion_matrix": confusion,
        "num_samples": total,
    }


class LabelSmoothedClassWeightedTrainer(Trainer):
    """Use one normalized token loss for LoRA and Full fine-tuning."""

    def __init__(self, *args, class_weights: dict[str, float], **kwargs):
        self.class_weight_values = tuple(class_weights[label] for label in LABELS)
        super().__init__(*args, **kwargs)

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs["labels"]
        class_index = inputs["class_index"]
        model_inputs = {
            key: value for key, value in inputs.items()
            if key not in {"labels", "class_index"}
        }
        outputs = model(**model_inputs)
        logits = outputs.logits[:, :-1, :].contiguous()
        targets = labels[:, 1:].contiguous()
        valid = targets.ne(IGNORE_INDEX)
        if bool((valid.sum(dim=1) == 0).any()):
            raise ValueError("Every sample must contain supervised completion tokens.")
        smoothing = LABEL_SMOOTHING if model.training else 0.0
        token_losses = F.cross_entropy(
            logits.transpose(1, 2),
            targets,
            ignore_index=IGNORE_INDEX,
            reduction="none",
            label_smoothing=smoothing,
        )
        if model.training:
            class_weights = torch.tensor(
                self.class_weight_values, device=token_losses.device, dtype=token_losses.dtype
            )[class_index]
            expanded_weights = class_weights.unsqueeze(1) * valid
            loss = (token_losses * expanded_weights).sum() / expanded_weights.sum()
        else:
            loss = (token_losses * valid).sum() / valid.sum()
        return (loss, outputs) if return_outputs else loss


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
            if not len(positions):
                raise ValueError("Missing assistant completion target.")
            position = int(positions[0])
            gold_token = int(row_targets[position])
            if gold_token not in inverse_ids:
                raise ValueError("The first completion target is not yes/no/maybe.")
            label_scores = row_scores[position]
            rows.append({
                "gold": inverse_ids[gold_token],
                "prediction": LABELS[int(np.argmax(label_scores))],
                "label_logits": {
                    label: float(label_scores[index]) for index, label in enumerate(LABELS)
                },
            })
        return rows

    def compute_metrics(evaluation):
        rows = extract(evaluation.predictions, evaluation.label_ids)
        metrics = calculate_metrics(
            [row["gold"] for row in rows], [row["prediction"] for row in rows]
        )
        result = {
            "accuracy": metrics["accuracy"],
            "macro_f1": metrics["macro_f1"],
            "weighted_f1": metrics["weighted_f1"],
            "minimum_class_f1": metrics["minimum_class_f1"],
        }
        for label in LABELS:
            result[f"{label}_f1"] = metrics["per_class"][label]["f1"]
            result[f"actual_{label}"] = metrics["per_class"][label]["support"]
            result[f"predicted_{label}"] = metrics["per_class"][label]["predicted_count"]
        for gold_index, gold_label in enumerate(LABELS):
            for pred_index, pred_label in enumerate(LABELS):
                result[f"cm_{gold_label}_{pred_label}"] = metrics["confusion_matrix"][gold_index][pred_index]
        return result

    return preprocess_logits, compute_metrics, extract


def _latest_training_log(log_history: list[dict[str, Any]], epoch: int) -> dict[str, Any]:
    rows = [
        row for row in log_history
        if "loss" in row and "eval_loss" not in row
        and int(round(float(row.get("epoch", 0)))) == epoch
    ]
    return rows[-1] if rows else {}


class EpochArtifactCallback(TrainerCallback):
    def __init__(self, run_dir: Path, run_started_perf: float):
        self.progress_dir = run_dir / "epoch_results_v2"
        self.run_started_perf = run_started_perf
        self.training_started_perf = run_started_perf
        self.previous_epoch_perf = run_started_perf

    def on_train_begin(self, args, state, control, **kwargs):
        now = time.perf_counter()
        self.training_started_perf = now
        self.previous_epoch_perf = now
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        return control

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        now = time.perf_counter()
        epoch = int(round(float(state.epoch)))
        training_log = _latest_training_log(state.log_history, epoch)
        values = {
            key.removeprefix("eval_"): float(value)
            for key, value in (metrics or {}).items()
            if isinstance(value, (int, float, np.number))
        }
        confusion = [
            [int(values[f"cm_{gold}_{pred}"]) for pred in LABELS] for gold in LABELS
        ]
        record = {
            "version": VERSION,
            "epoch": epoch,
            "optimizer_step": int(state.global_step),
            "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
            "train_loss": float(training_log.get("loss", float("nan"))),
            "validation_loss": values["loss"],
            "accuracy": values["accuracy"],
            "macro_f1": values["macro_f1"],
            "weighted_f1": values["weighted_f1"],
            "minimum_class_f1": values["minimum_class_f1"],
            "per_class_f1": {label: values[f"{label}_f1"] for label in LABELS},
            "actual_class_counts": {label: int(values[f"actual_{label}"]) for label in LABELS},
            "predicted_class_counts": {
                label: int(values[f"predicted_{label}"]) for label in LABELS
            },
            "confusion_matrix_labels": list(LABELS),
            "confusion_matrix": confusion,
            "gradient_norm": float(training_log.get("grad_norm", float("nan"))),
            "learning_rate": float(training_log.get("learning_rate", float("nan"))),
            "gpu_peak_allocated_gb": (
                torch.cuda.max_memory_allocated() / 1024**3 if torch.cuda.is_available() else 0.0
            ),
            "gpu_peak_reserved_gb": (
                torch.cuda.max_memory_reserved() / 1024**3 if torch.cuda.is_available() else 0.0
            ),
            "epoch_wall_seconds": now - self.previous_epoch_perf,
            "training_elapsed_seconds": now - self.training_started_perf,
            "total_elapsed_seconds": now - self.run_started_perf,
            "expected_checkpoint": str(Path(args.output_dir) / f"checkpoint-{state.global_step}"),
        }
        path = self.progress_dir / f"epoch_{epoch:02d}_evaluation_v2.json"
        if not path.exists():
            write_json_new(path, record)
        self.previous_epoch_perf = now
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        return control


def build_model_and_arguments(config: ExperimentConfig):
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("v2 requires a CUDA GPU with BF16 support.")
    if torch.cuda.device_count() != 1 or int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise RuntimeError(
            "v2 requires exactly one visible GPU so effective batch size remains 1×8=8. "
            "Use CUDA_VISIBLE_DEVICES=<one GPU>."
        )
    set_seed(config.seed)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.bfloat16)
    model.config.use_cache = False
    if config.method == "lora":
        model = get_peft_model(model, LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=LORA_R,
            lora_alpha=LORA_ALPHA,
            lora_dropout=LORA_DROPOUT,
            target_modules=list(LORA_TARGET_MODULES),
            bias="none",
        ))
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
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        report_to="none",
        seed=config.seed,
        data_seed=config.seed,
        remove_unused_columns=False,
    )
    return model, tokenizer, arguments


def load_epoch_records(run_dir: Path) -> list[dict[str, Any]]:
    records = [read_json(path) for path in sorted((run_dir / "epoch_results_v2").glob("epoch_*_evaluation_v2.json"))]
    if len(records) != EPOCHS or [row["epoch"] for row in records] != list(range(1, EPOCHS + 1)):
        raise RuntimeError("Expected one persisted v2 evaluation record for every epoch.")
    return records


def select_best_checkpoint(records: list[dict[str, Any]], checkpoint_dir: Path) -> dict[str, Any]:
    highest_accuracy = max(row["accuracy"] for row in records)
    candidates = [row for row in records if row["accuracy"] + 1e-12 >= highest_accuracy - 0.02]
    selected = max(candidates, key=lambda row: (
        row["macro_f1"], row["minimum_class_f1"], row["accuracy"], -row["epoch"]
    ))
    checkpoint = checkpoint_dir / f"checkpoint-{selected['optimizer_step']}"
    if not checkpoint.is_dir():
        raise RuntimeError(f"Selected checkpoint is missing: {checkpoint}")
    similar_previous = [
        row for row in records
        if row["epoch"] < selected["epoch"]
        and abs(row["accuracy"] - selected["accuracy"]) <= 0.02 + 1e-12
        and abs(row["macro_f1"] - selected["macro_f1"]) <= 0.02 + 1e-12
    ]
    previous = similar_previous[-1] if similar_previous else None
    after = [row for row in records if row["epoch"] > selected["epoch"]]
    return {
        "rule": "accuracy within 0.02 of maximum, then macro-F1, then minimum class F1",
        "maximum_accuracy": highest_accuracy,
        "candidate_epochs": [row["epoch"] for row in candidates],
        "selected_epoch": selected["epoch"],
        "selected_checkpoint": str(checkpoint),
        "selected_metrics": selected,
        "selected_validation_loss": selected["validation_loss"],
        "most_recent_similar_previous": (
            {
                "epoch": previous["epoch"],
                "validation_loss": previous["validation_loss"],
                "selected_minus_previous_validation_loss": (
                    selected["validation_loss"] - previous["validation_loss"]
                ),
            } if previous else None
        ),
        "validation_loss_increased_after_selected_epoch": any(
            row["validation_loss"] > selected["validation_loss"] + 1e-12 for row in after
        ),
        "maximum_post_selection_validation_loss_increase": (
            max(row["validation_loss"] for row in after) - selected["validation_loss"]
            if after else 0.0
        ),
    }


def _prepare_run(config: ExperimentConfig, resume: bool) -> tuple[bool, str | None]:
    summary_path = config.run_dir / "training_summary_v2.json"
    if summary_path.is_file():
        if not resume:
            raise FileExistsError(f"Completed run exists; use --resume to skip it: {config.run_dir}")
        return True, None
    if not config.run_dir.exists():
        config.run_dir.mkdir(parents=True, exist_ok=False)
        write_json_new(config.run_dir / "run_config_v2.json", config.as_dict())
        return False, None
    config_path = config.run_dir / "run_config_v2.json"
    if not config_path.is_file() or read_json(config_path) != config.as_dict():
        raise RuntimeError(f"Existing incomplete run has a different configuration: {config.run_dir}")
    artifacts = [path for path in config.run_dir.rglob("*") if path.is_file()]
    if len(artifacts) > 1 and not resume:
        raise FileExistsError(f"Incomplete run exists; use --resume: {config.run_dir}")
    checkpoint = get_last_checkpoint(str(config.checkpoint_dir)) if config.checkpoint_dir.exists() else None
    return False, checkpoint


def run_experiment(config: ExperimentConfig, resume: bool) -> dict[str, Any]:
    completed, resume_checkpoint = _prepare_run(config, resume)
    if completed:
        print(f"Skipping completed {config.run_name}")
        return read_json(config.run_dir / "training_summary_v2.json")
    started_perf = time.perf_counter()
    started_at = datetime.now(timezone.utc)
    train_rows, validation_rows = load_fixed_holdout()
    model, tokenizer, arguments = build_model_and_arguments(config)
    train_dataset = prepare_dataset(train_rows, tokenizer, MAX_LENGTH)
    validation_dataset = prepare_dataset(validation_rows, tokenizer, MAX_LENGTH)
    preprocess_logits, compute_metrics, extract = metric_functions(tokenizer)
    trainer = LabelSmoothedClassWeightedTrainer(
        model=model,
        args=arguments,
        train_dataset=train_dataset,
        eval_dataset=validation_dataset,
        data_collator=CausalLMDataCollator(tokenizer),
        compute_metrics=compute_metrics,
        preprocess_logits_for_metrics=preprocess_logits,
        class_weights=CLASS_WEIGHTS,
        callbacks=[EpochArtifactCallback(config.run_dir, started_perf)],
    )
    trainer.train(resume_from_checkpoint=resume_checkpoint)
    records = load_epoch_records(config.run_dir)
    selection = select_best_checkpoint(records, config.checkpoint_dir)
    trainer._load_from_checkpoint(selection["selected_checkpoint"])
    prediction = trainer.predict(validation_dataset, metric_key_prefix="validation_selected")
    scored = extract(prediction.predictions, prediction.label_ids)
    validation_predictions = []
    for original, result in zip(validation_rows, scored):
        if original["label"] != result["gold"]:
            raise RuntimeError("Validation prediction order mismatch.")
        validation_predictions.append({"pmid": original["pmid"], **result})
    finished_at = datetime.now(timezone.utc)
    summary = {
        **config.as_dict(),
        "epoch_metrics": records,
        "checkpoint_selection": selection,
        "parameter_counts": {
            "total": sum(parameter.numel() for parameter in model.parameters()),
            "trainable": sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad),
        },
        "maximum_gpu_allocated_gb": max(row["gpu_peak_allocated_gb"] for row in records),
        "maximum_gpu_reserved_gb": max(row["gpu_peak_reserved_gb"] for row in records),
        "timing": {
            "started_at_utc": started_at.isoformat(),
            "finished_at_utc": finished_at.isoformat(),
            "total_wall_seconds": time.perf_counter() - started_perf,
            "trainer_train_runtime_seconds": next((
                float(row["train_runtime"]) for row in reversed(trainer.state.log_history)
                if "train_runtime" in row
            ), None),
        },
    }
    write_json_once_or_validate(config.run_dir / "trainer_log_history_v2.json", trainer.state.log_history)
    write_json_once_or_validate(config.run_dir / "validation_predictions_v2.json", validation_predictions)
    write_json_once_or_validate(config.run_dir / "training_summary_v2.json", summary)
    del trainer, model, tokenizer, train_dataset, validation_dataset
    gc.collect()
    torch.cuda.empty_cache()
    return summary


AGGREGATE_KEYS = (
    "accuracy", "macro_f1", "weighted_f1", "minimum_class_f1", "validation_loss"
)


def select_learning_rate(method: str, summaries: list[dict[str, Any]]) -> dict[str, Any]:
    by_lr = {}
    for lr in LEARNING_RATES:
        rows = [row for row in summaries if row["learning_rate"] == lr]
        if len(rows) != len(SEEDS):
            raise RuntimeError("Each LR requires three completed seeds.")
        selected_metrics = [row["checkpoint_selection"]["selected_metrics"] for row in rows]
        stats = {}
        for key in AGGREGATE_KEYS:
            values = [metric[key] for metric in selected_metrics]
            stats[f"{key}_mean"] = statistics.fmean(values)
            stats[f"{key}_sample_std"] = statistics.stdev(values)
        for label in LABELS:
            values = [metric["per_class_f1"][label] for metric in selected_metrics]
            stats[f"{label}_f1_mean"] = statistics.fmean(values)
            stats[f"{label}_f1_sample_std"] = statistics.stdev(values)
        by_lr[learning_rate_name(lr)] = stats
    selected_name, selected_stats = max(by_lr.items(), key=lambda item: (
        item[1]["macro_f1_mean"], item[1]["accuracy_mean"],
        -item[1]["macro_f1_sample_std"], -float(item[0])
    ))
    selected_lr = next(lr for lr in LEARNING_RATES if learning_rate_name(lr) == selected_name)
    selected_runs = sorted(
        [row for row in summaries if row["learning_rate"] == selected_lr],
        key=lambda row: row["seed"],
    )
    selection = {
        "version": VERSION,
        "method": method,
        "selection_data": "validation only; test data was not loaded",
        "selection_rule": (
            "highest seed-mean macro-F1, then mean accuracy, then lower macro-F1 "
            "sample standard deviation, then lower LR"
        ),
        "by_learning_rate": by_lr,
        "selected_learning_rate": selected_lr,
        "selected_statistics": selected_stats,
        "selected_seed_checkpoints": {
            str(row["seed"]): row["checkpoint_selection"]["selected_checkpoint"]
            for row in selected_runs
        },
    }
    method_dir = method_output_dir(method)
    write_json_once_or_validate(
        method_dir / "validation_summary" / "learning_rate_selection_v2.json", selection
    )
    best_dir = method_dir / "best_checkpoints"
    best_dir.mkdir(parents=True, exist_ok=True)
    links = {}
    for row in selected_runs:
        seed = int(row["seed"])
        target = Path(row["checkpoint_selection"]["selected_checkpoint"]).resolve()
        link = best_dir / f"seed{seed}_best_checkpoint_v2"
        relative_target = os.path.relpath(target, start=best_dir)
        if link.is_symlink():
            if os.readlink(link) != relative_target:
                raise RuntimeError(f"Existing best-checkpoint link differs: {link}")
        elif link.exists():
            raise FileExistsError(f"Best-checkpoint path already exists: {link}")
        else:
            link.symlink_to(relative_target, target_is_directory=True)
        links[str(seed)] = {
            "link": str(link), "target": str(target),
            "selected_epoch": row["checkpoint_selection"]["selected_epoch"],
        }
    write_json_once_or_validate(best_dir / "best_checkpoints_manifest_v2.json", {
        "version": VERSION, "method": method,
        "selected_learning_rate": selected_lr, "checkpoints": links,
    })
    return selection


def _load_test_model(method: str, checkpoint: Path):
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("v2 final testing requires BF16 CUDA support.")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    if method == "lora":
        base = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.bfloat16)
        model = PeftModel.from_pretrained(base, checkpoint)
    else:
        model = AutoModelForCausalLM.from_pretrained(checkpoint, dtype=torch.bfloat16)
    model.to("cuda").eval()
    return model, tokenizer


def score_test_checkpoint(method: str, checkpoint: Path, rows: list[dict[str, Any]]):
    started = time.perf_counter()
    model, tokenizer = _load_test_model(method, checkpoint)
    ordered_ids = [label_token_ids(tokenizer)[label] for label in LABELS]
    dataset = prepare_dataset(rows, tokenizer, MAX_LENGTH)
    loader = DataLoader(dataset, batch_size=EVAL_BATCH_SIZE, shuffle=False,
                        collate_fn=CausalLMDataCollator(tokenizer))
    predictions = []
    offset = 0
    with torch.inference_mode():
        for batch in loader:
            labels = batch.pop("labels")
            batch.pop("class_index")
            inputs = {key: value.to("cuda") for key, value in batch.items()}
            scores = model(**inputs).logits[:, :-1, ordered_ids].float().cpu()
            targets = labels[:, 1:]
            for index in range(labels.shape[0]):
                positions = torch.nonzero(targets[index] != IGNORE_INDEX, as_tuple=False).flatten()
                if not positions.numel():
                    raise RuntimeError("Test sample has no answer token.")
                class_scores = scores[index, int(positions[0])]
                probabilities = torch.softmax(class_scores, dim=0)
                original = rows[offset]
                predictions.append({
                    "pmid": original["pmid"], "gold": original["label"],
                    "prediction": LABELS[int(torch.argmax(probabilities))],
                    "class_probabilities": {
                        label: float(probabilities[i]) for i, label in enumerate(LABELS)
                    },
                    "class_logits": {
                        label: float(class_scores[i]) for i, label in enumerate(LABELS)
                    },
                })
                offset += 1
    metrics = calculate_metrics(
        [row["gold"] for row in predictions], [row["prediction"] for row in predictions]
    )
    elapsed = time.perf_counter() - started
    del model, tokenizer, dataset, loader
    gc.collect()
    torch.cuda.empty_cache()
    return predictions, metrics, elapsed


def soft_vote(seed_predictions: list[list[dict[str, Any]]]):
    results = []
    for examples in zip(*seed_predictions):
        first = examples[0]
        if any((row["pmid"], row["gold"]) != (first["pmid"], first["gold"]) for row in examples):
            raise RuntimeError("Seed predictions have inconsistent ordering.")
        probabilities = {
            label: statistics.fmean(row["class_probabilities"][label] for row in examples)
            for label in LABELS
        }
        results.append({
            "pmid": first["pmid"], "gold": first["gold"],
            "prediction": max(LABELS, key=lambda label: probabilities[label]),
            "mean_class_probabilities": probabilities,
        })
    return results, calculate_metrics(
        [row["gold"] for row in results], [row["prediction"] for row in results]
    )


def run_final_test(method: str, selection: dict[str, Any], resume: bool) -> dict[str, Any]:
    train, validation = load_fixed_holdout()
    test_rows = load_final_test(train, validation)
    method_dir = method_output_dir(method)
    individual_dir = method_dir / "test_individual"
    voting_dir = method_dir / "test_soft_voting"
    individual_dir.mkdir(parents=True, exist_ok=True)
    voting_dir.mkdir(parents=True, exist_ok=True)
    selected_lr = float(selection["selected_learning_rate"])
    all_predictions, individual = [], {}
    for seed in SEEDS:
        prediction_path = individual_dir / f"seed{seed}_test_predictions_v2.json"
        metric_path = individual_dir / f"seed{seed}_test_metrics_v2.json"
        if prediction_path.exists() and metric_path.exists() and resume:
            predictions, result = read_json(prediction_path), read_json(metric_path)
        elif prediction_path.exists() or metric_path.exists():
            raise FileExistsError(f"Partial test output exists; use --resume: seed {seed}")
        else:
            checkpoint = Path(selection["selected_seed_checkpoints"][str(seed)])
            predictions, metrics, elapsed = score_test_checkpoint(method, checkpoint, test_rows)
            result = {
                "version": VERSION, "method": method, "seed": seed,
                "selected_learning_rate": selected_lr, "checkpoint": str(checkpoint),
                "test_data": "pubmedqa_official/data/test_set.json",
                "inference_wall_seconds": elapsed, "metrics": metrics,
            }
            write_json_new(prediction_path, predictions)
            write_json_new(metric_path, result)
        all_predictions.append(predictions)
        individual[str(seed)] = result
    voting_predictions, voting_metrics = soft_vote(all_predictions)
    voting_summary = {
        "version": VERSION, "method": method, "selected_learning_rate": selected_lr,
        "seeds": list(SEEDS),
        "rule": "equal-weight mean of per-model softmax class probabilities",
        "metrics": voting_metrics,
    }
    write_json_once_or_validate(voting_dir / "soft_voting_predictions_v2.json", voting_predictions)
    write_json_once_or_validate(voting_dir / "soft_voting_metrics_v2.json", voting_summary)
    return {"method": method, "selected_learning_rate": selected_lr,
            "individual": individual, "soft_voting": voting_summary}


def write_final_comparison(test_results: dict[str, Any]) -> None:
    write_json_once_or_validate(OUTPUT_ROOT / "comparison" / "final_test_comparison_v2.json", {
        "version": VERSION, "test_data": "pubmedqa_official/data/test_set.json",
        "results": test_results,
    })


def load_selection(method: str) -> dict[str, Any]:
    path = method_output_dir(method) / "validation_summary" / "learning_rate_selection_v2.json"
    if not path.is_file():
        raise FileNotFoundError(f"Complete validation selection first: {path}")
    return read_json(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=("lora", "full", "all"))
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--run-grid", action="store_true")
    actions.add_argument("--test-only", action="store_true")
    actions.add_argument("--compare-only", action="store_true")
    parser.add_argument("--resume", action="store_true",
                        help="Skip completed work and resume the latest incomplete checkpoint.")
    args = parser.parse_args()
    if not args.compare_only and args.method is None:
        parser.error("--method is required unless --compare-only is used.")
    return args


def main() -> None:
    args = parse_args()
    if args.compare_only:
        from compare_v2 import generate_v1_v2_comparison
        generate_v1_v2_comparison(resume=args.resume)
        return
    methods = ("lora", "full") if args.method == "all" else (args.method,)
    if args.run_grid:
        selections = {}
        for method in methods:
            summaries = [
                run_experiment(ExperimentConfig(method, seed, lr), args.resume)
                for seed in SEEDS for lr in LEARNING_RATES
            ]
            selections[method] = select_learning_rate(method, summaries)
    else:
        selections = {method: load_selection(method) for method in methods}
    test_results = {
        method: run_final_test(method, selections[method], args.resume) for method in methods
    }
    if args.method == "all":
        write_final_comparison(test_results)
        from compare_v2 import generate_v1_v2_comparison
        generate_v1_v2_comparison(resume=args.resume)


if __name__ == "__main__":
    main()
