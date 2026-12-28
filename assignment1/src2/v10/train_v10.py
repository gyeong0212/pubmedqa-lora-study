"""Run all v10 class-token experiments, validation selection, and final testing."""

from __future__ import annotations

import argparse
import csv
import gc
import io
import os
import random
import re
import statistics
import time
import traceback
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
    EarlyStoppingCallback,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)
from transformers.trainer_utils import get_last_checkpoint

from config_v10 import (
    CLASS_WEIGHTS,
    EARLY_STOPPING_PATIENCE,
    EARLY_STOPPING_THRESHOLD,
    EPOCHS,
    EVAL_BATCH_SIZE,
    GRADIENT_ACCUMULATION_STEPS,
    LABELS,
    LABEL_SMOOTHING,
    LAYER_LR_GROUPS,
    LORA_ALPHA,
    LORA_DROPOUT,
    LORA_R,
    LORA_TARGET_MODULES,
    MAX_GRAD_NORM,
    MAX_LENGTH,
    MODEL_NAME,
    NON_LAYER_LR_MULTIPLIER,
    OUTPUT_ROOT,
    SEEDS,
    SELECTION_ACCURACY_WINDOW,
    SELECTION_SCORE_TOLERANCE,
    TRAIN_BATCH_SIZE,
    VERSION,
    WARMUP_STEPS,
    WEIGHT_DECAY,
    ExperimentConfig,
    learning_rate_name,
    learning_rates_for_method,
    method_output_dir,
    smoothing_name,
)
from data_v10 import (
    IGNORE_INDEX,
    ClassTokenCollator,
    load_final_test,
    load_fixed_holdout,
    prepare_dataset,
    read_json,
    validate_label_tokens,
    write_json_new,
    write_json_once_or_validate,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def require_single_bf16_gpu() -> None:
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("v10 requires one BF16-capable CUDA GPU.")
    if torch.cuda.device_count() != 1 or int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise RuntimeError("Expose exactly one GPU so effective batch size remains 1×8=8.")


def selection_score(metrics: dict[str, Any]) -> float:
    return (
        0.4 * float(metrics["accuracy"])
        + 0.4 * float(metrics["macro_f1"])
        + 0.2 * float(metrics["minimum_class_f1"])
    )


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
            "precision": precision, "recall": recall, "f1": f1,
            "support": support, "predicted_count": predicted_count,
        }
    total = len(gold)
    result = {
        "accuracy": sum(confusion[i][i] for i in range(len(LABELS))) / total,
        "macro_f1": statistics.fmean(per_class[label]["f1"] for label in LABELS),
        "weighted_f1": sum(
            per_class[label]["f1"] * per_class[label]["support"] for label in LABELS
        ) / total,
        "minimum_class_f1": min(per_class[label]["f1"] for label in LABELS),
        "balanced_accuracy": statistics.fmean(
            per_class[label]["recall"] for label in LABELS
        ),
        "per_class": per_class,
        "confusion_matrix_labels": list(LABELS),
        "confusion_matrix": confusion,
        "num_samples": total,
    }
    result["selection_score"] = selection_score(result)
    return result


class FullVocabularyOneTokenTrainer(Trainer):
    """Full-vocabulary CE at one position with smoothing only among class tokens."""

    def __init__(self, *args, class_token_ids, class_weights, smoothing, **kwargs):
        self.class_token_ids = tuple(class_token_ids[label] for label in LABELS)
        self.class_weight_values = tuple(class_weights[label] for label in LABELS)
        self.smoothing = float(smoothing)
        super().__init__(*args, **kwargs)

    def create_optimizer(self, model=None):
        """Create AdamW groups split by layer LR and weight-decay eligibility."""
        optimizer_model = self.model if model is None else model
        if self.optimizer is not None:
            return self.optimizer

        decay_parameters = set(self.get_decay_parameter_names(optimizer_model))
        grouped: dict[tuple[float, bool], list[torch.nn.Parameter]] = {}
        for name, parameter in optimizer_model.named_parameters():
            if not parameter.requires_grad:
                continue
            key = (layer_lr_multiplier(name), name in decay_parameters)
            grouped.setdefault(key, []).append(parameter)
        if not grouped:
            raise RuntimeError("No trainable parameters were found.")

        optimizer_groups = [
            {
                "params": parameters,
                "lr": self.args.learning_rate * multiplier,
                "weight_decay": self.args.weight_decay if use_decay else 0.0,
            }
            for (multiplier, use_decay), parameters in sorted(grouped.items())
        ]
        optimizer_class, optimizer_kwargs = self.get_optimizer_cls_and_kwargs(
            self.args, optimizer_model
        )
        optimizer_kwargs = dict(optimizer_kwargs)
        optimizer_kwargs.pop("params", None)
        optimizer_kwargs.pop("model", None)
        optimizer_kwargs.pop("optimizer_dict", None)
        self.optimizer = optimizer_class(optimizer_groups, **optimizer_kwargs)
        return self.optimizer

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs["labels"]
        targets = inputs["class_index"]
        model_inputs = {
            key: value for key, value in inputs.items()
            if key not in {"labels", "class_index"}
        }
        outputs = model(**model_inputs)
        shifted_labels = labels[:, 1:]
        valid = shifted_labels.ne(IGNORE_INDEX)
        if bool((valid.sum(dim=1) != 1).any()):
            raise ValueError("v10 requires exactly one supervised class token per sample.")
        positions = valid.to(torch.int64).argmax(dim=1)
        row_indices = torch.arange(labels.shape[0], device=labels.device)
        target_logits = outputs.logits[:, :-1, :][row_indices, positions].float()
        target_token_ids = shifted_labels[row_indices, positions]
        expected_token_ids = torch.tensor(
            self.class_token_ids, device=targets.device, dtype=target_token_ids.dtype
        )[targets]
        if bool((target_token_ids != expected_token_ids).any()):
            raise ValueError("class_index and supervised class token do not match.")
        log_probabilities = F.log_softmax(target_logits, dim=-1)
        correct_log_probabilities = log_probabilities.gather(
            1, target_token_ids.unsqueeze(1)
        ).squeeze(1)
        smoothing = self.smoothing if model.training else 0.0
        class_log_probabilities = log_probabilities[:, list(self.class_token_ids)]
        other_class_log_probabilities = (
            class_log_probabilities.sum(dim=1)
            - class_log_probabilities.gather(1, targets.unsqueeze(1)).squeeze(1)
        ) / (len(self.class_token_ids) - 1)
        sample_losses = -(
            (1.0 - smoothing) * correct_log_probabilities
            + smoothing * other_class_log_probabilities
        )
        if model.training:
            weights = torch.tensor(
                self.class_weight_values,
                device=sample_losses.device,
                dtype=sample_losses.dtype,
            )[targets]
            # Deliberately do not divide by the observed weight sum. With the
            # required microbatch size of one, doing so would cancel maybe=1.5.
            loss = (sample_losses * weights).mean()
        else:
            loss = sample_losses.mean()
        return (loss, outputs) if return_outputs else loss


_LAYER_PATTERN = re.compile(r"(?:^|\.)layers\.(\d+)\.")


def layer_lr_multiplier(parameter_name: str) -> float:
    match = _LAYER_PATTERN.search(parameter_name)
    if match is None:
        return NON_LAYER_LR_MULTIPLIER
    layer_index = int(match.group(1))
    for group in LAYER_LR_GROUPS:
        if group["start"] <= layer_index <= group["end"]:
            return float(group["multiplier"])
    raise ValueError(f"Transformer layer index is outside the configured groups: {layer_index}")


def layerwise_parameter_summary(model, base_learning_rate: float) -> list[dict[str, Any]]:
    groups: dict[float, dict[str, int]] = {}
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        multiplier = layer_lr_multiplier(name)
        values = groups.setdefault(multiplier, {"parameter_tensors": 0, "parameters": 0})
        values["parameter_tensors"] += 1
        values["parameters"] += parameter.numel()
    return [
        {
            "multiplier": multiplier,
            "learning_rate": base_learning_rate * multiplier,
            **groups[multiplier],
        }
        for multiplier in sorted(groups)
    ]


def metric_functions(token_ids: dict[str, int]):
    ordered_ids = [token_ids[label] for label in LABELS]
    inverse_ids = {token_id: label for label, token_id in token_ids.items()}

    def preprocess_logits(logits, labels):
        if isinstance(logits, tuple):
            logits = logits[0]
        return logits[:, :-1, ordered_ids]

    def extract(predictions, label_ids):
        scores = np.asarray(predictions)
        shifted_labels = np.asarray(label_ids)[:, 1:]
        rows = []
        for row_scores, row_labels in zip(scores, shifted_labels):
            positions = np.flatnonzero(row_labels != IGNORE_INDEX)
            if len(positions) != 1:
                raise ValueError("Expected exactly one class target.")
            position = int(positions[0])
            gold_token = int(row_labels[position])
            if gold_token not in inverse_ids:
                raise ValueError("Supervised token is not a registered class token.")
            logits = np.asarray(row_scores[position], dtype=np.float64)
            probabilities = np.exp(logits - logits.max())
            probabilities /= probabilities.sum()
            rows.append({
                "gold": inverse_ids[gold_token],
                "prediction": LABELS[int(np.argmax(probabilities))],
                "class_logits": {label: float(logits[i]) for i, label in enumerate(LABELS)},
                "class_probabilities": {
                    label: float(probabilities[i]) for i, label in enumerate(LABELS)
                },
            })
        return rows

    def compute_metrics(evaluation):
        rows = extract(evaluation.predictions, evaluation.label_ids)
        metrics = calculate_metrics(
            [row["gold"] for row in rows], [row["prediction"] for row in rows]
        )
        result = {
            key: metrics[key] for key in (
                "accuracy", "macro_f1", "weighted_f1", "minimum_class_f1",
                "balanced_accuracy", "selection_score",
            )
        }
        for label in LABELS:
            result[f"{label}_f1"] = metrics["per_class"][label]["f1"]
            result[f"actual_{label}"] = metrics["per_class"][label]["support"]
            result[f"predicted_{label}"] = metrics["per_class"][label]["predicted_count"]
        for gi, gold in enumerate(LABELS):
            for pi, predicted in enumerate(LABELS):
                result[f"cm_{gold}_{predicted}"] = metrics["confusion_matrix"][gi][pi]
        return result

    return preprocess_logits, compute_metrics, extract


def _latest_training_log(history, epoch):
    rows = [
        row for row in history
        if "loss" in row and "eval_loss" not in row
        and int(round(float(row.get("epoch", 0)))) == epoch
    ]
    return rows[-1] if rows else {}


class EpochArtifactCallback(TrainerCallback):
    def __init__(self, run_dir: Path, started_perf: float):
        self.directory = run_dir / "epoch_results_v10"
        self.started_perf = started_perf
        self.training_started = started_perf
        self.previous = started_perf

    def on_train_begin(self, args, state, control, **kwargs):
        now = time.perf_counter()
        self.training_started = self.previous = now
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        return control

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        now = time.perf_counter()
        epoch = int(round(float(state.epoch)))
        train_log = _latest_training_log(state.log_history, epoch)
        values = {
            key.removeprefix("eval_"): float(value)
            for key, value in (metrics or {}).items()
            if isinstance(value, (int, float, np.number))
        }
        record = {
            "version": VERSION, "epoch": epoch, "optimizer_step": int(state.global_step),
            "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
            "train_loss": float(train_log.get("loss", float("nan"))),
            "validation_loss": values["loss"],
            **{key: values[key] for key in (
                "accuracy", "macro_f1", "weighted_f1", "minimum_class_f1",
                "balanced_accuracy", "selection_score",
            )},
            "per_class_f1": {label: values[f"{label}_f1"] for label in LABELS},
            "actual_class_counts": {label: int(values[f"actual_{label}"]) for label in LABELS},
            "predicted_class_counts": {
                label: int(values[f"predicted_{label}"]) for label in LABELS
            },
            "confusion_matrix_labels": list(LABELS),
            "confusion_matrix": [
                [int(values[f"cm_{gold}_{pred}"]) for pred in LABELS] for gold in LABELS
            ],
            "gradient_norm": float(train_log.get("grad_norm", float("nan"))),
            "learning_rate": float(train_log.get("learning_rate", float("nan"))),
            "gpu_peak_allocated_gb": (
                torch.cuda.max_memory_allocated() / 1024**3 if torch.cuda.is_available() else 0.0
            ),
            "gpu_peak_reserved_gb": (
                torch.cuda.max_memory_reserved() / 1024**3 if torch.cuda.is_available() else 0.0
            ),
            "epoch_wall_seconds": now - self.previous,
            "training_elapsed_seconds": now - self.training_started,
            "total_elapsed_seconds": now - self.started_perf,
            "expected_checkpoint": str(Path(args.output_dir) / f"checkpoint-{state.global_step}"),
        }
        path = self.directory / f"epoch_{epoch:02d}_evaluation_v10.json"
        if not path.exists():
            write_json_new(path, record)
        self.previous = now
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        return control


def _write_text_once(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_text(encoding="utf-8") != text:
            raise RuntimeError(f"Existing text differs; refusing to overwrite: {path}")
        return
    with path.open("x", encoding="utf-8", newline="") as handle:
        handle.write(text)


def _write_epoch_csv(run_dir: Path, records: list[dict[str, Any]]) -> None:
    buffer = io.StringIO()
    fields = [
        "epoch", "optimizer_step", "train_loss", "validation_loss", "accuracy",
        "macro_f1", "weighted_f1", "minimum_class_f1", "balanced_accuracy",
        "selection_score", "yes_f1", "no_f1", "maybe_f1", "gradient_norm",
        "learning_rate", "gpu_peak_allocated_gb", "gpu_peak_reserved_gb",
        "epoch_wall_seconds", "training_elapsed_seconds", "total_elapsed_seconds",
        "actual_yes", "actual_no", "actual_maybe",
        "predicted_yes", "predicted_no", "predicted_maybe",
        "cm_yes_yes", "cm_yes_no", "cm_yes_maybe",
        "cm_no_yes", "cm_no_no", "cm_no_maybe",
        "cm_maybe_yes", "cm_maybe_no", "cm_maybe_maybe",
    ]
    writer = csv.DictWriter(buffer, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    for row in records:
        writer.writerow({
            **{
                key: row[key] for key in fields
                if key not in {
                    "yes_f1", "no_f1", "maybe_f1",
                    "actual_yes", "actual_no", "actual_maybe",
                    "predicted_yes", "predicted_no", "predicted_maybe",
                    "cm_yes_yes", "cm_yes_no", "cm_yes_maybe",
                    "cm_no_yes", "cm_no_no", "cm_no_maybe",
                    "cm_maybe_yes", "cm_maybe_no", "cm_maybe_maybe",
                }
            },
            **{f"{label}_f1": row["per_class_f1"][label] for label in LABELS},
            **{f"actual_{label}": row["actual_class_counts"][label] for label in LABELS},
            **{
                f"predicted_{label}": row["predicted_class_counts"][label]
                for label in LABELS
            },
            **{
                f"cm_{gold}_{predicted}": row["confusion_matrix"][gi][pi]
                for gi, gold in enumerate(LABELS)
                for pi, predicted in enumerate(LABELS)
            },
        })
    _write_text_once(run_dir / "epoch_metrics_v10.csv", buffer.getvalue())


def build_model_and_arguments(config: ExperimentConfig):
    require_single_bf16_gpu()
    set_seed(config.seed)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    train_rows, _ = load_fixed_holdout()
    token_validation = validate_label_tokens(tokenizer, train_rows[0])
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.bfloat16)
    model.config.use_cache = False
    if config.method == "lora":
        model = get_peft_model(model, LoraConfig(
            task_type=TaskType.CAUSAL_LM, r=LORA_R, lora_alpha=LORA_ALPHA,
            lora_dropout=LORA_DROPOUT, target_modules=list(LORA_TARGET_MODULES),
            bias="none",
        ))
        model.enable_input_require_grads()
    args = TrainingArguments(
        output_dir=str(config.checkpoint_dir), num_train_epochs=EPOCHS,
        per_device_train_batch_size=TRAIN_BATCH_SIZE,
        per_device_eval_batch_size=EVAL_BATCH_SIZE,
        gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
        learning_rate=config.learning_rate, optim="adamw_torch",
        lr_scheduler_type="linear", warmup_steps=WARMUP_STEPS,
        weight_decay=WEIGHT_DECAY, max_grad_norm=MAX_GRAD_NORM,
        eval_strategy="epoch", save_strategy="epoch", logging_strategy="epoch",
        save_total_limit=None, load_best_model_at_end=True,
        metric_for_best_model="selection_score", greater_is_better=True, bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False}, report_to="none",
        seed=config.seed, data_seed=config.seed, remove_unused_columns=False,
    )
    return model, tokenizer, args, token_validation


def load_epoch_records(run_dir: Path):
    rows = [
        read_json(path)
        for path in sorted((run_dir / "epoch_results_v10").glob("epoch_*_evaluation_v10.json"))
    ]
    expected_epochs = list(range(1, len(rows) + 1))
    if not rows or len(rows) > EPOCHS or [row["epoch"] for row in rows] != expected_epochs:
        raise RuntimeError("Expected one to five contiguous completed epoch records.")
    return rows


def select_checkpoint(records, checkpoint_dir: Path):
    maximum_accuracy = max(row["accuracy"] for row in records)
    accuracy_candidates = [
        row for row in records
        if row["accuracy"] + 1e-12 >= maximum_accuracy - SELECTION_ACCURACY_WINDOW
    ]
    best_score = max(row["selection_score"] for row in accuracy_candidates)
    score_candidates = [
        row for row in accuracy_candidates
        if best_score - row["selection_score"] < SELECTION_SCORE_TOLERANCE
    ]
    selected = min(score_candidates, key=lambda row: (row["validation_loss"], row["epoch"]))
    checkpoint = checkpoint_dir / f"checkpoint-{selected['optimizer_step']}"
    if not checkpoint.is_dir():
        raise RuntimeError(f"Selected checkpoint missing: {checkpoint}")
    return {
        "formula": "0.4*accuracy + 0.4*macro_f1 + 0.2*minimum_class_f1",
        "maximum_accuracy": maximum_accuracy,
        "accuracy_window": SELECTION_ACCURACY_WINDOW,
        "accuracy_candidate_epochs": [row["epoch"] for row in accuracy_candidates],
        "maximum_candidate_selection_score": best_score,
        "score_tolerance": SELECTION_SCORE_TOLERANCE,
        "near_score_candidate_epochs": [row["epoch"] for row in score_candidates],
        "tie_breakers": "lower validation loss, then earlier epoch",
        "selected_epoch": selected["epoch"],
        "selected_checkpoint": str(checkpoint),
        "selected_metrics": selected,
    }


def _prepare_run(config: ExperimentConfig, resume: bool):
    summary = config.run_dir / "training_summary_v10.json"
    if summary.is_file():
        if not resume:
            raise FileExistsError(f"Completed run exists; use --resume: {config.run_name}")
        return True, None
    if not config.run_dir.exists():
        config.run_dir.mkdir(parents=True, exist_ok=False)
        write_json_new(config.run_dir / "run_config_v10.json", config.as_dict())
    else:
        path = config.run_dir / "run_config_v10.json"
        if not path.is_file() or read_json(path) != config.as_dict():
            raise RuntimeError(f"Incomplete run configuration differs: {config.run_dir}")
        if not resume and any(p.is_file() for p in config.run_dir.rglob("*") if p != path):
            raise FileExistsError(f"Incomplete run exists; use --resume: {config.run_name}")
    if config.checkpoint_dir.exists() and not resume and any(config.checkpoint_dir.iterdir()):
        raise FileExistsError(
            f"Incomplete checkpoints exist; use --resume: {config.checkpoint_dir}"
        )
    checkpoint = get_last_checkpoint(str(config.checkpoint_dir)) if config.checkpoint_dir.exists() else None
    return False, checkpoint


def run_experiment(config: ExperimentConfig, resume: bool):
    completed, resume_checkpoint = _prepare_run(config, resume)
    if completed:
        print(f"Skipping completed {config.run_name}")
        return read_json(config.run_dir / "training_summary_v10.json")
    started_perf, started_at = time.perf_counter(), datetime.now(timezone.utc)
    train_rows, validation_rows = load_fixed_holdout()
    model, tokenizer, arguments, token_validation = build_model_and_arguments(config)
    token_ids = token_validation["token_ids"]
    write_json_once_or_validate(config.run_dir / "label_token_ids_v10.json", {
        "version": VERSION, "model": MODEL_NAME, **token_validation,
    })
    train_data = prepare_dataset(train_rows, tokenizer, MAX_LENGTH, token_ids)
    validation_data = prepare_dataset(validation_rows, tokenizer, MAX_LENGTH, token_ids)
    preprocess_logits, compute_metrics, extract = metric_functions(token_ids)
    trainer = FullVocabularyOneTokenTrainer(
        model=model, args=arguments, train_dataset=train_data, eval_dataset=validation_data,
        data_collator=ClassTokenCollator(tokenizer), compute_metrics=compute_metrics,
        preprocess_logits_for_metrics=preprocess_logits, class_token_ids=token_ids,
        class_weights=CLASS_WEIGHTS, smoothing=LABEL_SMOOTHING,
        callbacks=[
            EpochArtifactCallback(config.run_dir, started_perf),
            EarlyStoppingCallback(
                early_stopping_patience=EARLY_STOPPING_PATIENCE,
                early_stopping_threshold=EARLY_STOPPING_THRESHOLD,
            ),
        ],
    )
    trainer.train(resume_from_checkpoint=resume_checkpoint)
    records = load_epoch_records(config.run_dir)
    _write_epoch_csv(config.run_dir, records)
    checkpoint_selection = select_checkpoint(records, config.checkpoint_dir)
    trainer._load_from_checkpoint(checkpoint_selection["selected_checkpoint"])
    prediction = trainer.predict(validation_data, metric_key_prefix="validation_selected")
    scored = extract(prediction.predictions, prediction.label_ids)
    validation_predictions = []
    for original, result in zip(validation_rows, scored):
        if original["label"] != result["gold"]:
            raise RuntimeError("Validation prediction order mismatch.")
        validation_predictions.append({"pmid": original["pmid"], **result})
    finished_at = datetime.now(timezone.utc)
    summary = {
        **config.as_dict(), "label_token_ids": token_ids,
        "epoch_metrics": records, "checkpoint_selection": checkpoint_selection,
        "parameter_counts": {
            "total": sum(parameter.numel() for parameter in model.parameters()),
            "trainable": sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad),
        },
        "layerwise_trainable_parameter_groups": layerwise_parameter_summary(
            model, config.learning_rate
        ),
        "completed_epochs": len(records),
        "stopped_early": len(records) < EPOCHS,
        "maximum_gpu_allocated_gb": max(row["gpu_peak_allocated_gb"] for row in records),
        "maximum_gpu_reserved_gb": max(row["gpu_peak_reserved_gb"] for row in records),
        "timing": {
            "started_at_utc": started_at.isoformat(), "finished_at_utc": finished_at.isoformat(),
            "total_wall_seconds": time.perf_counter() - started_perf,
            "trainer_train_runtime_seconds": next((
                float(row["train_runtime"]) for row in reversed(trainer.state.log_history)
                if "train_runtime" in row
            ), None),
        },
    }
    write_json_once_or_validate(config.run_dir / "trainer_log_history_v10.json", trainer.state.log_history)
    write_json_once_or_validate(config.run_dir / "validation_predictions_v10.json", validation_predictions)
    write_json_once_or_validate(config.run_dir / "training_summary_v10.json", summary)
    del trainer, model, tokenizer, train_data, validation_data
    gc.collect()
    torch.cuda.empty_cache()
    return summary


def _record_failure(config: ExperimentConfig, error: BaseException) -> None:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    write_json_new(OUTPUT_ROOT / "failures" / f"{stamp}_{config.run_name}.json", {
        "version": VERSION, "run": config.run_name,
        "error_type": type(error).__name__, "error": str(error),
        "traceback": traceback.format_exc(),
    })


def run_method_grid(method: str, resume: bool):
    summaries = []
    for seed in SEEDS:
        for lr in learning_rates_for_method(method):
            config = ExperimentConfig(method, seed, lr)
            try:
                summaries.append(run_experiment(config, resume))
            except Exception as error:
                _record_failure(config, error)
                raise
    return summaries


AGGREGATE_KEYS = (
    "accuracy", "macro_f1", "weighted_f1", "minimum_class_f1",
    "balanced_accuracy", "validation_loss", "selection_score",
)


def soft_vote(prediction_sets: list[list[dict[str, Any]]], include_seed_probabilities=False):
    if len(prediction_sets) != len(SEEDS):
        raise ValueError("Soft voting requires exactly three seed prediction sets.")
    results = []
    for examples in zip(*prediction_sets):
        first = examples[0]
        if any((row["pmid"], row["gold"]) != (first["pmid"], first["gold"]) for row in examples):
            raise RuntimeError("Seed prediction ordering differs.")
        means = {
            label: statistics.fmean(row["class_probabilities"][label] for row in examples)
            for label in LABELS
        }
        result = {
            "pmid": first["pmid"], "gold": first["gold"],
            "prediction": max(LABELS, key=lambda label: means[label]),
            "mean_class_probabilities": means,
        }
        if include_seed_probabilities:
            result["seed_class_probabilities"] = {
                str(seed): examples[index]["class_probabilities"]
                for index, seed in enumerate(SEEDS)
            }
        results.append(result)
    metrics = calculate_metrics(
        [row["gold"] for row in results], [row["prediction"] for row in results]
    )
    return results, metrics


def select_hyperparameters(method: str, summaries: list[dict[str, Any]]):
    method_dir = method_output_dir(method)
    validation_dir = method_dir / "validation_summary"
    settings = []
    for lr in learning_rates_for_method(method):
        runs = sorted([
            row for row in summaries if row["learning_rate"] == lr
        ], key=lambda row: row["seed"])
        if len(runs) != len(SEEDS):
            raise RuntimeError("Every learning rate needs three completed seeds.")
        selected = [row["checkpoint_selection"]["selected_metrics"] for row in runs]
        aggregate = {}
        for key in AGGREGATE_KEYS:
            values = [row[key] for row in selected]
            aggregate[f"{key}_mean"] = statistics.fmean(values)
            aggregate[f"{key}_sample_std"] = statistics.stdev(values)
        for label in LABELS:
            values = [row["per_class_f1"][label] for row in selected]
            aggregate[f"{label}_f1_mean"] = statistics.fmean(values)
            aggregate[f"{label}_f1_sample_std"] = statistics.stdev(values)
        prediction_sets = [
            read_json(
                ExperimentConfig(method, int(row["seed"]), lr).run_dir
                / "validation_predictions_v10.json"
            )
            for row in runs
        ]
        ensemble_predictions, ensemble_metrics = soft_vote(prediction_sets)
        name = f"lr{learning_rate_name(lr)}_ls{smoothing_name(LABEL_SMOOTHING)}"
        write_json_once_or_validate(
            validation_dir / f"validation_soft_voting_{name}_v10.json",
            {"version": VERSION, "method": method, "learning_rate": lr,
             "label_smoothing": LABEL_SMOOTHING, "metrics": ensemble_metrics,
             "predictions": ensemble_predictions},
        )
        settings.append({
            "name": name, "learning_rate": lr, "label_smoothing": LABEL_SMOOTHING,
            "seed_statistics": aggregate, "validation_ensemble_metrics": ensemble_metrics,
            "seed_best_checkpoints": {
                str(row["seed"]): row["checkpoint_selection"]["selected_checkpoint"]
                for row in runs
            },
            "seed_selected_epochs": {
                str(row["seed"]): row["checkpoint_selection"]["selected_epoch"]
                for row in runs
            },
        })
    best_mean_accuracy = max(row["seed_statistics"]["accuracy_mean"] for row in settings)
    accuracy_candidates = [
        row for row in settings
        if row["seed_statistics"]["accuracy_mean"] + 1e-12
        >= best_mean_accuracy - SELECTION_ACCURACY_WINDOW
    ]
    best_ensemble_score = max(
        row["validation_ensemble_metrics"]["selection_score"] for row in accuracy_candidates
    )
    ensemble_candidates = [
        row for row in accuracy_candidates
        if best_ensemble_score - row["validation_ensemble_metrics"]["selection_score"]
        < SELECTION_SCORE_TOLERANCE
    ]
    best_seed_score = max(
        row["seed_statistics"]["selection_score_mean"] for row in ensemble_candidates
    )
    seed_score_candidates = [
        row for row in ensemble_candidates
        if best_seed_score - row["seed_statistics"]["selection_score_mean"]
        < SELECTION_SCORE_TOLERANCE
    ]
    chosen = min(seed_score_candidates, key=lambda row: (
        row["seed_statistics"]["validation_loss_mean"], row["learning_rate"],
    ))
    result = {
        "version": VERSION, "method": method,
        "selection_data": "validation only; final test was not loaded",
        "selection_rules": {
            "mean_accuracy_window": SELECTION_ACCURACY_WINDOW,
            "ensemble_selection_score_tolerance": SELECTION_SCORE_TOLERANCE,
            "order": [
                "seed mean accuracy within 0.02 of best",
                "validation soft-voting selection score",
                "seed mean selection score when within 0.005",
                "lower validation loss", "lower learning rate",
            ],
        },
        "all_settings": settings,
        "accuracy_candidate_settings": [row["name"] for row in accuracy_candidates],
        "ensemble_score_candidate_settings": [row["name"] for row in ensemble_candidates],
        "seed_score_candidate_settings": [row["name"] for row in seed_score_candidates],
        "selected_setting": chosen,
    }
    write_json_once_or_validate(
        validation_dir / "hyperparameter_selection_v10.json", result
    )
    best_dir = method_dir / "best_checkpoints"
    best_dir.mkdir(parents=True, exist_ok=True)
    links = {}
    for seed in SEEDS:
        target = Path(chosen["seed_best_checkpoints"][str(seed)]).resolve()
        link = best_dir / f"seed{seed}_best_checkpoint_v10"
        relative = os.path.relpath(target, start=best_dir)
        if link.is_symlink():
            if os.readlink(link) != relative:
                raise RuntimeError(f"Best checkpoint link differs: {link}")
        elif link.exists():
            raise FileExistsError(f"Best checkpoint path exists: {link}")
        else:
            link.symlink_to(relative, target_is_directory=True)
        links[str(seed)] = {"link": str(link), "target": str(target)}
    write_json_once_or_validate(best_dir / "best_checkpoints_manifest_v10.json", {
        "version": VERSION, "method": method,
        "learning_rate": chosen["learning_rate"],
        "label_smoothing": chosen["label_smoothing"], "checkpoints": links,
    })
    return result


def all_configurations(method: str):
    return [
        ExperimentConfig(method, seed, lr)
        for seed in SEEDS for lr in learning_rates_for_method(method)
    ]


def verify_all_6_completed() -> None:
    missing = []
    for method in ("lora", "full"):
        for config in all_configurations(method):
            if not (config.run_dir / "training_summary_v10.json").is_file():
                missing.append(config.run_name.replace("v10_", f"{method}_"))
    if missing:
        raise RuntimeError(
            "Final test is blocked until all 6 runs complete. Missing: " + ", ".join(missing)
        )


def _load_test_model(method, checkpoint, token_ids):
    require_single_bf16_gpu()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    train, _ = load_fixed_holdout()
    observed = validate_label_tokens(tokenizer, train[0])["token_ids"]
    if observed != token_ids:
        raise RuntimeError("Test-time class token IDs differ from training.")
    if method == "lora":
        base = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.bfloat16)
        model = PeftModel.from_pretrained(base, checkpoint)
    else:
        model = AutoModelForCausalLM.from_pretrained(checkpoint, dtype=torch.bfloat16)
    model.to("cuda").eval()
    return model, tokenizer


def score_test_checkpoint(method, checkpoint, rows, token_ids):
    started = time.perf_counter()
    model, tokenizer = _load_test_model(method, checkpoint, token_ids)
    dataset = prepare_dataset(rows, tokenizer, MAX_LENGTH, token_ids)
    loader = DataLoader(
        dataset, batch_size=EVAL_BATCH_SIZE, shuffle=False,
        collate_fn=ClassTokenCollator(tokenizer),
    )
    ordered_ids = [token_ids[label] for label in LABELS]
    predictions, offset = [], 0
    with torch.inference_mode():
        for batch in loader:
            labels = batch.pop("labels")
            batch.pop("class_index")
            inputs = {key: value.to("cuda") for key, value in batch.items()}
            class_scores = model(**inputs).logits[:, :-1, ordered_ids].float().cpu()
            shifted = labels[:, 1:]
            for index in range(labels.shape[0]):
                positions = torch.nonzero(shifted[index] != IGNORE_INDEX, as_tuple=False).flatten()
                if positions.numel() != 1:
                    raise RuntimeError("Test sample must have one class position.")
                logits = class_scores[index, int(positions[0])]
                probabilities = torch.softmax(logits, dim=0)
                original = rows[offset]
                predictions.append({
                    "pmid": original["pmid"], "gold": original["label"],
                    "prediction": LABELS[int(torch.argmax(probabilities))],
                    "class_logits": {label: float(logits[i]) for i, label in enumerate(LABELS)},
                    "class_probabilities": {
                        label: float(probabilities[i]) for i, label in enumerate(LABELS)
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


def _mean_std(values):
    return {"mean": statistics.fmean(values), "sample_std": statistics.stdev(values)}


def run_final_test(method: str, selection: dict[str, Any], resume: bool):
    verify_all_6_completed()
    train, validation = load_fixed_holdout()
    test_rows = load_final_test(train, validation)
    chosen = selection["selected_setting"]
    method_dir = method_output_dir(method)
    individual_dir = method_dir / "test_individual"
    voting_dir = method_dir / "test_soft_voting"
    individual_dir.mkdir(parents=True, exist_ok=True)
    voting_dir.mkdir(parents=True, exist_ok=True)
    predictions_by_seed, results = [], {}
    for seed in SEEDS:
        prediction_path = individual_dir / f"seed{seed}_test_predictions_v10.json"
        metric_path = individual_dir / f"seed{seed}_test_metrics_v10.json"
        if prediction_path.exists() and metric_path.exists() and resume:
            predictions, result = read_json(prediction_path), read_json(metric_path)
        elif prediction_path.exists() or metric_path.exists():
            raise FileExistsError(f"Test output exists for seed {seed}; use --resume.")
        else:
            config = ExperimentConfig(method, seed, chosen["learning_rate"])
            summary = read_json(config.run_dir / "training_summary_v10.json")
            checkpoint = Path(chosen["seed_best_checkpoints"][str(seed)])
            predictions, metrics, elapsed = score_test_checkpoint(
                method, checkpoint, test_rows, summary["label_token_ids"]
            )
            result = {
                "version": VERSION, "method": method, "seed": seed,
                "learning_rate": chosen["learning_rate"],
                "label_smoothing": chosen["label_smoothing"],
                "checkpoint": str(checkpoint), "inference_wall_seconds": elapsed,
                "metrics": metrics,
            }
            write_json_new(prediction_path, predictions)
            write_json_new(metric_path, result)
        predictions_by_seed.append(predictions)
        results[str(seed)] = result
    summary_keys = (
        "accuracy", "macro_f1", "weighted_f1", "minimum_class_f1",
        "balanced_accuracy", "selection_score",
    )
    seed_summary = {
        key: _mean_std([results[str(seed)]["metrics"][key] for seed in SEEDS])
        for key in summary_keys
    }
    for label in LABELS:
        seed_summary[f"{label}_f1"] = _mean_std([
            results[str(seed)]["metrics"]["per_class"][label]["f1"] for seed in SEEDS
        ])
    write_json_once_or_validate(individual_dir / "seed_summary_v10.json", {
        "version": VERSION, "method": method, "statistics": seed_summary,
    })
    voting_started = time.perf_counter()
    voting_predictions, voting_metrics = soft_vote(
        predictions_by_seed, include_seed_probabilities=True
    )
    voting_result = {
        "version": VERSION, "method": method,
        "learning_rate": chosen["learning_rate"],
        "label_smoothing": chosen["label_smoothing"], "seeds": list(SEEDS),
        "rule": "equal mean of three models' 3-class softmax probabilities",
        "model_inference_wall_seconds_sum": sum(
            results[str(seed)]["inference_wall_seconds"] for seed in SEEDS
        ),
        "voting_wall_seconds": time.perf_counter() - voting_started,
        "metrics": voting_metrics,
    }
    write_json_once_or_validate(voting_dir / "soft_voting_predictions_v10.json", voting_predictions)
    write_json_once_or_validate(voting_dir / "soft_voting_metrics_v10.json", voting_result)
    return {
        "method": method, "selected_setting": chosen,
        "individual": results, "seed_summary": seed_summary, "soft_voting": voting_result,
    }


def load_all_summaries(method: str):
    rows = []
    for config in all_configurations(method):
        path = config.run_dir / "training_summary_v10.json"
        if not path.is_file():
            raise FileNotFoundError(f"Missing completed run: {path}")
        rows.append(read_json(path))
    return rows


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=("lora", "full", "all"), default="all")
    parser.add_argument("--run-grid", action="store_true")
    parser.add_argument("--run-test", action="store_true")
    parser.add_argument("--test-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if sum((args.run_grid, args.test_only)) != 1:
        parser.error("Choose exactly one of --run-grid or --test-only.")
    if args.run_test and (not args.run_grid or args.method != "all"):
        parser.error("--run-test requires --method all --run-grid.")
    if args.test_only and args.method != "all":
        parser.error("Final testing requires --method all so all 6 runs are verified.")
    return args


def main() -> None:
    args = parse_args()
    methods = ("lora", "full") if args.method == "all" else (args.method,)
    if args.run_grid:
        summaries = {method: run_method_grid(method, args.resume) for method in methods}
        if not args.run_test:
            for method in methods:
                select_hyperparameters(method, summaries[method])
            return
    else:
        verify_all_6_completed()
        summaries = {method: load_all_summaries(method) for method in methods}
    if args.run_test or args.test_only:
        verify_all_6_completed()
        selections = {
            method: select_hyperparameters(method, summaries[method]) for method in methods
        }
        tests = {
            method: run_final_test(method, selections[method], args.resume) for method in methods
        }
        write_json_once_or_validate(OUTPUT_ROOT / "comparison" / "final_test_v10.json", {
            "version": VERSION, "results": tests,
        })


if __name__ == "__main__":
    main()
