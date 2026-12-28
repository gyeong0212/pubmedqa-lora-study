"""Run v4-compatible ContextDrop v6 training, selection, and final testing."""

from __future__ import annotations

import argparse
import csv
import gc
import io
import os
import random
import statistics
import time
import traceback
from collections import Counter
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

from config_v6 import (
    CLASS_WEIGHTS,
    EXPERIMENTS,
    EPOCHS,
    EVAL_BATCH_SIZE,
    GRADIENT_ACCUMULATION_STEPS,
    LABELS,
    LABEL_SMOOTHING,
    LAMBDA_CONSISTENCY,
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
    SELECTION_ACCURACY_WINDOW,
    SELECTION_SCORE_TOLERANCE,
    TRAIN_BATCH_SIZE,
    VERSION,
    WARMUP_STEPS,
    WEIGHT_DECAY,
    ExperimentConfig,
    experiment_output_dir,
    learning_rate_name,
    method_output_dir,
    smoothing_name,
)
from data_v6 import (
    IGNORE_INDEX,
    ClassTokenCollator,
    deterministic_contextdrop,
    distribution,
    load_final_test,
    load_fixed_holdout,
    prepare_dataset,
    prepare_contextdrop_dataset,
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
        raise RuntimeError("v6 requires one BF16-capable CUDA GPU.")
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


class LossTracker:
    """Accumulate training loss components until the next epoch evaluation."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.full_sum = self.drop_sum = self.classification_sum = 0.0
        self.consistency_sum = self.total_sum = 0.0
        self.full_count = self.drop_count = self.classification_count = 0
        self.consistency_count = self.step_count = 0
        self.sample_count = self.applied_count = 0
        self.sections: Counter[str] = Counter()

    def update(
        self, full_loss: torch.Tensor, drop_loss: torch.Tensor | None,
        consistency_loss: torch.Tensor | None, classification_loss: torch.Tensor,
        total_loss: torch.Tensor,
        applied: torch.Tensor | None, section_labels: list[str] | None,
    ) -> None:
        batch_size = int(full_loss.numel())
        self.full_sum += float(full_loss.detach().sum().cpu())
        self.full_count += batch_size
        self.classification_sum += float(classification_loss.detach().sum().cpu())
        self.classification_count += batch_size
        self.total_sum += float(total_loss.detach().cpu())
        self.step_count += 1
        self.sample_count += batch_size
        if applied is None:
            return
        mask = applied.detach().bool()
        applied_count = int(mask.sum().cpu())
        self.applied_count += applied_count
        if applied_count and drop_loss is not None and consistency_loss is not None:
            self.drop_sum += float(drop_loss.detach()[mask].sum().cpu())
            self.drop_count += applied_count
            self.consistency_sum += float(consistency_loss.detach()[mask].sum().cpu())
            self.consistency_count += applied_count
            if section_labels is not None:
                selected = mask.cpu().tolist()
                for include, section in zip(selected, section_labels):
                    if include:
                        self.sections[section] += 1

    @staticmethod
    def _mean(total: float, count: int) -> float:
        return total / count if count else 0.0

    def snapshot_and_reset(self) -> dict[str, Any]:
        result = {
            "full_view_classification_loss": self._mean(self.full_sum, self.full_count),
            "dropped_view_classification_loss": self._mean(self.drop_sum, self.drop_count),
            "classification_loss": self._mean(
                self.classification_sum, self.classification_count
            ),
            "consistency_loss": self._mean(self.consistency_sum, self.consistency_count),
            "tracked_total_loss": self._mean(self.total_sum, self.step_count),
            "contextdrop_applied_ratio": self._mean(self.applied_count, self.sample_count),
            "contextdrop_applied_count": self.applied_count,
            "contextdrop_seen_count": self.sample_count,
            "removed_section_counts": dict(sorted(self.sections.items())),
        }
        self.reset()
        return result


class V4ContextDropTrainer(Trainer):
    """v4 full-vocabulary one-token CE plus ContextDrop JS consistency."""

    def __init__(
        self, *args, class_token_ids, loss_tracker, **kwargs,
    ):
        self.class_token_ids = tuple(class_token_ids[label] for label in LABELS)
        self.class_weight_values = tuple(CLASS_WEIGHTS[label] for label in LABELS)
        self.loss_tracker = loss_tracker
        super().__init__(*args, **kwargs)

    def _position_logits(self, outputs, labels, targets):
        shifted_labels = labels[:, 1:]
        valid = shifted_labels.ne(IGNORE_INDEX)
        if bool((valid.sum(dim=1) != 1).any()):
            raise ValueError("v6 requires exactly one supervised class token per sample.")
        positions = valid.to(torch.int64).argmax(dim=1)
        rows = torch.arange(labels.shape[0], device=labels.device)
        supervised = shifted_labels[rows, positions]
        expected = torch.tensor(
            self.class_token_ids, device=targets.device, dtype=supervised.dtype
        )[targets]
        if bool((supervised != expected).any()):
            raise ValueError("class_index and supervised class token do not match.")
        return outputs.logits[:, :-1, :][rows, positions].float(), supervised

    def _classification_losses(
        self, full_vocabulary_logits, target_token_ids, targets, training: bool
    ):
        log_probabilities = F.log_softmax(full_vocabulary_logits, dim=-1)
        correct_log_probabilities = log_probabilities.gather(
            1, target_token_ids.unsqueeze(1)
        ).squeeze(1)
        smoothing = LABEL_SMOOTHING if training else 0.0
        class_log_probabilities = log_probabilities[:, list(self.class_token_ids)]
        other_class_log_probabilities = (
            class_log_probabilities.sum(dim=1)
            - class_log_probabilities.gather(1, targets.unsqueeze(1)).squeeze(1)
        ) / (len(self.class_token_ids) - 1)
        losses = -(
            (1.0 - smoothing) * correct_log_probabilities
            + smoothing * other_class_log_probabilities
        )
        if training:
            weights = torch.tensor(
                self.class_weight_values, device=losses.device, dtype=losses.dtype
            )
            losses = losses * weights[targets]
        return losses

    @staticmethod
    def _js_losses(first_logits, second_logits):
        log_first = F.log_softmax(first_logits, dim=-1)
        log_second = F.log_softmax(second_logits, dim=-1)
        first = log_first.exp()
        second = log_second.exp()
        mixture = 0.5 * (first + second)
        log_mixture = mixture.clamp_min(torch.finfo(mixture.dtype).tiny).log()
        return 0.5 * (
            (first * (log_first - log_mixture)).sum(dim=-1)
            + (second * (log_second - log_mixture)).sum(dim=-1)
        )

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs.pop("labels")
        targets = inputs.pop("class_index")
        dropped_input_ids = inputs.pop("dropped_input_ids", None)
        dropped_attention_mask = inputs.pop("dropped_attention_mask", None)
        dropped_labels = inputs.pop("dropped_labels", None)
        applied = inputs.pop("contextdrop_applied", None)
        section_labels = inputs.pop("dropped_section_label", None)

        outputs = model(**inputs)
        full_vocabulary_logits, target_token_ids = self._position_logits(
            outputs, labels, targets
        )
        full_class_logits = full_vocabulary_logits[:, list(self.class_token_ids)]
        full_losses = self._classification_losses(
            full_vocabulary_logits, target_token_ids, targets, model.training
        )
        drop_losses = consistency_losses = None
        classification = full_losses
        sample_losses = classification

        if model.training:
            if any(value is None for value in (
                dropped_input_ids, dropped_attention_mask, dropped_labels, applied,
            )):
                raise ValueError("ContextDrop training batch is incomplete.")
            if bool(applied.any()):
                dropped_outputs = model(
                    input_ids=dropped_input_ids, attention_mask=dropped_attention_mask
                )
                drop_vocabulary_logits, drop_target_token_ids = self._position_logits(
                    dropped_outputs, dropped_labels, targets
                )
                drop_class_logits = drop_vocabulary_logits[:, list(self.class_token_ids)]
                drop_losses = self._classification_losses(
                    drop_vocabulary_logits, drop_target_token_ids, targets, True
                )
                consistency_losses = self._js_losses(full_class_logits, drop_class_logits)
                mask = applied.to(dtype=full_losses.dtype)
                classification = full_losses + mask * (0.5 * (drop_losses - full_losses))
                sample_losses = (
                    classification + mask * LAMBDA_CONSISTENCY * consistency_losses
                )

        loss = sample_losses.mean()
        if model.training:
            self.loss_tracker.update(
                full_losses, drop_losses, consistency_losses, classification, loss,
                applied, section_labels
            )
        return (loss, outputs) if return_outputs else loss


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
            result[f"{label}_precision"] = metrics["per_class"][label]["precision"]
            result[f"{label}_recall"] = metrics["per_class"][label]["recall"]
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
    def __init__(self, run_dir: Path, started_perf: float, loss_tracker: LossTracker):
        self.directory = run_dir / "epoch_results_v6"
        self.started_perf = started_perf
        self.loss_tracker = loss_tracker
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
        training_components = self.loss_tracker.snapshot_and_reset()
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
            "per_class_precision": {
                label: values[f"{label}_precision"] for label in LABELS
            },
            "per_class_recall": {label: values[f"{label}_recall"] for label in LABELS},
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
            **training_components,
        }
        path = self.directory / f"epoch_{epoch:02d}_evaluation_v6.json"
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
        "selection_score", "yes_f1", "no_f1", "maybe_f1",
        "yes_precision", "no_precision", "maybe_precision",
        "yes_recall", "no_recall", "maybe_recall",
        "full_view_classification_loss", "dropped_view_classification_loss",
        "classification_loss", "consistency_loss", "tracked_total_loss",
        "contextdrop_applied_ratio",
        "contextdrop_applied_count", "contextdrop_seen_count", "removed_section_counts",
        "gradient_norm",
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
                    "yes_precision", "no_precision", "maybe_precision",
                    "yes_recall", "no_recall", "maybe_recall",
                    "removed_section_counts",
                    "actual_yes", "actual_no", "actual_maybe",
                    "predicted_yes", "predicted_no", "predicted_maybe",
                    "cm_yes_yes", "cm_yes_no", "cm_yes_maybe",
                    "cm_no_yes", "cm_no_no", "cm_no_maybe",
                    "cm_maybe_yes", "cm_maybe_no", "cm_maybe_maybe",
                }
            },
            **{f"{label}_f1": row["per_class_f1"][label] for label in LABELS},
            **{
                f"{label}_precision": row["per_class_precision"][label] for label in LABELS
            },
            **{f"{label}_recall": row["per_class_recall"][label] for label in LABELS},
            "removed_section_counts": str(row["removed_section_counts"]),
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
    _write_text_once(run_dir / "epoch_metrics_v6.csv", buffer.getvalue())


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
        save_total_limit=None, load_best_model_at_end=False, bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False}, report_to="none",
        seed=config.seed, data_seed=config.seed, remove_unused_columns=False,
    )
    return model, tokenizer, args, token_validation


def load_epoch_records(run_dir: Path):
    rows = [
        read_json(path)
        for path in sorted((run_dir / "epoch_results_v6").glob("epoch_*_evaluation_v6.json"))
    ]
    if len(rows) != EPOCHS or [row["epoch"] for row in rows] != list(range(1, EPOCHS + 1)):
        raise RuntimeError("Expected four complete epoch records.")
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
    summary = config.run_dir / "training_summary_v6.json"
    if summary.is_file():
        if not resume:
            raise FileExistsError(f"Completed run exists; use --resume: {config.run_name}")
        existing = read_json(summary)
        expected = config.as_dict()
        if any(existing.get(key) != value for key, value in expected.items()):
            raise RuntimeError(f"Completed run configuration differs: {config.run_dir}")
        checkpoint = Path(existing["checkpoint_selection"]["selected_checkpoint"])
        if len(existing.get("epoch_metrics", [])) != EPOCHS or not checkpoint.is_dir():
            raise RuntimeError(f"Completed run artifacts are incomplete: {config.run_dir}")
        return True, None
    if not config.run_dir.exists():
        config.run_dir.mkdir(parents=True, exist_ok=False)
        write_json_new(config.run_dir / "run_config_v6.json", config.as_dict())
    else:
        path = config.run_dir / "run_config_v6.json"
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
        return read_json(config.run_dir / "training_summary_v6.json")
    started_perf, started_at = time.perf_counter(), datetime.now(timezone.utc)
    train_rows, validation_rows = load_fixed_holdout()
    model, tokenizer, arguments, token_validation = build_model_and_arguments(config)
    token_ids = token_validation["token_ids"]
    write_json_once_or_validate(config.run_dir / "label_token_ids_v6.json", {
        "version": VERSION, "model": MODEL_NAME, **token_validation,
    })
    train_class_counts = distribution(train_rows)
    train_data = prepare_contextdrop_dataset(
        train_rows, tokenizer, MAX_LENGTH, token_ids, config.seed
    )
    validation_data = prepare_dataset(validation_rows, tokenizer, MAX_LENGTH, token_ids)
    preprocess_logits, compute_metrics, extract = metric_functions(token_ids)
    loss_tracker = LossTracker()
    trainer = V4ContextDropTrainer(
        model=model, args=arguments, train_dataset=train_data, eval_dataset=validation_data,
        data_collator=ClassTokenCollator(tokenizer), compute_metrics=compute_metrics,
        preprocess_logits_for_metrics=preprocess_logits, class_token_ids=token_ids,
        loss_tracker=loss_tracker,
        callbacks=[EpochArtifactCallback(config.run_dir, started_perf, loss_tracker)],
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
        "label_token_diagnostics": token_validation["diagnostics"],
        "train_class_counts": train_class_counts,
        "epoch_metrics": records, "checkpoint_selection": checkpoint_selection,
        "parameter_counts": {
            "total": sum(parameter.numel() for parameter in model.parameters()),
            "trainable": sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad),
        },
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
    write_json_once_or_validate(config.run_dir / "trainer_log_history_v6.json", trainer.state.log_history)
    write_json_once_or_validate(config.run_dir / "validation_predictions_v6.json", validation_predictions)
    write_json_once_or_validate(config.run_dir / "training_summary_v6.json", summary)
    del trainer, model, tokenizer, train_data, validation_data
    gc.collect()
    torch.cuda.empty_cache()
    return summary


def _record_failure(config: ExperimentConfig, error: BaseException) -> None:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    write_json_new(OUTPUT_ROOT / "failures" / f"{stamp}_{config.run_name}.json", {
        "version": VERSION, "method": config.method, "experiment": config.experiment,
        "run": config.run_name,
        "error_type": type(error).__name__, "error": str(error),
        "traceback": traceback.format_exc(),
    })


def run_method_grid(method: str, experiments: tuple[str, ...], resume: bool):
    summaries = []
    for experiment in experiments:
        for seed in SEEDS:
            for lr in LEARNING_RATES:
                config = ExperimentConfig(method, experiment, seed, lr)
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


def select_hyperparameters(
    method: str, experiment: str, summaries: list[dict[str, Any]]
):
    experiment_dir = experiment_output_dir(method, experiment)
    validation_dir = experiment_dir / "validation_summary"
    settings = []
    for lr in LEARNING_RATES:
        runs = sorted([
            row for row in summaries
            if row["experiment"] == experiment and row["learning_rate"] == lr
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
        for measure in ("precision", "recall"):
            values = [row[f"per_class_{measure}"]["maybe"] for row in selected]
            aggregate[f"maybe_{measure}_mean"] = statistics.fmean(values)
            aggregate[f"maybe_{measure}_sample_std"] = statistics.stdev(values)
        prediction_sets = [
            read_json(
                ExperimentConfig(method, experiment, int(row["seed"]), lr).run_dir
                / "validation_predictions_v6.json"
            )
            for row in runs
        ]
        ensemble_predictions, ensemble_metrics = soft_vote(prediction_sets)
        name = f"lr{learning_rate_name(lr)}_ls{smoothing_name(LABEL_SMOOTHING)}"
        write_json_once_or_validate(
            validation_dir / f"validation_soft_voting_{name}_v6.json",
            {"version": VERSION, "method": method, "experiment": experiment,
             "learning_rate": lr,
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
        "version": VERSION, "method": method, "experiment": experiment,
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
        validation_dir / "hyperparameter_selection_v6.json", result
    )
    best_dir = experiment_dir / "best_checkpoints"
    best_dir.mkdir(parents=True, exist_ok=True)
    links = {}
    for seed in SEEDS:
        target = Path(chosen["seed_best_checkpoints"][str(seed)]).resolve()
        link = best_dir / f"seed{seed}_best_checkpoint_v6"
        relative = os.path.relpath(target, start=best_dir)
        if link.is_symlink():
            if os.readlink(link) != relative:
                raise RuntimeError(f"Best checkpoint link differs: {link}")
        elif link.exists():
            raise FileExistsError(f"Best checkpoint path exists: {link}")
        else:
            link.symlink_to(relative, target_is_directory=True)
        links[str(seed)] = {"link": str(link), "target": str(target)}
    write_json_once_or_validate(best_dir / "best_checkpoints_manifest_v6.json", {
        "version": VERSION, "method": method, "experiment": experiment,
        "learning_rate": chosen["learning_rate"],
        "label_smoothing": chosen["label_smoothing"], "checkpoints": links,
    })
    return result


def all_configurations(method: str, experiments=EXPERIMENTS):
    return [
        ExperimentConfig(method, experiment, seed, lr)
        for experiment in experiments for seed in SEEDS for lr in LEARNING_RATES
    ]


def verify_all_12_completed() -> None:
    missing = []
    for method in ("lora", "full"):
        for config in all_configurations(method):
            if not (config.run_dir / "training_summary_v6.json").is_file():
                missing.append(config.run_name.replace("v6_", f"{method}_"))
    if missing:
        raise RuntimeError(
            "Final test is blocked until all 12 runs complete. Missing: " + ", ".join(missing)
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


def _robustness_metrics(original, dropped, eligible_flags):
    if len(original) != len(dropped) or len(original) != len(eligible_flags):
        raise RuntimeError("Robustness predictions are misaligned.")

    def summarize(indices):
        original_subset = [original[index] for index in indices]
        dropped_subset = [dropped[index] for index in indices]
        if not indices:
            return {"sample_count": 0}
        original_metrics = calculate_metrics(
            [row["gold"] for row in original_subset],
            [row["prediction"] for row in original_subset],
        )
        dropped_metrics = calculate_metrics(
            [row["gold"] for row in dropped_subset],
            [row["prediction"] for row in dropped_subset],
        )
        return {
            "sample_count": len(indices),
            "prediction_consistency_rate": statistics.fmean(
                original[index]["prediction"] == dropped[index]["prediction"]
                for index in indices
            ),
            "mean_absolute_probability_change": {
                label: statistics.fmean(abs(
                    original[index]["mean_class_probabilities"][label]
                    - dropped[index]["mean_class_probabilities"][label]
                ) for index in indices)
                for label in LABELS
            },
            "original_metrics": original_metrics,
            "dropped_metrics": dropped_metrics,
            "changes": {
                "accuracy": dropped_metrics["accuracy"] - original_metrics["accuracy"],
                "macro_f1": dropped_metrics["macro_f1"] - original_metrics["macro_f1"],
                "maybe_f1": (
                    dropped_metrics["per_class"]["maybe"]["f1"]
                    - original_metrics["per_class"]["maybe"]["f1"]
                ),
            },
        }

    return {
        "all_samples": summarize(list(range(len(original)))),
        "eligible_samples_only": summarize([
            index for index, eligible in enumerate(eligible_flags) if eligible
        ]),
    }


def run_robustness_analysis(
    method, experiment, selection, test_rows, original_voting_predictions, resume
):
    directory = experiment_output_dir(method, experiment) / "test_soft_voting" / "robustness"
    directory.mkdir(parents=True, exist_ok=True)
    dropped_rows, eligible_flags, removed_sections = [], [], []
    for row in test_rows:
        dropped, applied, section = deterministic_contextdrop(row)
        dropped_rows.append(dropped)
        eligible_flags.append(applied)
        removed_sections.append(section)

    chosen = selection["selected_setting"]
    prediction_sets = []
    for seed in SEEDS:
        path = directory / f"seed{seed}_dropped_predictions_v6.json"
        if path.exists() and resume:
            predictions = read_json(path)
        elif path.exists():
            raise FileExistsError(f"Robustness output exists; use --resume: {path}")
        else:
            config = ExperimentConfig(method, experiment, seed, chosen["learning_rate"])
            summary = read_json(config.run_dir / "training_summary_v6.json")
            predictions, _, _ = score_test_checkpoint(
                method, Path(chosen["seed_best_checkpoints"][str(seed)]),
                dropped_rows, summary["label_token_ids"],
            )
            write_json_new(path, predictions)
        prediction_sets.append(predictions)
    dropped_voting, _ = soft_vote(prediction_sets, include_seed_probabilities=True)
    details = []
    for original, dropped, eligible, section in zip(
        original_voting_predictions, dropped_voting, eligible_flags, removed_sections
    ):
        details.append({
            "pmid": original["pmid"], "gold": original["gold"],
            "drop_eligible": eligible, "removed_section": section,
            "original_prediction": original["prediction"],
            "dropped_prediction": dropped["prediction"],
            "original_probabilities": original["mean_class_probabilities"],
            "dropped_probabilities": dropped["mean_class_probabilities"],
        })
    report = {
        "version": VERSION, "method": method, "experiment": experiment,
        "selection_independent": True,
        "drop_rule": "deterministically remove first eligible non-conclusion section",
        "removed_section_counts": dict(Counter(
            section for section in removed_sections if section is not None
        )),
        "metrics": _robustness_metrics(
            original_voting_predictions, dropped_voting, eligible_flags
        ),
    }
    write_json_once_or_validate(directory / "robustness_predictions_v6.json", details)
    write_json_once_or_validate(directory / "robustness_summary_v6.json", report)
    return report


def run_final_test(
    method: str, experiment: str, selection: dict[str, Any], resume: bool
):
    verify_all_12_completed()
    train, validation = load_fixed_holdout()
    test_rows = load_final_test(train, validation)
    chosen = selection["selected_setting"]
    experiment_dir = experiment_output_dir(method, experiment)
    individual_dir = experiment_dir / "test_individual"
    voting_dir = experiment_dir / "test_soft_voting"
    individual_dir.mkdir(parents=True, exist_ok=True)
    voting_dir.mkdir(parents=True, exist_ok=True)
    predictions_by_seed, results = [], {}
    for seed in SEEDS:
        prediction_path = individual_dir / f"seed{seed}_test_predictions_v6.json"
        metric_path = individual_dir / f"seed{seed}_test_metrics_v6.json"
        if prediction_path.exists() and metric_path.exists() and resume:
            predictions, result = read_json(prediction_path), read_json(metric_path)
        elif prediction_path.exists() or metric_path.exists():
            raise FileExistsError(f"Test output exists for seed {seed}; use --resume.")
        else:
            config = ExperimentConfig(method, experiment, seed, chosen["learning_rate"])
            summary = read_json(config.run_dir / "training_summary_v6.json")
            checkpoint = Path(chosen["seed_best_checkpoints"][str(seed)])
            predictions, metrics, elapsed = score_test_checkpoint(
                method, checkpoint, test_rows, summary["label_token_ids"]
            )
            result = {
                "version": VERSION, "method": method, "experiment": experiment,
                "seed": seed,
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
    for measure in ("precision", "recall"):
        seed_summary[f"maybe_{measure}"] = _mean_std([
            results[str(seed)]["metrics"]["per_class"]["maybe"][measure]
            for seed in SEEDS
        ])
    write_json_once_or_validate(individual_dir / "seed_summary_v6.json", {
        "version": VERSION, "method": method, "experiment": experiment,
        "statistics": seed_summary,
    })
    voting_started = time.perf_counter()
    voting_predictions, voting_metrics = soft_vote(
        predictions_by_seed, include_seed_probabilities=True
    )
    voting_result = {
        "version": VERSION, "method": method, "experiment": experiment,
        "learning_rate": chosen["learning_rate"],
        "label_smoothing": chosen["label_smoothing"], "seeds": list(SEEDS),
        "rule": "equal mean of three models' 3-class softmax probabilities",
        "model_inference_wall_seconds_sum": sum(
            results[str(seed)]["inference_wall_seconds"] for seed in SEEDS
        ),
        "voting_wall_seconds": time.perf_counter() - voting_started,
        "metrics": voting_metrics,
    }
    write_json_once_or_validate(voting_dir / "soft_voting_predictions_v6.json", voting_predictions)
    write_json_once_or_validate(voting_dir / "soft_voting_metrics_v6.json", voting_result)
    robustness = run_robustness_analysis(
        method, experiment, selection, test_rows, voting_predictions, resume
    )
    return {
        "method": method, "experiment": experiment, "selected_setting": chosen,
        "individual": results, "seed_summary": seed_summary, "soft_voting": voting_result,
        "robustness": robustness,
    }


def load_all_summaries(method: str):
    rows = []
    for config in all_configurations(method):
        path = config.run_dir / "training_summary_v6.json"
        if not path.is_file():
            raise FileNotFoundError(f"Missing completed run: {path}")
        summary = read_json(path)
        if any(summary.get(key) != value for key, value in config.as_dict().items()):
            raise RuntimeError(f"Completed run configuration differs: {path}")
        checkpoint = Path(summary["checkpoint_selection"]["selected_checkpoint"])
        if len(summary.get("epoch_metrics", [])) != EPOCHS or not checkpoint.is_dir():
            raise RuntimeError(f"Completed run artifacts are incomplete: {path}")
        rows.append(summary)
    return rows


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=("lora", "full", "all"), default="all")
    parser.add_argument(
        "--experiment", choices=(*EXPERIMENTS, "all"), default="all"
    )
    parser.add_argument("--run-grid", action="store_true")
    parser.add_argument("--run-test", action="store_true")
    parser.add_argument("--test-only", action="store_true")
    parser.add_argument("--compare-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if sum((args.run_grid, args.test_only, args.compare_only)) != 1:
        parser.error("Choose exactly one of --run-grid, --test-only, or --compare-only.")
    if args.run_test and (not args.run_grid or args.method != "all"):
        parser.error("--run-test requires --method all --run-grid.")
    if args.test_only and args.method != "all":
        parser.error("Final testing requires --method all so all 12 runs are verified.")
    if args.run_test and args.experiment != "all":
        parser.error("--run-test requires --experiment all.")
    if args.test_only and args.experiment != "all":
        parser.error("--test-only requires --experiment all.")
    return args


def main() -> None:
    args = parse_args()
    if args.compare_only:
        from compare_v6 import generate_all_comparisons
        generate_all_comparisons()
        return
    methods = ("lora", "full") if args.method == "all" else (args.method,)
    experiments = EXPERIMENTS if args.experiment == "all" else (args.experiment,)
    if args.run_grid:
        from verify_v6 import run_preflight
        run_preflight(load_tokenizer=True)
        summaries = {
            method: run_method_grid(method, experiments, args.resume) for method in methods
        }
        if not args.run_test:
            for method in methods:
                for experiment in experiments:
                    select_hyperparameters(method, experiment, summaries[method])
            return
    else:
        verify_all_12_completed()
        summaries = {method: load_all_summaries(method) for method in methods}
    if args.run_test or args.test_only:
        verify_all_12_completed()
        selections = {
            method: {
                experiment: select_hyperparameters(
                    method, experiment, summaries[method]
                )
                for experiment in EXPERIMENTS
            }
            for method in methods
        }
        tests = {
            method: {
                experiment: run_final_test(
                    method, experiment, selections[method][experiment], args.resume
                )
                for experiment in EXPERIMENTS
            }
            for method in methods
        }
        write_json_once_or_validate(OUTPUT_ROOT / "comparison" / "final_test_v6.json", {
            "version": VERSION, "results": tests,
        })
        from compare_v6 import generate_all_comparisons
        generate_all_comparisons()


if __name__ == "__main__":
    main()
