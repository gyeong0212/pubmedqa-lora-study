from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from datasets import Dataset
from peft import LoraConfig, TaskType
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    EarlyStoppingCallback,
    set_seed,
)
from trl import SFTConfig, SFTTrainer


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "pubmedqa" / "data"
LABELS = ("yes", "no", "maybe")


# ==================== EDIT HYPERPARAMETERS HERE ====================
@dataclass(frozen=True)
class ExperimentConfig:
    model_id: str = "Qwen/Qwen2.5-1.5B-Instruct"
    fold: int = 0
    seed: int = 42
    max_length: int = 1024

    num_train_epochs: int = 20
    train_batch_size: int = 4
    eval_batch_size: int = 4
    gradient_accumulation_steps: int = 4
    learning_rate: float = 2e-5
    optimizer: str = "adamw_torch"
    adam_beta1: float = 0.9
    adam_beta2: float = 0.999
    adam_epsilon: float = 1e-8
    weight_decay: float = 0.01
    lr_scheduler: str = "linear"
    warmup_ratio: float = 0.05
    max_grad_norm: float = 1.0
    logging_steps: int = 5
    label_smoothing: float = 0.0
    bf16: bool = True
    gradient_checkpointing: bool = False

    lora_target_modules: str | tuple[str, ...] = "all-linear"
    lora_layers_to_transform: tuple[int, ...] | None = None
    lora_layers_pattern: str | None = None
    lora_r: int = 32
    lora_alpha: int = 128
    lora_dropout: float = 0.05

    early_stopping_patience: int = 4
    early_stopping_threshold: float = 0.0
    selection_metric: str = "eval_accuracy"
    greater_is_better: bool = True


CONFIG = ExperimentConfig()
# ==================================================================


def read_examples(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as file:
        data = json.load(file)

    examples = []
    for pmid, sample in data.items():
        headings = sample["LABELS"]
        sections = sample["CONTEXTS"]
        if len(headings) != len(sections):
            raise ValueError(f"PMID {pmid}: section headings and texts differ in length")

        abstract = "\n".join(
            f"{heading}: {text}"
            for heading, text in zip(headings, sections)
            if heading.strip().casefold() not in {"conclusion", "conclusions"}
        )
        answer = sample["final_decision"].strip().lower()
        if answer not in LABELS:
            raise ValueError(f"PMID {pmid}: unsupported answer {answer!r}")

        user_message = (
            "Read the abstract and answer the research question.\n"
            "Output exactly one label: yes, no, or maybe.\n\n"
            f"Question:\n{sample['QUESTION']}\n\n"
            f"Abstract:\n{abstract}"
        )
        examples.append(
            {
                "pmid": pmid,
                "prompt": [{"role": "user", "content": user_message}],
                "answer": answer,
            }
        )
    return examples


def make_label_token_ids(tokenizer) -> tuple[list[int], int]:
    """Return each label's single token ID for constrained classification."""
    if tokenizer.eos_token_id is None:
        raise ValueError("The tokenizer must define an EOS token")

    label_token_ids = []
    for label in LABELS:
        answer_ids = tokenizer(label, add_special_tokens=False)["input_ids"]
        if len(answer_ids) != 1:
            raise ValueError(
                f"Expected {label!r} to be one token, but got {answer_ids}"
            )
        decoded = tokenizer.decode(
            answer_ids,
            skip_special_tokens=False,
            clean_up_tokenization_spaces=False,
        )
        if decoded != label:
            raise ValueError(
                f"Label token {answer_ids[0]} decodes to {decoded!r}, not {label!r}"
            )
        label_token_ids.append(answer_ids[0])

    if len(set(label_token_ids)) != len(LABELS):
        raise ValueError("The labels do not have distinct token IDs")

    print("Label token verification:")
    for label, token_id in zip(LABELS, label_token_ids):
        token = tokenizer.convert_ids_to_tokens(token_id)
        print(f"  {label}: one token, id={token_id}, token={token!r}")
    print(f"  assistant EOS: id={tokenizer.eos_token_id}")
    return label_token_ids, tokenizer.eos_token_id


def validate_splits(
    train_examples: list[dict[str, Any]],
    validation_examples: list[dict[str, Any]],
    test_examples: list[dict[str, Any]],
) -> None:
    splits = {
        "train": train_examples,
        "validation": validation_examples,
        "test": test_examples,
    }
    pmids: dict[str, set[str]] = {}
    print("Split verification:")
    for split_name, examples in splits.items():
        split_pmids = [example["pmid"] for example in examples]
        if len(split_pmids) != len(set(split_pmids)):
            duplicates = sorted(
                pmid for pmid, count in Counter(split_pmids).items() if count > 1
            )
            raise ValueError(f"Duplicate PMIDs within {split_name}: {duplicates}")
        pmids[split_name] = set(split_pmids)
        distribution = Counter(example["answer"] for example in examples)
        counts = ", ".join(f"{label}={distribution[label]}" for label in LABELS)
        print(f"  {split_name}: n={len(examples)}, {counts}")

    for left, right in (
        ("train", "validation"),
        ("train", "test"),
        ("validation", "test"),
    ):
        overlap = pmids[left] & pmids[right]
        if overlap:
            raise ValueError(
                f"PMID overlap between {left} and {right}: {sorted(overlap)}"
            )
        print(f"  {left}/{right} PMID overlap: 0")


def tokenize_examples(
    examples: list[dict[str, Any]],
    tokenizer,
    label_token_ids: list[int],
    eos_token_id: int,
) -> list[dict[str, list[int]]]:
    tokenized = []
    label_to_id = dict(zip(LABELS, label_token_ids))
    for example in examples:
        prompt_output = tokenizer.apply_chat_template(
            example["prompt"],
            tokenize=True,
            add_generation_prompt=True,
        )
        if isinstance(prompt_output, Mapping):
            prompt_ids = prompt_output["input_ids"]
        elif hasattr(prompt_output, "input_ids"):
            prompt_ids = prompt_output.input_ids
        else:
            prompt_ids = prompt_output
        if hasattr(prompt_ids, "tolist"):
            prompt_ids = prompt_ids.tolist()
        if prompt_ids and isinstance(prompt_ids[0], list):
            if len(prompt_ids) != 1:
                raise ValueError("Expected one tokenized prompt at a time")
            prompt_ids = prompt_ids[0]
        prompt_ids = list(prompt_ids)
        completion_ids = [label_to_id[example["answer"]], eos_token_id]
        input_ids = prompt_ids + completion_ids
        labels = [-100] * len(prompt_ids) + completion_ids
        tokenized.append({"input_ids": input_ids, "labels": labels})
    return tokenized


def validate_tokenization(
    split_name: str,
    raw_examples: list[dict[str, Any]],
    tokenized_examples: list[dict[str, list[int]]],
    tokenizer,
    label_token_ids: list[int],
    eos_token_id: int,
    sample_count: int = 3,
    max_length: int | None = None,
) -> None:
    length_limit = CONFIG.max_length if max_length is None else max_length
    lengths = np.asarray([len(example["input_ids"]) for example in tokenized_examples])
    if np.any(lengths > length_limit):
        too_long = [
            raw["pmid"]
            for raw, tokenized in zip(raw_examples, tokenized_examples)
            if len(tokenized["input_ids"]) > length_limit
        ]
        raise ValueError(
            f"{split_name} contains {len(too_long)} examples longer than "
            f"max_length={length_limit}: {too_long}"
        )
    print(
        f"{split_name} token lengths: min={lengths.min()}, "
        f"median={np.median(lengths):.1f}, p95={np.percentile(lengths, 95):.1f}, "
        f"max={lengths.max()}, over_limit=0"
    )

    label_to_id = dict(zip(LABELS, label_token_ids))
    for sample_index, (raw, tokenized) in enumerate(
        zip(raw_examples, tokenized_examples)
    ):
        input_ids = tokenized["input_ids"]
        labels = tokenized["labels"]
        if len(input_ids) != len(labels):
            raise ValueError(f"PMID {raw['pmid']}: input/label lengths differ")
        unmasked_positions = [index for index, value in enumerate(labels) if value != -100]
        if unmasked_positions != [len(labels) - 2, len(labels) - 1]:
            raise ValueError(
                f"PMID {raw['pmid']}: loss mask is not limited to label + EOS"
            )
        completion_ids = [labels[index] for index in unmasked_positions]
        if completion_ids != [label_to_id[raw["answer"]], eos_token_id]:
            raise ValueError(
                f"PMID {raw['pmid']}: unmasked tokens are not label + EOS"
            )
        if any(label != -100 for label in labels[:-2]):
            raise ValueError(f"PMID {raw['pmid']}: prompt token contributes to loss")
        if sample_index < sample_count:
            print(
                f"  mask sample PMID={raw['pmid']}: "
                f"masked_prompt={len(labels) - 2}, unmasked={completion_ids}, "
                f"text={tokenizer.decode(completion_ids)!r}"
            )


def print_lora_diagnostics(model) -> None:
    lora_modules = [
        name for name, module in model.named_modules() if hasattr(module, "lora_A")
    ]
    if not lora_modules:
        raise RuntimeError("No LoRA modules were applied")
    trainable_parameters = [
        (name, parameter)
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    ]
    unexpected_trainable = [
        name for name, _ in trainable_parameters if "lora_" not in name
    ]
    if unexpected_trainable:
        raise RuntimeError(
            "Non-LoRA parameters are trainable: " + ", ".join(unexpected_trainable)
        )
    trainable = sum(parameter.numel() for _, parameter in trainable_parameters)
    total = sum(parameter.numel() for parameter in model.parameters())
    if trainable == 0 or trainable == total:
        raise RuntimeError(
            f"Unexpected trainable parameter count: trainable={trainable}, total={total}"
        )
    target_counts = Counter(name.rsplit(".", 1)[-1] for name in lora_modules)
    targets = ", ".join(
        f"{name}={target_counts[name]}" for name in sorted(target_counts)
    )
    print("LoRA verification:")
    print(f"  applied module count: {len(lora_modules)}")
    print(f"  applied modules by name: {targets}")
    print(f"  trainable parameters: {trainable:,}")
    print(f"  total parameters: {total:,}")
    print(f"  trainable ratio: {100 * trainable / total:.6f}%")


def make_metrics(eval_prediction) -> dict[str, float]:
    gold = np.asarray(eval_prediction.label_ids).reshape(-1)
    predicted = np.asarray(eval_prediction.predictions).reshape(-1)
    precision, recall, class_f1, _ = precision_recall_fscore_support(
        gold,
        predicted,
        labels=np.arange(len(LABELS)),
        zero_division=0,
    )
    matrix = confusion_matrix(gold, predicted, labels=np.arange(len(LABELS)))
    metrics = {
        "accuracy": float(accuracy_score(gold, predicted)),
        "macro_f1": float(
            f1_score(
                gold,
                predicted,
                labels=np.arange(len(LABELS)),
                average="macro",
                zero_division=0,
            )
        ),
    }
    for index, label in enumerate(LABELS):
        metrics[f"{label}_precision"] = float(precision[index])
        metrics[f"{label}_recall"] = float(recall[index])
        metrics[f"{label}_f1"] = float(class_f1[index])
        for predicted_index, predicted_label in enumerate(LABELS):
            metrics[f"confusion_{label}_{predicted_label}"] = float(
                matrix[index, predicted_index]
            )
    return metrics


class ConstrainedSFTTrainer(SFTTrainer):
    def __init__(
        self,
        *args,
        label_token_ids: list[int],
        eos_token_id: int,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.label_token_ids = label_token_ids
        self.eos_token_id = eos_token_id

    def _predict_one(self, model, prompt_ids: torch.Tensor) -> int:
        input_ids = prompt_ids.unsqueeze(0)
        logits = model(
            input_ids=input_ids,
            attention_mask=torch.ones_like(input_ids),
            use_cache=False,
        ).logits[0, -1]
        allowed_ids = torch.tensor(
            self.label_token_ids,
            dtype=torch.long,
            device=logits.device,
        )
        return int(logits.index_select(0, allowed_ids).argmax().item())

    def _gold_label(self, target_ids: list[int]) -> int:
        if len(target_ids) != 2 or target_ids[1] != self.eos_token_id:
            raise RuntimeError(
                f"Expected exactly label + EOS in the gold target, got {target_ids}"
            )
        try:
            return self.label_token_ids.index(target_ids[0])
        except ValueError as error:
            raise RuntimeError(
                f"Could not identify the gold label from {target_ids}"
            ) from error

    def prediction_step(
        self,
        model,
        inputs: dict[str, torch.Tensor],
        prediction_loss_only: bool,
        ignore_keys: list[str] | None = None,
    ):
        inputs = self._prepare_inputs(inputs)
        labels = inputs.get("labels")
        if labels is None:
            raise ValueError("SFT evaluation batch is missing completion labels")

        with torch.no_grad(), self.compute_loss_context_manager():
            loss = self.compute_loss(model, inputs).mean().detach()
        if prediction_loss_only:
            return loss, None, None

        predictions = []
        gold_labels = []
        for input_ids, attention_mask, target in zip(
            inputs["input_ids"], inputs["attention_mask"], labels
        ):
            completion_positions = torch.nonzero(target != -100, as_tuple=False)
            if completion_positions.numel() == 0:
                raise ValueError("An evaluation example has no unmasked completion")
            completion_start = int(completion_positions[0].item())
            prompt_length = int(attention_mask.sum().item())
            prompt_ids = input_ids[:completion_start]
            target_ids = target[completion_start:prompt_length].tolist()
            predictions.append(self._predict_one(model, prompt_ids))
            gold_labels.append(self._gold_label(target_ids))

        return (
            loss,
            torch.tensor(predictions, dtype=torch.long, device=labels.device),
            torch.tensor(gold_labels, dtype=torch.long, device=labels.device),
        )


def make_experiment_name(fold: int) -> str:
    """Return a short name containing only the key experiment settings."""
    if isinstance(CONFIG.lora_target_modules, str):
        module_names = (CONFIG.lora_target_modules,)
    else:
        module_names = CONFIG.lora_target_modules
    all_linear_modules = {
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    }
    if set(module_names) == all_linear_modules:
        modules = "all-linear"
    else:
        modules = "-".join(name.removesuffix("_proj") for name in module_names)

    layer_suffix = ""
    if CONFIG.lora_layers_to_transform:
        layers = CONFIG.lora_layers_to_transform
        if layers == tuple(range(layers[0], layers[-1] + 1)):
            layer_suffix = f"_layers{layers[0]}-{layers[-1]}"
        else:
            layer_suffix = "_selected-layers"

    fold_prefix = "" if fold == 0 else f"fold{fold}_"
    seed_suffix = "" if CONFIG.seed == 42 else f"_seed{CONFIG.seed}"
    return (
        f"{fold_prefix}{modules}{layer_suffix}"
        f"_r{CONFIG.lora_r}_a{CONFIG.lora_alpha}{seed_suffix}"
    )


def main(
    argv: list[str] | None = None,
    *,
    model_transform=None,
    diagnostics_fn=None,
    save_adapter_fn=None,
    trainer_class=None,
    save_total_limit: int | None = None,
) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold", type=int, choices=range(10), default=CONFIG.fold)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args(argv)

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("This configuration requires a CUDA GPU with BF16 support")
    set_seed(CONFIG.seed)

    tokenizer = AutoTokenizer.from_pretrained(CONFIG.model_id)
    if tokenizer.eos_token_id is None:
        raise ValueError("The tokenizer must define an EOS token")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    label_token_ids, eos_token_id = make_label_token_ids(tokenizer)

    train_examples = read_examples(
        DATA_DIR / f"pqal_fold{args.fold}" / "train_set.json"
    )
    validation_examples = read_examples(
        DATA_DIR / f"pqal_fold{args.fold}" / "dev_set.json"
    )
    test_examples = read_examples(DATA_DIR / "test_set.json")
    if (len(train_examples), len(validation_examples), len(test_examples)) != (
        450,
        50,
        500,
    ):
        raise ValueError("Expected official PQA-L split sizes of 450/50/500")
    validate_splits(train_examples, validation_examples, test_examples)

    train_tokenized = tokenize_examples(
        train_examples, tokenizer, label_token_ids, eos_token_id
    )
    validation_tokenized = tokenize_examples(
        validation_examples, tokenizer, label_token_ids, eos_token_id
    )
    test_tokenized = tokenize_examples(
        test_examples, tokenizer, label_token_ids, eos_token_id
    )
    for split_name, raw, tokenized in (
        ("train", train_examples, train_tokenized),
        ("validation", validation_examples, validation_tokenized),
        ("test", test_examples, test_tokenized),
    ):
        validate_tokenization(
            split_name,
            raw,
            tokenized,
            tokenizer,
            label_token_ids,
            eos_token_id,
        )

    experiment_name = make_experiment_name(args.fold)
    output_dir = args.output_dir or ROOT / "checkpoints" / experiment_name
    output_dir.mkdir(parents=True, exist_ok=True)

    target_modules = (
        CONFIG.lora_target_modules
        if isinstance(CONFIG.lora_target_modules, str)
        else list(CONFIG.lora_target_modules)
    )
    experiment_config = {
        "experiment_name": experiment_name,
        "model": CONFIG.model_id,
        "fold": args.fold,
        "seed": CONFIG.seed,
        "max_length": CONFIG.max_length,
        "training": {
            "num_train_epochs": CONFIG.num_train_epochs,
            "train_batch_size": CONFIG.train_batch_size,
            "eval_batch_size": CONFIG.eval_batch_size,
            "gradient_accumulation_steps": CONFIG.gradient_accumulation_steps,
            "learning_rate": CONFIG.learning_rate,
            "optimizer": CONFIG.optimizer,
            "adam_beta1": CONFIG.adam_beta1,
            "adam_beta2": CONFIG.adam_beta2,
            "adam_epsilon": CONFIG.adam_epsilon,
            "weight_decay": CONFIG.weight_decay,
            "lr_scheduler": CONFIG.lr_scheduler,
            "warmup_ratio": CONFIG.warmup_ratio,
            "max_grad_norm": CONFIG.max_grad_norm,
            "label_smoothing": CONFIG.label_smoothing,
            "bf16": CONFIG.bf16,
            "gradient_checkpointing": CONFIG.gradient_checkpointing,
        },
        "lora": {
            "target_modules": target_modules,
            "layers_to_transform": CONFIG.lora_layers_to_transform,
            "layers_pattern": CONFIG.lora_layers_pattern,
            "r": CONFIG.lora_r,
            "alpha": CONFIG.lora_alpha,
            "dropout": CONFIG.lora_dropout,
        },
        "early_stopping": {
            "patience": CONFIG.early_stopping_patience,
            "threshold": CONFIG.early_stopping_threshold,
            "selection_metric": CONFIG.selection_metric,
            "greater_is_better": CONFIG.greater_is_better,
        },
    }
    with (output_dir / "experiment_config.json").open("w", encoding="utf-8") as file:
        json.dump(experiment_config, file, ensure_ascii=False, indent=2)
    print(f"Output directory: {output_dir}")

    training_args = SFTConfig(
        output_dir=str(output_dir),
        run_name=experiment_name,
        max_length=CONFIG.max_length,
        completion_only_loss=True,
        packing=False,
        num_train_epochs=CONFIG.num_train_epochs,
        per_device_train_batch_size=CONFIG.train_batch_size,
        per_device_eval_batch_size=CONFIG.eval_batch_size,
        gradient_accumulation_steps=CONFIG.gradient_accumulation_steps,
        learning_rate=CONFIG.learning_rate,
        optim=CONFIG.optimizer,
        adam_beta1=CONFIG.adam_beta1,
        adam_beta2=CONFIG.adam_beta2,
        adam_epsilon=CONFIG.adam_epsilon,
        weight_decay=CONFIG.weight_decay,
        lr_scheduler_type=CONFIG.lr_scheduler,
        # Transformers 5 uses a fractional warmup_steps value as the ratio.
        warmup_steps=CONFIG.warmup_ratio,
        max_grad_norm=CONFIG.max_grad_norm,
        bf16=CONFIG.bf16,
        gradient_checkpointing=CONFIG.gradient_checkpointing,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=save_total_limit,
        load_best_model_at_end=True,
        metric_for_best_model=CONFIG.selection_metric,
        greater_is_better=CONFIG.greater_is_better,
        logging_steps=CONFIG.logging_steps,
        label_smoothing_factor=CONFIG.label_smoothing,
        seed=CONFIG.seed,
        report_to="none",
        eos_token=tokenizer.eos_token,
    )
    model = AutoModelForCausalLM.from_pretrained(
        CONFIG.model_id,
        dtype=torch.bfloat16,
    )
    if model_transform is not None:
        model = model_transform(model)
    model.config.use_cache = False

    peft_config = None
    if model_transform is None:
        peft_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=CONFIG.lora_r,
            lora_alpha=CONFIG.lora_alpha,
            lora_dropout=CONFIG.lora_dropout,
            target_modules=target_modules,
            layers_to_transform=(
                list(CONFIG.lora_layers_to_transform)
                if CONFIG.lora_layers_to_transform is not None
                else None
            ),
            layers_pattern=CONFIG.lora_layers_pattern,
            bias="none",
        )

    trainer_type = trainer_class or ConstrainedSFTTrainer
    trainer = trainer_type(
        model=model,
        args=training_args,
        train_dataset=Dataset.from_list(train_tokenized),
        eval_dataset=Dataset.from_list(validation_tokenized),
        processing_class=tokenizer,
        peft_config=peft_config,
        compute_metrics=make_metrics,
        callbacks=[
            EarlyStoppingCallback(
                early_stopping_patience=CONFIG.early_stopping_patience,
                early_stopping_threshold=CONFIG.early_stopping_threshold,
            )
        ],
        label_token_ids=label_token_ids,
        eos_token_id=eos_token_id,
    )

    if diagnostics_fn is None:
        print_lora_diagnostics(trainer.model)
    else:
        diagnostics_fn(trainer.model)
    baseline_metrics = trainer.evaluate()
    training_result = trainer.train()
    best_adapter_dir = output_dir / "best_adapter"
    if save_adapter_fn is None:
        trainer.save_model(str(best_adapter_dir))
    else:
        best_adapter_dir.mkdir(parents=True, exist_ok=True)
        save_adapter_fn(trainer.model, best_adapter_dir)
    tokenizer.save_pretrained(best_adapter_dir)
    test_metrics = trainer.evaluate(
        eval_dataset=Dataset.from_list(test_tokenized),
        metric_key_prefix="test",
    )

    best_epoch = next(
        (
            record.get("epoch")
            for record in trainer.state.log_history
            if record.get(CONFIG.selection_metric) == trainer.state.best_metric
        ),
        None,
    )
    best_checkpoint = trainer.state.best_model_checkpoint
    results = {
        "experiment": experiment_config,
        "model": CONFIG.model_id,
        "fold": args.fold,
        "train_size": len(train_examples),
        "validation_size": len(validation_examples),
        "test_size": len(test_examples),
        "baseline": baseline_metrics,
        "best_validation": trainer.state.best_metric,
        "best_epoch": best_epoch,
        "best_checkpoint": best_checkpoint,
        "best_checkpoint_name": (
            Path(best_checkpoint).name if best_checkpoint is not None else None
        ),
        "train_loss": training_result.training_loss,
        "test": test_metrics,
    }
    with (output_dir / "results.json").open("w", encoding="utf-8") as file:
        json.dump(results, file, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
