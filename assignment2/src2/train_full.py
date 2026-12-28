from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
import json
from pathlib import Path

import torch
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, EarlyStoppingCallback, set_seed
from trl import SFTConfig

from train import (
    DATA_DIR,
    ConstrainedSFTTrainer,
    make_label_token_ids,
    make_metrics,
    read_examples,
    tokenize_examples,
    validate_splits,
    validate_tokenization,
)


ROOT = Path(__file__).resolve().parents[1]


# ==================== EDIT HYPERPARAMETERS HERE ====================
@dataclass(frozen=True)
class FullFinetuneConfig:
    model_id: str = "Qwen/Qwen2.5-1.5B-Instruct"
    fold: int = 0
    seed: int = 42
    max_length: int = 1024

    # Best LoRA experiment's training settings, kept for a fair comparison.
    num_train_epochs: int = 20
    # Keep the effective batch at 16 while minimizing peak GPU memory.
    train_batch_size: int = 1
    eval_batch_size: int = 1
    gradient_accumulation_steps: int = 16
    learning_rate: float = 1e-5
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

    # Full fine-tuning needs much more activation memory than LoRA.
    gradient_checkpointing: bool = True
    save_total_limit: int = 2

    early_stopping_patience: int = 4
    early_stopping_threshold: float = 0.0
    selection_metric: str = "eval_accuracy"
    greater_is_better: bool = True


CONFIG = FullFinetuneConfig()
# ==================================================================


def make_experiment_name(fold: int) -> str:
    rate = f"{CONFIG.learning_rate:.0e}".replace("e-0", "e-")
    base_name = f"qwen25-1.5b_full_lr{rate}"
    return base_name if fold == 0 else f"fold{fold}_{base_name}"


def print_full_finetune_diagnostics(model) -> None:
    parameters = list(model.parameters())
    trainable = sum(parameter.numel() for parameter in parameters if parameter.requires_grad)
    total = sum(parameter.numel() for parameter in parameters)
    frozen = total - trainable
    if trainable == 0 or frozen != 0:
        raise RuntimeError(
            "Full fine-tuning requires every model parameter to be trainable: "
            f"trainable={trainable:,}, frozen={frozen:,}, total={total:,}"
        )

    print("Full fine-tuning verification:")
    print("  LoRA/PEFT: disabled")
    print(f"  trainable parameters: {trainable:,}")
    print(f"  frozen parameters: {frozen:,}")
    print(f"  total parameters: {total:,}")
    print(f"  trainable ratio: {100 * trainable / total:.6f}%")


def main() -> None:
    global CONFIG
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold", type=int, choices=range(10), default=CONFIG.fold)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--learning-rate", type=float, default=CONFIG.learning_rate)
    args = parser.parse_args()
    CONFIG = replace(CONFIG, fold=args.fold, learning_rate=args.learning_rate)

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
            max_length=CONFIG.max_length,
        )

    experiment_name = make_experiment_name(args.fold)
    output_dir = args.output_dir or ROOT / "checkpoints" / experiment_name
    output_dir.mkdir(parents=True, exist_ok=True)

    experiment_config = {
        **asdict(CONFIG),
        "experiment_name": experiment_name,
        "method": "full_finetuning",
        "model": CONFIG.model_id,
        "fold": args.fold,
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
        warmup_steps=CONFIG.warmup_ratio,
        max_grad_norm=CONFIG.max_grad_norm,
        bf16=CONFIG.bf16,
        gradient_checkpointing=CONFIG.gradient_checkpointing,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=CONFIG.save_total_limit,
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
    model.config.use_cache = False

    trainer = ConstrainedSFTTrainer(
        model=model,
        args=training_args,
        train_dataset=Dataset.from_list(train_tokenized),
        eval_dataset=Dataset.from_list(validation_tokenized),
        processing_class=tokenizer,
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

    print_full_finetune_diagnostics(trainer.model)
    baseline_metrics = trainer.evaluate()
    training_result = trainer.train()
    trainer.save_model(str(output_dir / "best_model"))
    tokenizer.save_pretrained(output_dir / "best_model")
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
