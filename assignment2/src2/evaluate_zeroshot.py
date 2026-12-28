from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from tqdm.auto import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

from train import (
    DATA_DIR,
    LABELS,
    make_label_token_ids,
    read_examples,
    validate_splits,
)


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"


def calculate_metrics(gold: list[int], predicted: list[int]) -> dict[str, Any]:
    gold_array = np.asarray(gold)
    predicted_array = np.asarray(predicted)
    label_indices = np.arange(len(LABELS))
    precision, recall, class_f1, _ = precision_recall_fscore_support(
        gold_array,
        predicted_array,
        labels=label_indices,
        zero_division=0,
    )
    matrix = confusion_matrix(gold_array, predicted_array, labels=label_indices)

    metrics: dict[str, Any] = {
        "accuracy": float(accuracy_score(gold_array, predicted_array)),
        "macro_f1": float(
            f1_score(
                gold_array,
                predicted_array,
                labels=label_indices,
                average="macro",
                zero_division=0,
            )
        ),
        "correct": int((gold_array == predicted_array).sum()),
        "total": int(len(gold_array)),
    }
    for index, label in enumerate(LABELS):
        metrics[f"{label}_precision"] = float(precision[index])
        metrics[f"{label}_recall"] = float(recall[index])
        metrics[f"{label}_f1"] = float(class_f1[index])
        for predicted_index, predicted_label in enumerate(LABELS):
            metrics[f"confusion_{label}_{predicted_label}"] = int(
                matrix[index, predicted_index]
            )
    return metrics


def evaluate_split(
    *,
    split_name: str,
    examples: list[dict[str, Any]],
    model,
    tokenizer,
    label_token_ids: list[int],
    max_length: int,
    device: torch.device,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    label_to_index = {label: index for index, label in enumerate(LABELS)}
    allowed_ids = torch.tensor(label_token_ids, dtype=torch.long, device=device)
    gold: list[int] = []
    predicted: list[int] = []
    prediction_rows: list[dict[str, Any]] = []

    torch.cuda.synchronize()
    start_time = time.perf_counter()
    with torch.inference_mode():
        for example in tqdm(examples, desc=f"Zero-shot {split_name}"):
            prompt_output = tokenizer.apply_chat_template(
                example["prompt"],
                tokenize=True,
                add_generation_prompt=True,
                return_tensors="pt",
            )
            if hasattr(prompt_output, "input_ids"):
                prompt_ids = prompt_output.input_ids
            else:
                prompt_ids = prompt_output
            if prompt_ids.ndim == 1:
                prompt_ids = prompt_ids.unsqueeze(0)
            prompt_length = int(prompt_ids.shape[1])
            if prompt_length > max_length:
                raise ValueError(
                    f"PMID {example['pmid']}: prompt length {prompt_length} "
                    f"exceeds max_length={max_length}"
                )

            prompt_ids = prompt_ids.to(device)
            logits = model(
                input_ids=prompt_ids,
                attention_mask=torch.ones_like(prompt_ids),
                use_cache=False,
            ).logits[0, -1]
            label_logits = logits.index_select(0, allowed_ids).float()
            label_probabilities = torch.softmax(label_logits, dim=0)
            predicted_index = int(label_logits.argmax().item())
            gold_index = label_to_index[example["answer"]]

            gold.append(gold_index)
            predicted.append(predicted_index)
            prediction_rows.append(
                {
                    "split": split_name,
                    "pmid": example["pmid"],
                    "gold": LABELS[gold_index],
                    "predicted": LABELS[predicted_index],
                    "label_logits": {
                        label: float(label_logits[index].item())
                        for index, label in enumerate(LABELS)
                    },
                    "restricted_probabilities": {
                        label: float(label_probabilities[index].item())
                        for index, label in enumerate(LABELS)
                    },
                }
            )

    torch.cuda.synchronize()
    runtime = time.perf_counter() - start_time
    metrics = calculate_metrics(gold, predicted)
    metrics["runtime_seconds"] = float(runtime)
    metrics["samples_per_second"] = float(len(examples) / runtime)
    return metrics, prediction_rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate the untrained base model with constrained 3-class inference."
    )
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--fold", type=int, choices=range(10), default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "checkpoints" / "zero-shot",
    )
    args = parser.parse_args()

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Zero-shot evaluation requires a CUDA GPU with BF16 support")
    set_seed(args.seed)
    device = torch.device("cuda")

    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    label_token_ids, _ = make_label_token_ids(tokenizer)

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

    print(f"Loading zero-shot base model: {args.model_id}")
    model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        dtype=torch.bfloat16,
    ).to(device)
    model.requires_grad_(False)
    model.eval()
    model.config.use_cache = False

    total_parameters = sum(parameter.numel() for parameter in model.parameters())
    trainable_parameters = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    if trainable_parameters != 0:
        raise RuntimeError("Zero-shot model unexpectedly has trainable parameters")
    print("Zero-shot verification:")
    print("  optimizer steps: 0")
    print("  trained parameters: 0")
    print(f"  total model parameters: {total_parameters:,}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.cuda.reset_peak_memory_stats()

    validation_metrics, validation_predictions = evaluate_split(
        split_name="validation",
        examples=validation_examples,
        model=model,
        tokenizer=tokenizer,
        label_token_ids=label_token_ids,
        max_length=args.max_length,
        device=device,
    )
    test_metrics, test_predictions = evaluate_split(
        split_name="test",
        examples=test_examples,
        model=model,
        tokenizer=tokenizer,
        label_token_ids=label_token_ids,
        max_length=args.max_length,
        device=device,
    )

    peak_allocated = torch.cuda.max_memory_allocated()
    peak_reserved = torch.cuda.max_memory_reserved()
    results = {
        "experiment": "zero-shot",
        "model": args.model_id,
        "fold": args.fold,
        "seed": args.seed,
        "max_length": args.max_length,
        "inference": {
            "method": "argmax over yes/no/maybe token logits",
            "generation": False,
            "trained_parameters": 0,
            "total_model_parameters": total_parameters,
            "peak_gpu_memory_allocated_bytes": peak_allocated,
            "peak_gpu_memory_reserved_bytes": peak_reserved,
            "peak_gpu_memory_allocated_gib": peak_allocated / (1024**3),
            "peak_gpu_memory_reserved_gib": peak_reserved / (1024**3),
        },
        "validation": validation_metrics,
        "test": test_metrics,
    }

    results_path = args.output_dir / "results.json"
    results_path.write_text(
        json.dumps(results, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    predictions_path = args.output_dir / "predictions.jsonl"
    with predictions_path.open("w", encoding="utf-8") as file:
        for row in validation_predictions + test_predictions:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")

    print("Zero-shot results:")
    print(
        f"  validation: accuracy={validation_metrics['accuracy']:.4f}, "
        f"macro_f1={validation_metrics['macro_f1']:.4f}"
    )
    print(
        f"  test: accuracy={test_metrics['accuracy']:.4f}, "
        f"macro_f1={test_metrics['macro_f1']:.4f}"
    )
    print(
        f"  peak GPU memory: allocated={peak_allocated / (1024**3):.3f} GiB, "
        f"reserved={peak_reserved / (1024**3):.3f} GiB"
    )
    print(f"  results: {results_path}")
    print(f"  predictions: {predictions_path}")


if __name__ == "__main__":
    main()
