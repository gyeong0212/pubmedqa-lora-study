"""Generate training-only soft targets from the selected v11 Full ensemble."""

from __future__ import annotations

import gc
import os
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer

from config_distill_focus_v11 import (
    EVAL_BATCH_SIZE,
    LABELS,
    MAX_LENGTH,
    MODEL_NAME,
    TEACHER_SEEDS,
    TEACHER_TARGETS_PATH,
    V11_FULL_SELECTION_PATH,
    VERSION,
)
from data_distill_focus_v11 import (
    IGNORE_INDEX,
    ClassTokenCollator,
    load_fixed_holdout,
    prepare_dataset,
    read_json,
    validate_label_tokens,
    write_json_once_or_validate,
)


def require_single_bf16_gpu() -> None:
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Teacher target generation requires a BF16-capable CUDA GPU.")
    if torch.cuda.device_count() != 1 or int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise RuntimeError("Expose exactly one GPU.")


def selected_checkpoints() -> dict[int, Path]:
    if not V11_FULL_SELECTION_PATH.is_file():
        raise FileNotFoundError(f"Missing v11 Full selection: {V11_FULL_SELECTION_PATH}")
    selection = read_json(V11_FULL_SELECTION_PATH)["selected_setting"]
    checkpoints = {
        seed: Path(selection["seed_best_checkpoints"][str(seed)])
        for seed in TEACHER_SEEDS
    }
    missing = [str(path) for path in checkpoints.values() if not path.is_dir()]
    if missing:
        raise FileNotFoundError("Missing teacher checkpoints: " + ", ".join(missing))
    return checkpoints


def score_checkpoint(checkpoint: Path, dataset, tokenizer, token_ids) -> list[list[float]]:
    model = AutoModelForCausalLM.from_pretrained(checkpoint, dtype=torch.bfloat16)
    model.to("cuda").eval()
    loader = DataLoader(
        dataset, batch_size=EVAL_BATCH_SIZE, shuffle=False,
        collate_fn=ClassTokenCollator(tokenizer),
    )
    ordered_ids = [token_ids[label] for label in LABELS]
    logits_by_row = []
    with torch.inference_mode():
        for batch in loader:
            labels = batch.pop("labels")
            batch.pop("class_index")
            inputs = {key: value.to("cuda") for key, value in batch.items()}
            scores = model(**inputs).logits[:, :-1, ordered_ids].float().cpu()
            shifted_labels = labels[:, 1:]
            for index in range(labels.shape[0]):
                positions = torch.nonzero(
                    shifted_labels[index] != IGNORE_INDEX, as_tuple=False
                ).flatten()
                if positions.numel() != 1:
                    raise RuntimeError("Teacher sample must have exactly one class position.")
                logits_by_row.append([
                    float(value) for value in scores[index, int(positions[0])]
                ])
    del model, loader
    gc.collect()
    torch.cuda.empty_cache()
    return logits_by_row


def main() -> None:
    require_single_bf16_gpu()
    train_rows, _ = load_fixed_holdout()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    token_validation = validate_label_tokens(tokenizer, train_rows[0])
    token_ids = token_validation["token_ids"]
    dataset = prepare_dataset(train_rows, tokenizer, MAX_LENGTH, token_ids)
    checkpoints = selected_checkpoints()

    logits_by_seed = {}
    for seed, checkpoint in checkpoints.items():
        print(f"Scoring train split with v11 Full seed {seed}: {checkpoint}", flush=True)
        logits_by_seed[seed] = score_checkpoint(
            checkpoint, dataset, tokenizer, token_ids
        )
        if len(logits_by_seed[seed]) != len(train_rows):
            raise RuntimeError(f"Teacher seed {seed} prediction count mismatch.")

    targets = []
    for index, row in enumerate(train_rows):
        targets.append({
            "pmid": row["pmid"],
            "gold": row["label"],
            "class_logits_by_seed": [
                logits_by_seed[seed][index] for seed in TEACHER_SEEDS
            ],
        })
    artifact = {
        "version": VERSION,
        "source": "selected v11 Full FT three-seed ensemble",
        "selection_manifest": str(V11_FULL_SELECTION_PATH),
        "teacher_seeds": list(TEACHER_SEEDS),
        "teacher_checkpoints": {
            str(seed): str(checkpoints[seed]) for seed in TEACHER_SEEDS
        },
        "model": MODEL_NAME,
        "labels": list(LABELS),
        "label_token_ids": token_ids,
        "split": "original fold3 training split only",
        "num_samples": len(targets),
        "targets": targets,
    }
    write_json_once_or_validate(TEACHER_TARGETS_PATH, artifact)
    print(f"Saved {len(targets)} teacher targets to {TEACHER_TARGETS_PATH}")


if __name__ == "__main__":
    main()
