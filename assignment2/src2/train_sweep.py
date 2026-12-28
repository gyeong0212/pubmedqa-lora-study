"""Run the full LoRA grid on Qwen2.5-1.5B and test every run.

Grid (4 x 4 x 3 x 3 = 144 runs):
    learning rate : 5e-6, 1e-5, 2e-5, 1e-4
    target modules: all-linear, mlp, attention, q-v
    rank          : 16, 32, 64
    alpha / rank  : 1, 2, 4

Each run trains, restores the best validation checkpoint, evaluates the test
split, and writes results.json (all done by ``src2/train.py``).  Runs that
already have results.json are skipped, so the sweep can be restarted.

Basic usage::

    python3 src2/train_sweep.py --dry-run     # list the runs only
    python3 src2/train_sweep.py               # run all 144
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import replace
import gc
import itertools
import json
from pathlib import Path
import traceback

import torch

import train as shared


MODULE_GROUPS = {
    "all-linear": (
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ),
    "mlp": ("gate_proj", "up_proj", "down_proj"),
    "attention": ("q_proj", "k_proj", "v_proj", "o_proj"),
    "q-v": ("q_proj", "v_proj"),
}

DEFAULT_LEARNING_RATES = (5e-6, 1e-5, 2e-5, 1e-4)
DEFAULT_RANKS = (16, 32, 64)
DEFAULT_ALPHA_RATIOS = (1, 2, 4)


# ------------------------------------------------------------------
# 1. Settings shared by every run in the grid
# ------------------------------------------------------------------
BASE_CONFIG = shared.ExperimentConfig(
    # Model and data
    model_id="Qwen/Qwen2.5-1.5B-Instruct",
    fold=0,
    seed=42,
    max_length=1024,

    # Training: effective batch size = 4 * 4 = 16
    num_train_epochs=20,
    train_batch_size=4,
    eval_batch_size=4,
    gradient_accumulation_steps=4,
    learning_rate=2e-5,
    optimizer="adamw_torch",
    adam_beta1=0.9,
    adam_beta2=0.999,
    adam_epsilon=1e-8,
    weight_decay=0.01,
    lr_scheduler="linear",
    warmup_ratio=0.05,
    max_grad_norm=1.0,
    logging_steps=5,
    label_smoothing=0.0,
    bf16=True,
    gradient_checkpointing=False,

    # LoRA: None means that all 28 transformer blocks are used.
    lora_target_modules=MODULE_GROUPS["all-linear"],
    lora_layers_to_transform=None,
    lora_layers_pattern=None,
    lora_r=32,
    lora_alpha=128,
    lora_dropout=0.05,

    early_stopping_patience=4,
    early_stopping_threshold=0.0,
    selection_metric="eval_accuracy",
    greater_is_better=True,
)

CONFIG = BASE_CONFIG
CURRENT_MODULE_GROUP = "all-linear"


def format_learning_rate(learning_rate: float) -> str:
    return f"{learning_rate:.0e}".replace("e-0", "e-").replace("e+0", "e+")


def make_experiment_name(fold: int) -> str:
    fold_prefix = "" if fold == 0 else f"fold{fold}_"
    seed_suffix = "" if CONFIG.seed == 42 else f"_seed{CONFIG.seed}"
    learning_rate = format_learning_rate(CONFIG.learning_rate)
    return (
        f"{fold_prefix}qwen25-1.5b_{CURRENT_MODULE_GROUP}"
        f"_r{CONFIG.lora_r}_a{CONFIG.lora_alpha}_lr{learning_rate}{seed_suffix}"
    )


def make_output_dir(output_root: Path, fold: int) -> Path:
    # Same naming as train_qwen25_15b.py / train_module_comparison.py so that
    # finished runs from those scripts are reused instead of retrained.
    fold_prefix = "" if fold == 0 else f"fold{fold}_"
    seed_suffix = "" if CONFIG.seed == 42 else f"_seed{CONFIG.seed}"
    learning_rate = format_learning_rate(CONFIG.learning_rate)
    return output_root / (
        f"{fold_prefix}{CURRENT_MODULE_GROUP}_r{CONFIG.lora_r}_a{CONFIG.lora_alpha}"
        f"_lr{learning_rate}{seed_suffix}"
    )


def write_summary(rows: list[dict], path: Path) -> None:
    fields = [
        "module_group", "rank", "alpha", "alpha_ratio", "learning_rate",
        "status", "best_validation", "best_epoch",
        "test_accuracy", "test_macro_f1", "output_dir",
    ]
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    global CONFIG, CURRENT_MODULE_GROUP

    # ------------------------------------------------------------------
    # 2. Read settings supplied in the execution command.
    #    The grid axes can be narrowed, e.g. to split the sweep across runs.
    # ------------------------------------------------------------------
    parser = argparse.ArgumentParser(description="Qwen2.5-1.5B LoRA grid sweep")
    parser.add_argument("--fold", type=int, choices=range(10), default=BASE_CONFIG.fold)
    parser.add_argument("--seed", type=int, default=BASE_CONFIG.seed)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=shared.ROOT / "checkpoints2",
        help="Parent directory for experiment folders",
    )
    parser.add_argument(
        "--learning-rates", type=float, nargs="+", default=DEFAULT_LEARNING_RATES
    )
    parser.add_argument(
        "--modules", nargs="+", choices=MODULE_GROUPS, default=list(MODULE_GROUPS)
    )
    parser.add_argument("--ranks", type=int, nargs="+", default=DEFAULT_RANKS)
    parser.add_argument(
        "--alpha-ratios", type=int, nargs="+", default=DEFAULT_ALPHA_RATIOS
    )
    parser.add_argument(
        "--save-total-limit",
        type=int,
        default=1,
        help="Epoch checkpoints kept per run (the best one is always kept)",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Print the runs without training"
    )
    args = parser.parse_args()

    grid = list(itertools.product(
        args.modules, args.ranks, args.alpha_ratios, args.learning_rates
    ))
    summary_path = args.output_root / (
        f"sweep_summary_fold{args.fold}_seed{args.seed}.csv"
    )
    rows: list[dict] = []
    failed: list[Path] = []

    # ------------------------------------------------------------------
    # 3. Train and test once for each grid point.
    # ------------------------------------------------------------------
    for index, (module_group, rank, alpha_ratio, learning_rate) in enumerate(
        grid, start=1
    ):
        CURRENT_MODULE_GROUP = module_group
        CONFIG = replace(
            BASE_CONFIG,
            fold=args.fold,
            seed=args.seed,
            learning_rate=learning_rate,
            lora_target_modules=MODULE_GROUPS[module_group],
            lora_r=rank,
            lora_alpha=rank * alpha_ratio,
        )
        shared.CONFIG = CONFIG
        shared.make_experiment_name = make_experiment_name

        output_dir = make_output_dir(args.output_root, args.fold)
        results_path = output_dir / "results.json"
        row = {
            "module_group": module_group,
            "rank": rank,
            "alpha": CONFIG.lora_alpha,
            "alpha_ratio": alpha_ratio,
            "learning_rate": learning_rate,
            "output_dir": str(output_dir),
        }

        print("\n" + "=" * 72)
        print(
            f"Sweep {index}/{len(grid)} | {module_group} | r={rank} | "
            f"alpha={CONFIG.lora_alpha} (x{alpha_ratio}) | "
            f"lr={format_learning_rate(learning_rate)} | seed={CONFIG.seed}"
        )
        print(f"Output directory: {output_dir}")
        print("=" * 72)

        if args.dry_run:
            print("done" if results_path.is_file() else "pending")
            continue

        if results_path.is_file():
            print(f"Completed result already exists; skipping: {results_path}")
        elif output_dir.exists() and any(output_dir.iterdir()):
            # Do not stop the whole sweep; report it and move on.
            print(f"Incomplete files exist; skipping: {output_dir}")
            failed.append(output_dir)
        else:
            try:
                shared.main(
                    ["--fold", str(args.fold), "--output-dir", str(output_dir)],
                    save_total_limit=args.save_total_limit,
                )
            except Exception:
                traceback.print_exc()
                failed.append(output_dir)

            # Release cached objects before loading the model for the next run.
            gc.collect()
            torch.cuda.empty_cache()

        if results_path.is_file():
            with results_path.open(encoding="utf-8") as file:
                results = json.load(file)
            row.update(
                status="done",
                best_validation=results.get("best_validation"),
                best_epoch=results.get("best_epoch"),
                test_accuracy=results["test"].get("test_accuracy"),
                test_macro_f1=results["test"].get("test_macro_f1"),
            )
        else:
            row["status"] = "failed"
        rows.append(row)
        # Rewritten after every run so partial progress is always on disk.
        write_summary(rows, summary_path)

    if args.dry_run:
        return
    print("\n" + "=" * 72)
    print(f"Finished {len(grid) - len(failed)}/{len(grid)} runs")
    print(f"Summary: {summary_path}")
    if failed:
        print("Failed or incomplete (move/remove these and rerun):")
        for path in failed:
            print(f"  {path}")


if __name__ == "__main__":
    main()
