"""Configuration for incremental down_proj LoRA training from v7."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


VERSION = "v8"
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
TRAIN_VALIDATION_DIR = PROJECT_ROOT / "pubmedqa_official" / "data" / "pqal_fold3"
TEST_DATA_PATH = PROJECT_ROOT / "pubmedqa_official" / "data" / "test_set.json"
V1_SPLIT_MANIFEST = PROJECT_ROOT / "output2" / "v1" / "data_split_manifest_v1.json"
OUTPUT_ROOT = PROJECT_ROOT / "output2" / "v8"
V7_BEST_CHECKPOINT_DIR = PROJECT_ROOT / "output2" / "v7" / "lora" / "best_checkpoints"
MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
LABELS = ("yes", "no", "maybe")
SEEDS = (42, 43, 44)
LEARNING_RATES = (1e-5, 2e-5)
LABEL_SMOOTHING = 0.02
CLASS_WEIGHTS = {"yes": 1.0, "no": 1.0, "maybe": 1.5}

TRAIN_SIZE = 450
VALIDATION_SIZE = 50
TEST_SIZE = 500
EPOCHS = 4
EARLY_STOPPING_PATIENCE = 2
EARLY_STOPPING_THRESHOLD = 0.005
TRAIN_BATCH_SIZE = 1
GRADIENT_ACCUMULATION_STEPS = 8
EFFECTIVE_BATCH_SIZE = 8
EVAL_BATCH_SIZE = 1
WARMUP_STEPS = 23
WEIGHT_DECAY = 0.01
MAX_GRAD_NORM = 1.0
MAX_LENGTH = 2048

LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05
SOURCE_LORA_TARGET_MODULES = ("q_proj", "v_proj")
TRAINABLE_LORA_TARGET_MODULES = ("down_proj",)
LORA_TARGET_MODULES = SOURCE_LORA_TARGET_MODULES + TRAINABLE_LORA_TARGET_MODULES

SELECTION_ACCURACY_WINDOW = 0.02
SELECTION_SCORE_TOLERANCE = 0.005


def learning_rate_name(value: float) -> str:
    return f"{value:.0e}".replace("e-0", "e-").replace("e+0", "e+")


def smoothing_name(value: float) -> str:
    return f"{value:.2f}".replace(".", "p")


def method_output_dir(method: str) -> Path:
    if method == "lora":
        return OUTPUT_ROOT / "lora"
    raise ValueError("v8 supports only the 'lora' method.")


@dataclass(frozen=True)
class ExperimentConfig:
    method: str
    seed: int
    learning_rate: float

    def __post_init__(self) -> None:
        if self.method != "lora":
            raise ValueError("v8 supports only the 'lora' method.")
        if self.seed not in SEEDS:
            raise ValueError(f"seed must be one of {SEEDS}.")
        if self.learning_rate not in LEARNING_RATES:
            raise ValueError(f"learning_rate must be one of {LEARNING_RATES}.")

    @property
    def run_name(self) -> str:
        return (
            f"{VERSION}_seed{self.seed}_lr{learning_rate_name(self.learning_rate)}"
            f"_ls{smoothing_name(LABEL_SMOOTHING)}"
        )

    @property
    def run_dir(self) -> Path:
        return method_output_dir(self.method) / "runs" / self.run_name

    @property
    def checkpoint_dir(self) -> Path:
        return method_output_dir(self.method) / "checkpoints" / self.run_name

    @property
    def source_v7_checkpoint(self) -> Path:
        return V7_BEST_CHECKPOINT_DIR / f"seed{self.seed}_best_checkpoint_v7"

    def as_dict(self) -> dict[str, object]:
        return {
            "version": VERSION,
            "method": self.method,
            "model_name": MODEL_NAME,
            "lora_r": LORA_R,
            "lora_alpha": LORA_ALPHA,
            "lora_dropout": LORA_DROPOUT,
            "lora_target_modules": list(LORA_TARGET_MODULES),
            "frozen_source_lora_target_modules": list(SOURCE_LORA_TARGET_MODULES),
            "trainable_lora_target_modules": list(TRAINABLE_LORA_TARGET_MODULES),
            "source_v7_checkpoint": str(self.source_v7_checkpoint),
            "source_v7_checkpoint_resolved": str(self.source_v7_checkpoint.resolve()),
            "initialization": "v7 q/v adapter weights plus newly initialized down_proj adapter",
            "seed": self.seed,
            "learning_rate": self.learning_rate,
            "label_smoothing": LABEL_SMOOTHING,
            "label_smoothing_space": "yes/no/maybe tokens only",
            "label_smoothing_distribution": "0.98 target, 0.01 each other class token",
            "loss_space": "full vocabulary at the single class-token position",
            "class_weight_reduction": "mean(weight * sample_loss); no batch weight-sum division",
            "supervised_tokens": "one class token; prompt/EOS/padding excluded",
            "epochs": EPOCHS,
            "early_stopping_patience": EARLY_STOPPING_PATIENCE,
            "early_stopping_threshold": EARLY_STOPPING_THRESHOLD,
            "early_stopping_metric": "validation selection_score",
            "train_batch_size_per_device": TRAIN_BATCH_SIZE,
            "gradient_accumulation_steps": GRADIENT_ACCUMULATION_STEPS,
            "effective_batch_size": EFFECTIVE_BATCH_SIZE,
            "eval_batch_size_per_device": EVAL_BATCH_SIZE,
            "optimizer": "AdamW (adamw_torch)",
            "lr_scheduler": "linear",
            "warmup_steps": WARMUP_STEPS,
            "weight_decay": WEIGHT_DECAY,
            "max_grad_norm": MAX_GRAD_NORM,
            "max_sequence_length": MAX_LENGTH,
            "class_weights": CLASS_WEIGHTS,
            "precision": "bf16 required",
            "evaluation_strategy": "epoch",
            "checkpoint_strategy": "epoch",
            "train_validation_source": str(TRAIN_VALIDATION_DIR.relative_to(PROJECT_ROOT)),
            "reused_split_manifest": str(V1_SPLIT_MANIFEST.relative_to(PROJECT_ROOT)),
            "final_test_source": str(TEST_DATA_PATH.relative_to(PROJECT_ROOT)),
        }
