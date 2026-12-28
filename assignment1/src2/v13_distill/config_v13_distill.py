"""Configuration for restricted three-class CE LoRA and full fine-tuning v13_distill."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


VERSION = "v13_distill"
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
TRAIN_VALIDATION_DIR = PROJECT_ROOT / "pubmedqa_official" / "data" / "pqal_fold3"
TEST_DATA_PATH = PROJECT_ROOT / "pubmedqa_official" / "data" / "test_set.json"
V1_SPLIT_MANIFEST = PROJECT_ROOT / "output2" / "v1" / "data_split_manifest_v1.json"
OUTPUT_ROOT = PROJECT_ROOT / "output2" / "v13_distill"
MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
LABELS = ("yes", "no", "maybe")
SEEDS = (42, 43, 44)
TEACHER_SEEDS = (42, 43, 44)
METHOD_BASE_LEARNING_RATES = {"lora": 1e-5, "full": 2e-5}
LABEL_SMOOTHING = 0.02
CLASS_WEIGHTS = {"yes": 1.0, "no": 1.0, "maybe": 1.5}
DISTILLATION_TEMPERATURE = 1.5
DISTILLATION_WEIGHT = 0.1
TEACHER_TARGETS_PATH = (
    PROJECT_ROOT / "output2" / "distill_v11" / "teacher"
    / "train_teacher_targets_distill_v11.json"
)
V11_FULL_SELECTION_PATH = (
    PROJECT_ROOT / "output2" / "v11" / "full_finetuning"
    / "validation_summary" / "hyperparameter_selection_v11.json"
)

TRAIN_SIZE = 450
VALIDATION_SIZE = 50
TEST_SIZE = 500
EPOCHS = 4
EARLY_STOPPING_PATIENCE = 2
EARLY_STOPPING_THRESHOLD = 0.0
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
LORA_TARGET_MODULES = ("q_proj", "v_proj", "o_proj")

def learning_rate_name(value: float) -> str:
    return f"{value:.0e}".replace("e-0", "e-").replace("e+0", "e+")


def smoothing_name(value: float) -> str:
    return f"{value:.2f}".replace(".", "p")


def learning_rates_for_method(method: str) -> tuple[float]:
    if method not in METHOD_BASE_LEARNING_RATES:
        raise ValueError("method must be 'lora' or 'full'.")
    return (METHOD_BASE_LEARNING_RATES[method],)


def method_output_dir(method: str) -> Path:
    if method == "lora":
        return OUTPUT_ROOT / "lora"
    if method == "full":
        return OUTPUT_ROOT / "full_finetuning"
    raise ValueError("method must be 'lora' or 'full'.")


@dataclass(frozen=True)
class ExperimentConfig:
    method: str
    seed: int
    learning_rate: float

    def __post_init__(self) -> None:
        if self.method not in {"lora", "full"}:
            raise ValueError("method must be 'lora' or 'full'.")
        if self.seed not in SEEDS:
            raise ValueError(f"seed must be one of {SEEDS}.")
        expected = METHOD_BASE_LEARNING_RATES[self.method]
        if self.learning_rate != expected:
            raise ValueError(
                f"v13_distill uses base learning rate {expected} for method {self.method!r}."
            )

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

    def as_dict(self) -> dict[str, object]:
        return {
            "version": VERSION,
            "method": self.method,
            "model_name": MODEL_NAME,
            "lora_r": LORA_R,
            "lora_alpha": LORA_ALPHA,
            "lora_dropout": LORA_DROPOUT,
            "lora_target_modules": list(LORA_TARGET_MODULES),
            "seed": self.seed,
            "learning_rate": self.learning_rate,
            "method_base_learning_rate": METHOD_BASE_LEARNING_RATES[self.method],
            "learning_rate_scope": "uniform across all trainable layers",
            "label_smoothing": LABEL_SMOOTHING,
            "label_smoothing_space": "yes/no/maybe tokens only",
            "label_smoothing_distribution": "0.98 target, 0.01 each other class token",
            "loss_space": "restricted yes/no/maybe logits at the single class-token position",
            "distillation": {
                "teacher": "equal ensemble of selected v11 Full FT seeds 42/43/44",
                "teacher_seeds": list(TEACHER_SEEDS),
                "target": "full yes/no/maybe probability distribution",
                "temperature": DISTILLATION_TEMPERATURE,
                "weight": DISTILLATION_WEIGHT,
                "sample_selection": "apply KD only when teacher ensemble top-1 equals gold",
                "class_balance": (
                    "inverse teacher-agreement count so each gold class contributes "
                    "equal total KD weight"
                ),
                "confidence_weight": None,
                "teacher_targets": str(TEACHER_TARGETS_PATH.relative_to(PROJECT_ROOT)),
            },
            "class_weight_reduction": "mean(weight * sample_loss); no batch weight-sum division",
            "supervised_tokens": "one class token; prompt/EOS/padding excluded",
            "epochs": EPOCHS,
            "early_stopping": {
                "metric": "selection_score",
                "patience": EARLY_STOPPING_PATIENCE,
                "threshold": EARLY_STOPPING_THRESHOLD,
                "greater_is_better": True,
            },
            "checkpoint_selection": {
                "metric": "maximum selection_score",
                "accuracy_prefilter": False,
                "tie_breaker": "lower validation loss, then earlier epoch",
            },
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
            "load_best_model_at_end": True,
            "best_model_metric": "selection_score",
            "train_validation_source": str(TRAIN_VALIDATION_DIR.relative_to(PROJECT_ROOT)),
            "reused_split_manifest": str(V1_SPLIT_MANIFEST.relative_to(PROJECT_ROOT)),
            "final_test_source": str(TEST_DATA_PATH.relative_to(PROJECT_ROOT)),
        }
