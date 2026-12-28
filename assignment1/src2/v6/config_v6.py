"""Immutable configuration for the v4-plus-ContextDrop PubMedQA v6 experiment."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


VERSION = "v6"
PROJECT_ROOT = Path(__file__).resolve().parents[2]
TRAIN_VALIDATION_DIR = PROJECT_ROOT / "pubmedqa_official" / "data" / "pqal_fold3"
TEST_DATA_PATH = PROJECT_ROOT / "pubmedqa_official" / "data" / "test_set.json"
V1_SPLIT_MANIFEST = PROJECT_ROOT / "output2" / "v1" / "data_split_manifest_v1.json"
OUTPUT_ROOT = PROJECT_ROOT / "output2" / "v6"
V4_OUTPUT_ROOT = PROJECT_ROOT / "output2" / "v4"

MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
LABELS = ("yes", "no", "maybe")
SEEDS = (42, 43, 44)
LEARNING_RATES = (1e-5, 2e-5)
EXPERIMENTS = ("contextdrop",)
LABEL_SMOOTHING = 0.02
CLASS_WEIGHTS = {"yes": 1.0, "no": 1.0, "maybe": 1.5}
CONTEXTDROP_PROBABILITY = 0.3
LAMBDA_CONSISTENCY = 0.2
PROTECTED_SECTIONS = (
    "RESULT", "RESULTS", "CONCLUSION", "CONCLUSIONS", "FINDING", "FINDINGS",
)
PREFERRED_DROP_SECTIONS = (
    "BACKGROUND", "OBJECTIVE", "AIM", "PURPOSE", "METHOD", "METHODS",
    "STUDY DESIGN", "DESIGN", "SETTING", "PARTICIPANTS", "PATIENTS",
    "INTERVENTION",
)

TRAIN_SIZE = 450
VALIDATION_SIZE = 50
TEST_SIZE = 500
EPOCHS = 4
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
LORA_TARGET_MODULES = ("q_proj", "k_proj", "v_proj", "o_proj")

SELECTION_ACCURACY_WINDOW = 0.02
SELECTION_SCORE_TOLERANCE = 0.005


def learning_rate_name(value: float) -> str:
    return f"{value:.0e}".replace("e-0", "e-").replace("e+0", "e+")


def smoothing_name(value: float) -> str:
    return f"{value:.2f}".replace(".", "p")


def method_output_dir(method: str) -> Path:
    if method == "lora":
        return OUTPUT_ROOT / "lora"
    if method == "full":
        return OUTPUT_ROOT / "full_finetuning"
    raise ValueError("method must be 'lora' or 'full'.")


def experiment_output_dir(method: str, experiment: str) -> Path:
    if experiment not in EXPERIMENTS:
        raise ValueError(f"experiment must be one of {EXPERIMENTS}.")
    return method_output_dir(method) / experiment


@dataclass(frozen=True)
class ExperimentConfig:
    method: str
    experiment: str
    seed: int
    learning_rate: float

    def __post_init__(self) -> None:
        if self.method not in {"lora", "full"}:
            raise ValueError("method must be 'lora' or 'full'.")
        if self.experiment not in EXPERIMENTS:
            raise ValueError(f"experiment must be one of {EXPERIMENTS}.")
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
        return experiment_output_dir(self.method, self.experiment) / "runs" / self.run_name

    @property
    def checkpoint_dir(self) -> Path:
        return experiment_output_dir(self.method, self.experiment) / "checkpoints" / self.run_name

    @property
    def uses_contextdrop(self) -> bool:
        return True

    def as_dict(self) -> dict[str, object]:
        return {
            "version": VERSION,
            "method": self.method,
            "experiment": self.experiment,
            "model_name": MODEL_NAME,
            "seed": self.seed,
            "learning_rate": self.learning_rate,
            "label_smoothing": LABEL_SMOOTHING,
            "label_smoothing_space": "yes/no/maybe class-token logits only",
            "label_smoothing_distribution": "0.98 target, 0.01 each other class token",
            "loss_space": "full vocabulary at the single class-token position",
            "classification_objective_matches_v4": True,
            "class_weights": CLASS_WEIGHTS,
            "class_weight_reduction": (
                "mean(weight * sample_loss); no batch weight-sum division"
            ),
            "contextdrop": True,
            "contextdrop_probability": CONTEXTDROP_PROBABILITY,
            "lambda_consistency": LAMBDA_CONSISTENCY,
            "protected_sections": list(PROTECTED_SECTIONS),
            "preferred_drop_sections": list(PREFERRED_DROP_SECTIONS),
            "supervised_tokens": "one class token; prompt/EOS/padding excluded",
            "epochs": EPOCHS,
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
            "precision": "bf16 required",
            "evaluation_strategy": "epoch",
            "checkpoint_strategy": "epoch",
            "train_validation_source": str(TRAIN_VALIDATION_DIR.relative_to(PROJECT_ROOT)),
            "reused_split_manifest": str(V1_SPLIT_MANIFEST.relative_to(PROJECT_ROOT)),
            "final_test_source": str(TEST_DATA_PATH.relative_to(PROJECT_ROOT)),
        }
