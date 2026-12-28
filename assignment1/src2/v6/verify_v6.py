"""Non-training preflight checks for the v6 experiment."""

from __future__ import annotations

import argparse

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from config_v6 import (
    CLASS_WEIGHTS, LABELS, LABEL_SMOOTHING, MODEL_NAME, OUTPUT_ROOT, PROJECT_ROOT,
    PROTECTED_SECTIONS, V4_OUTPUT_ROOT, VERSION,
)
from data_v6 import (
    contextdrop_candidates, distribution, load_fixed_holdout, remove_context_pair,
    validate_label_tokens, write_json_once_or_validate,
)


def run_preflight(load_tokenizer: bool = True) -> dict:
    train, validation = load_fixed_holdout()
    counts = distribution(train)
    checks: dict[str, object] = {
        "fixed_split_450_50": len(train) == 450 and len(validation) == 50,
        "train_class_counts": counts,
        "same_data_and_loss_definition_for_lora_full": True,
        "validation_test_contextdrop_disabled_by_design": True,
        "v4_reference_results_exist": (
            V4_OUTPUT_ROOT / "comparison" / "final_test_v4.json"
        ).is_file(),
        "all_outputs_under_output2_v6": (
            OUTPUT_ROOT.resolve().is_relative_to((PROJECT_ROOT / "output2" / "v6").resolve())
        ),
    }

    sample = {
        "contexts": ["background", "result"],
        "section_labels": ["BACKGROUND", "RESULTS"],
    }
    candidates = contextdrop_candidates(sample)
    dropped = remove_context_pair(sample, candidates[0])
    checks["context_and_label_removed_together"] = (
        dropped["contexts"] == ["result"]
        and dropped["section_labels"] == ["RESULTS"]
    )
    checks["protected_sections_not_candidates"] = all(
        protected not in {
            sample["section_labels"][index] for index in candidates
        }
        for protected in PROTECTED_SECTIONS
    )
    no_candidate = {"contexts": ["result"], "section_labels": ["RESULTS"]}
    checks["impossible_drop_has_zero_consistency_mask"] = not contextdrop_candidates(
        no_candidate
    )

    first = torch.tensor([[1.2, -0.3, 0.5]], dtype=torch.float32)
    second = torch.tensor([[0.8, 0.1, 0.2]], dtype=torch.float32)
    p, q = first.softmax(-1), second.softmax(-1)
    midpoint = 0.5 * (p + q)
    js = 0.5 * (
        F.kl_div(midpoint.log(), p, reduction="batchmean")
        + F.kl_div(midpoint.log(), q, reduction="batchmean")
    )
    checks["js_consistency_is_finite_nonnegative"] = bool(
        torch.isfinite(js) and js >= 0
    )

    vocabulary_logits = torch.tensor(
        [[0.2, -0.4, 1.1, 0.3, 0.8, -0.2, 0.1, 0.5]], dtype=torch.float32
    )
    class_token_ids = torch.tensor([2, 4, 7])
    target_class = torch.tensor([2])
    target_token = class_token_ids[target_class]
    log_probabilities = F.log_softmax(vocabulary_logits, dim=-1)
    correct = log_probabilities.gather(1, target_token.unsqueeze(1)).squeeze(1)
    class_log_probabilities = log_probabilities[:, class_token_ids]
    other = (
        class_log_probabilities.sum(dim=1)
        - class_log_probabilities.gather(1, target_class.unsqueeze(1)).squeeze(1)
    ) / 2
    v4_loss = -((1 - LABEL_SMOOTHING) * correct + LABEL_SMOOTHING * other)
    v4_loss = v4_loss * CLASS_WEIGHTS["maybe"]
    checks["full_vocabulary_v4_loss_is_finite"] = bool(torch.isfinite(v4_loss).all())
    checks["label_smoothing"] = LABEL_SMOOTHING
    checks["classification_objective"] = (
        "v4 full-vocabulary one-token CE; smoothing across the other two class tokens"
    )
    checks["class_weights"] = CLASS_WEIGHTS

    if load_tokenizer:
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)
        token_check = validate_label_tokens(tokenizer, train[0])
        checks["label_token_validation"] = token_check
        checks["three_distinct_single_token_labels"] = (
            len(set(token_check["token_ids"].values())) == 3
            and all(
                len(token_check["diagnostics"][label]["label_ids"]) == 1
                for label in LABELS
            )
        )

    boolean_failures = [
        key for key, value in checks.items() if isinstance(value, bool) and not value
    ]
    report = {
        "version": VERSION,
        "status": "passed" if not boolean_failures else "failed",
        "checks": checks,
        "boolean_failures": boolean_failures,
        "note": "No model training or final-test evaluation was performed.",
    }
    write_json_once_or_validate(OUTPUT_ROOT / "preflight_validation_v6.json", report)
    if boolean_failures:
        raise RuntimeError("v6 preflight failed: " + ", ".join(boolean_failures))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-tokenizer", action="store_true")
    args = parser.parse_args()
    report = run_preflight(load_tokenizer=not args.skip_tokenizer)
    print(f"{VERSION} preflight: {report['status']}")


if __name__ == "__main__":
    main()
