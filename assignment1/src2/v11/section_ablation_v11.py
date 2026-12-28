"""Measure v11 Full ensemble dependence on abstract sections without retraining."""

from __future__ import annotations

import gc
import json
from collections import Counter
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from config_v11 import EVAL_BATCH_SIZE, LABELS, MAX_LENGTH, OUTPUT_ROOT, SEEDS, ExperimentConfig
from data_v11 import (
    IGNORE_INDEX,
    ClassTokenCollator,
    load_final_test,
    load_fixed_holdout,
    prepare_dataset,
    read_json,
    write_json_once_or_validate,
)
from train_v11 import _load_test_model, calculate_metrics, soft_vote


ABLATIONS = {
    "background": ("BACKGROUND", "INTRODUCTION", "RATIONALE", "CONTEXT"),
    "objective": ("OBJECTIVE", "AIM", "PURPOSE", "GOAL"),
    "methods": (
        "METHOD", "DESIGN", "SETTING", "PATIENT", "PARTICIPANT",
        "INTERVENTION", "SUBJECT",
    ),
    "results": ("RESULT", "FINDING"),
    "conclusion": ("CONCLUSION", "INTERPRETATION", "IMPLICATION"),
}

OUTPUT_DIR = OUTPUT_ROOT / "full_finetuning" / "section_ablation"
SELECTION_PATH = (
    OUTPUT_ROOT / "full_finetuning" / "validation_summary"
    / "hyperparameter_selection_v11.json"
)


def normalize(value: str) -> str:
    return " ".join(str(value).strip().upper().replace("_", " ").split())


def ablate_rows(rows: list[dict], terms: tuple[str, ...]):
    ablated, eligible, removed_labels = [], [], []
    for row in rows:
        remove = [
            index for index, section in enumerate(row["section_labels"])
            if any(term in normalize(section) for term in terms)
        ]
        remove_set = set(remove)
        kept_contexts = [
            value for index, value in enumerate(row["contexts"])
            if index not in remove_set
        ]
        kept_labels = [
            value for index, value in enumerate(row["section_labels"])
            if index not in remove_set
        ]
        # Never manufacture an empty abstract. Such a row is ineligible.
        applied = bool(remove) and bool(kept_contexts)
        if applied:
            changed = dict(row)
            changed["contexts"] = kept_contexts
            changed["section_labels"] = kept_labels
        else:
            changed = row
        ablated.append(changed)
        eligible.append(applied)
        removed_labels.append([
            normalize(row["section_labels"][index]) for index in remove
        ] if applied else [])
    return ablated, eligible, removed_labels


def score_loaded_model(model, tokenizer, rows, token_ids):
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
            scores = model(**inputs).logits[:, :-1, ordered_ids].float().cpu()
            shifted = labels[:, 1:]
            for index in range(labels.shape[0]):
                positions = torch.nonzero(
                    shifted[index] != IGNORE_INDEX, as_tuple=False
                ).flatten()
                if positions.numel() != 1:
                    raise RuntimeError("Ablation sample must have one class position.")
                logits = scores[index, int(positions[0])]
                probabilities = torch.softmax(logits, dim=0)
                original = rows[offset]
                predictions.append({
                    "pmid": original["pmid"],
                    "gold": original["label"],
                    "prediction": LABELS[int(probabilities.argmax())],
                    "class_probabilities": {
                        label: float(probabilities[i])
                        for i, label in enumerate(LABELS)
                    },
                })
                offset += 1
    del dataset, loader
    return predictions


def subset_metrics(rows, indices):
    return calculate_metrics(
        [rows[index]["gold"] for index in indices],
        [rows[index]["prediction"] for index in indices],
    )


def comparison(original, ablated, eligible):
    if len(original) != len(ablated) or len(original) != len(eligible):
        raise ValueError("Ablation output alignment differs.")
    result = {}
    for gold in (*LABELS, "all"):
        indices = [
            index for index, flag in enumerate(eligible)
            if flag and (gold == "all" or original[index]["gold"] == gold)
        ]
        if not indices:
            continue
        changes = Counter(
            (original[index]["prediction"], ablated[index]["prediction"])
            for index in indices
            if original[index]["prediction"] != ablated[index]["prediction"]
        )
        signed = {
            label: sum(
                ablated[index]["mean_class_probabilities"][label]
                - original[index]["mean_class_probabilities"][label]
                for index in indices
            ) / len(indices)
            for label in LABELS
        }
        absolute = {
            label: sum(abs(
                ablated[index]["mean_class_probabilities"][label]
                - original[index]["mean_class_probabilities"][label]
            ) for index in indices) / len(indices)
            for label in LABELS
        }
        original_metrics = subset_metrics(original, indices)
        ablated_metrics = subset_metrics(ablated, indices)
        result[gold] = {
            "eligible_count": len(indices),
            "prediction_change_count": sum(changes.values()),
            "prediction_change_rate": sum(changes.values()) / len(indices),
            "transitions": {
                f"{before}->{after}": count
                for (before, after), count in sorted(changes.items())
            },
            "mean_signed_probability_change": signed,
            "mean_absolute_probability_change": absolute,
            "original_metrics": original_metrics,
            "ablated_metrics": ablated_metrics,
            "accuracy_change": ablated_metrics["accuracy"] - original_metrics["accuracy"],
        }
    return result


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    train_rows, validation_rows = load_fixed_holdout()
    test_rows = load_final_test(train_rows, validation_rows)
    selection = read_json(SELECTION_PATH)["selected_setting"]
    original = read_json(
        OUTPUT_ROOT / "full_finetuning" / "test_soft_voting"
        / "soft_voting_predictions_v11.json"
    )
    variants = {
        name: ablate_rows(test_rows, terms)
        for name, terms in ABLATIONS.items()
    }

    for seed in SEEDS:
        missing = [
            name for name in ABLATIONS
            if not (OUTPUT_DIR / f"seed{seed}_{name}_predictions_v11.json").is_file()
        ]
        if not missing:
            print(f"Skipping completed seed {seed}", flush=True)
            continue
        config = ExperimentConfig("full", seed, selection["learning_rate"])
        summary = read_json(config.run_dir / "training_summary_v11.json")
        checkpoint = Path(selection["seed_best_checkpoints"][str(seed)])
        model, tokenizer = _load_test_model(
            "full", checkpoint, summary["label_token_ids"]
        )
        for name in missing:
            print(f"Scoring seed {seed}, remove {name}", flush=True)
            predictions = score_loaded_model(
                model, tokenizer, variants[name][0], summary["label_token_ids"]
            )
            write_json_once_or_validate(
                OUTPUT_DIR / f"seed{seed}_{name}_predictions_v11.json",
                predictions,
            )
        del model, tokenizer
        gc.collect()
        torch.cuda.empty_cache()

    final = {
        "version": "v11_section_ablation",
        "model": "v11 Full FT selected 3-seed soft-voting ensemble",
        "ablation_rule": "remove every context section whose normalized label contains a category term",
        "categories": {name: list(terms) for name, terms in ABLATIONS.items()},
        "results": {},
    }
    for name in ABLATIONS:
        prediction_sets = [
            read_json(OUTPUT_DIR / f"seed{seed}_{name}_predictions_v11.json")
            for seed in SEEDS
        ]
        ensemble, metrics = soft_vote(
            prediction_sets, include_seed_probabilities=True
        )
        ensemble_path = OUTPUT_DIR / f"ensemble_{name}_predictions_v11.json"
        write_json_once_or_validate(ensemble_path, ensemble)
        _, eligible, removed_labels = variants[name]
        final["results"][name] = {
            "eligible_count": sum(eligible),
            "removed_section_label_counts": dict(sorted(Counter(
                label for labels in removed_labels for label in labels
            ).items())),
            "all_500_metrics": metrics,
            "comparison_on_eligible_samples": comparison(original, ensemble, eligible),
            "ensemble_predictions": str(ensemble_path.relative_to(OUTPUT_ROOT.parent.parent)),
        }
    write_json_once_or_validate(
        OUTPUT_DIR / "section_ablation_summary_v11.json", final
    )
    print(json.dumps(final["results"], ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
