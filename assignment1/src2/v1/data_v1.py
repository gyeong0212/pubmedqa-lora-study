"""Load only pqal_fold3 and prepare the fixed v1 450/50 hold-out split."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from datasets import Dataset

from config_v1 import (
    LABELS,
    OUTPUT_ROOT,
    PROJECT_ROOT,
    SOURCE_DATA_DIR,
    TEST_DATA_PATH,
    TEST_SIZE,
    TRAIN_SIZE,
    VALIDATION_SIZE,
    VERSION,
)

IGNORE_INDEX = -100
SYSTEM_PROMPT = (
    "You are answering a biomedical research question. "
    "Read the question and contexts carefully. "
    "Answer with exactly one word: yes, no, or maybe. "
    "Do not provide an explanation."
)


def _read_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def write_json_new(path: Path, value: Any) -> None:
    """Create a JSON artifact without ever overwriting an existing file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def load_records(path: Path) -> list[dict[str, Any]]:
    data = _read_json(path)
    if not isinstance(data, dict):
        raise ValueError(f"Expected a PMID-keyed JSON object: {path}")

    rows: list[dict[str, Any]] = []
    for pmid, sample in data.items():
        question = str(sample.get("QUESTION", "")).strip()
        contexts = [str(value).strip() for value in sample.get("CONTEXTS", [])]
        sections = [str(value).strip() for value in sample.get("LABELS", [])]
        answer = str(sample.get("final_decision", "")).strip().lower()
        if (
            not question
            or not contexts
            or len(contexts) != len(sections)
            or answer not in LABELS
        ):
            raise ValueError(f"Invalid PubMedQA record {pmid!r} in {path}.")
        rows.append(
            {
                "pmid": str(pmid),
                "question": question,
                "contexts": contexts,
                "section_labels": sections,
                "label": answer,
            }
        )
    return rows


def _distribution(rows: list[dict[str, Any]]) -> dict[str, int]:
    counts = Counter(row["label"] for row in rows)
    return {label: counts[label] for label in LABELS}


def load_fixed_holdout() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Use pqal_fold3's existing stratified train/dev split and no other data."""
    expected = (PROJECT_ROOT / "pubmedqa_official" / "data" / "pqal_fold3").resolve()
    if SOURCE_DATA_DIR.resolve() != expected or SOURCE_DATA_DIR.name != "pqal_fold3":
        raise RuntimeError("v1 is restricted to the pqal_fold3 data directory.")

    train = load_records(SOURCE_DATA_DIR / "train_set.json")
    validation = load_records(SOURCE_DATA_DIR / "dev_set.json")
    train_ids = {row["pmid"] for row in train}
    validation_ids = {row["pmid"] for row in validation}
    if len(train) != TRAIN_SIZE or len(validation) != VALIDATION_SIZE:
        raise ValueError("pqal_fold3 must contain exactly 450 train and 50 validation rows.")
    if len(train_ids) != TRAIN_SIZE or len(validation_ids) != VALIDATION_SIZE:
        raise ValueError("Duplicate PMIDs were found within the hold-out split.")
    if train_ids & validation_ids:
        raise ValueError("Train and validation PMIDs must be disjoint.")
    if set(_distribution(train)) != set(LABELS) or set(_distribution(validation)) != set(LABELS):
        raise ValueError("Every split must contain yes, no, and maybe samples.")
    return train, validation


def load_final_test(
    train: list[dict[str, Any]], validation: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Load the one explicitly identified final test file after model selection."""
    expected = PROJECT_ROOT / "pubmedqa_official" / "data" / "test_set.json"
    if TEST_DATA_PATH.resolve() != expected.resolve() or TEST_DATA_PATH.name != "test_set.json":
        raise RuntimeError(
            "Final test data is not unambiguously configured. Expected path: "
            f"{expected}"
        )
    if not TEST_DATA_PATH.is_file():
        raise FileNotFoundError(
            "Final test data was not found; no substitute file will be used. "
            f"Required path: {TEST_DATA_PATH}"
        )
    test = load_records(TEST_DATA_PATH)
    test_ids = {row["pmid"] for row in test}
    development_ids = {row["pmid"] for row in train + validation}
    if len(test) != TEST_SIZE or len(test_ids) != TEST_SIZE:
        raise ValueError(f"Final test_set.json must contain {TEST_SIZE} distinct PMIDs.")
    if test_ids & development_ids:
        raise ValueError("Final test PMIDs overlap with pqal_fold3 train/validation PMIDs.")
    if set(_distribution(test)) != set(LABELS):
        raise ValueError("Final test data must contain yes, no, and maybe samples.")
    return test


def ensure_split_manifest(
    train: list[dict[str, Any]], validation: list[dict[str, Any]]
) -> Path:
    """Persist and subsequently verify the one shared split for every run."""
    path = OUTPUT_ROOT / "data_split_manifest_v1.json"
    manifest = {
        "version": VERSION,
        "strategy": "single fixed stratified hold-out",
        "source_directory": str(SOURCE_DATA_DIR.relative_to(PROJECT_ROOT)),
        "train": {
            "size": len(train),
            "class_distribution": _distribution(train),
            "pmids": [row["pmid"] for row in train],
        },
        "validation": {
            "size": len(validation),
            "class_distribution": _distribution(validation),
            "pmids": [row["pmid"] for row in validation],
        },
    }
    if path.exists():
        if _read_json(path) != manifest:
            raise RuntimeError(
                "The existing v1 split manifest differs from pqal_fold3; refusing to overwrite it."
            )
    else:
        write_json_new(path, manifest)
    return path


def build_messages(row: dict[str, Any]) -> list[dict[str, str]]:
    contexts = "\n\n".join(
        f"[{section.upper()}]\n{text}"
        for section, text in zip(row["section_labels"], row["contexts"])
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"Question:\n{row['question']}\n\n"
                f"Contexts:\n{contexts}\n\nAnswer:"
            ),
        },
    ]


def tokenize_record(row: dict[str, Any], tokenizer, max_length: int) -> dict[str, Any]:
    # Transformers 5 may return BatchEncoding rather than a bare list when
    # apply_chat_template(tokenize=True) is used. Render first, then encode, so
    # input_ids are consistently a list of integers across supported versions.
    prompt_text = tokenizer.apply_chat_template(
        build_messages(row), tokenize=False, add_generation_prompt=True
    )
    if not isinstance(prompt_text, str):
        raise TypeError("The tokenizer chat template must render to text.")
    prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
    if not prompt_ids or not all(isinstance(token_id, int) for token_id in prompt_ids):
        raise TypeError("Tokenized prompt input_ids must be a non-empty integer list.")
    answer_ids = tokenizer.encode(row["label"], add_special_tokens=False)
    if len(answer_ids) != 1:
        raise ValueError(
            f"Expected final_decision {row['label']!r} to be one token, got {answer_ids}."
        )
    if max_length <= len(answer_ids):
        raise ValueError("max_length is too short for an answer token.")
    prompt_ids = prompt_ids[-(max_length - len(answer_ids)) :]
    input_ids = prompt_ids + answer_ids
    return {
        "input_ids": input_ids,
        "attention_mask": [1] * len(input_ids),
        "labels": [IGNORE_INDEX] * len(prompt_ids) + answer_ids,
    }


def prepare_dataset(rows: list[dict[str, Any]], tokenizer, max_length: int) -> Dataset:
    return Dataset.from_list(rows).map(
        lambda row: tokenize_record(row, tokenizer, max_length),
        remove_columns=list(rows[0]),
        desc=f"Tokenizing PubMedQA {VERSION}",
    )


@dataclass
class CausalLMDataCollator:
    tokenizer: Any

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        model_inputs = [
            {"input_ids": row["input_ids"], "attention_mask": row["attention_mask"]}
            for row in features
        ]
        batch = self.tokenizer.pad(
            model_inputs, padding=True, pad_to_multiple_of=8, return_tensors="pt"
        )
        padded_length = int(batch["input_ids"].shape[1])
        batch["labels"] = torch.tensor(
            [
                row["labels"] + [IGNORE_INDEX] * (padded_length - len(row["labels"]))
                for row in features
            ],
            dtype=torch.long,
        )
        return batch
