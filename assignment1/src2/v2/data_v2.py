"""Strict v1-split reuse and completion-token preparation for PubMedQA v2."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from datasets import Dataset

from config_v2 import (
    LABELS,
    OUTPUT_ROOT,
    PROJECT_ROOT,
    TEST_DATA_PATH,
    TEST_SIZE,
    TRAIN_SIZE,
    TRAIN_VALIDATION_DIR,
    VALIDATION_SIZE,
    V1_SPLIT_MANIFEST,
    VERSION,
)

IGNORE_INDEX = -100
SYSTEM_PROMPT = (
    "You are answering a biomedical research question. "
    "Read the question and contexts carefully. "
    "Answer with exactly one word: yes, no, or maybe. "
    "Do not provide an explanation."
)


def read_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def write_json_new(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def write_json_once_or_validate(path: Path, value: Any) -> None:
    if path.exists():
        if read_json(path) != value:
            raise RuntimeError(f"Existing artifact differs; refusing to overwrite: {path}")
        return
    write_json_new(path, value)


def load_records(path: Path) -> list[dict[str, Any]]:
    data = read_json(path)
    if not isinstance(data, dict):
        raise ValueError(f"Expected a PMID-keyed JSON object: {path}")
    rows = []
    for pmid, sample in data.items():
        question = str(sample.get("QUESTION", "")).strip()
        contexts = [str(value).strip() for value in sample.get("CONTEXTS", [])]
        sections = [str(value).strip() for value in sample.get("LABELS", [])]
        answer = str(sample.get("final_decision", "")).strip().lower()
        if not question or not contexts or len(contexts) != len(sections) or answer not in LABELS:
            raise ValueError(f"Invalid PubMedQA record {pmid!r} in {path}.")
        rows.append({
            "pmid": str(pmid),
            "question": question,
            "contexts": contexts,
            "section_labels": sections,
            "label": answer,
        })
    return rows


def distribution(rows: list[dict[str, Any]]) -> dict[str, int]:
    counts = Counter(row["label"] for row in rows)
    return {label: counts[label] for label in LABELS}


def _order_by_manifest(
    rows: list[dict[str, Any]], expected_pmids: list[str], split_name: str
) -> list[dict[str, Any]]:
    by_pmid = {row["pmid"]: row for row in rows}
    if len(by_pmid) != len(rows) or set(by_pmid) != set(expected_pmids):
        raise ValueError(f"{split_name} does not match the immutable v1 split manifest.")
    return [by_pmid[pmid] for pmid in expected_pmids]


def load_fixed_holdout() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if not V1_SPLIT_MANIFEST.is_file():
        raise FileNotFoundError(f"Required v1 split manifest is missing: {V1_SPLIT_MANIFEST}")
    manifest = read_json(V1_SPLIT_MANIFEST)
    train = load_records(TRAIN_VALIDATION_DIR / "train_set.json")
    validation = load_records(TRAIN_VALIDATION_DIR / "dev_set.json")
    train = _order_by_manifest(train, manifest["train"]["pmids"], "train")
    validation = _order_by_manifest(
        validation, manifest["validation"]["pmids"], "validation"
    )
    if len(train) != TRAIN_SIZE or len(validation) != VALIDATION_SIZE:
        raise ValueError("The reused hold-out must contain exactly 450/50 samples.")
    if {row["pmid"] for row in train} & {row["pmid"] for row in validation}:
        raise ValueError("Train and validation PMIDs overlap.")
    v2_manifest = {
        "version": VERSION,
        "strategy": "exact reuse of the immutable v1 stratified hold-out",
        "v1_manifest": str(V1_SPLIT_MANIFEST.relative_to(PROJECT_ROOT)),
        "train": {
            "size": len(train),
            "class_distribution": distribution(train),
            "pmids": [row["pmid"] for row in train],
        },
        "validation": {
            "size": len(validation),
            "class_distribution": distribution(validation),
            "pmids": [row["pmid"] for row in validation],
        },
    }
    write_json_once_or_validate(OUTPUT_ROOT / "data_split_manifest_v2.json", v2_manifest)
    return train, validation


def load_final_test(
    train: list[dict[str, Any]], validation: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    expected = PROJECT_ROOT / "pubmedqa_official" / "data" / "test_set.json"
    if TEST_DATA_PATH.resolve() != expected.resolve() or not TEST_DATA_PATH.is_file():
        raise FileNotFoundError(
            "The unambiguous final test file is required; no substitute will be used: "
            f"{expected}"
        )
    test = load_records(TEST_DATA_PATH)
    test_ids = {row["pmid"] for row in test}
    if len(test) != TEST_SIZE or len(test_ids) != TEST_SIZE:
        raise ValueError(f"Final test data must contain {TEST_SIZE} distinct samples.")
    if test_ids & {row["pmid"] for row in train + validation}:
        raise ValueError("Final test data overlaps with training or validation data.")
    return test


def build_messages(row: dict[str, Any]) -> list[dict[str, str]]:
    contexts = "\n\n".join(
        f"[{section.upper()}]\n{text}"
        for section, text in zip(row["section_labels"], row["contexts"])
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": f"Question:\n{row['question']}\n\nContexts:\n{contexts}\n\nAnswer:",
        },
    ]


def tokenize_record(row: dict[str, Any], tokenizer, max_length: int) -> dict[str, Any]:
    prompt_messages = build_messages(row)
    full_messages = [*prompt_messages, {"role": "assistant", "content": row["label"]}]
    prompt_text = tokenizer.apply_chat_template(
        prompt_messages, tokenize=False, add_generation_prompt=True
    )
    full_text = tokenizer.apply_chat_template(
        full_messages, tokenize=False, add_generation_prompt=False
    )
    if not isinstance(prompt_text, str) or not full_text.startswith(prompt_text):
        raise ValueError("The tokenizer chat template does not preserve the prompt prefix.")
    prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
    completion_ids = tokenizer.encode(full_text[len(prompt_text):], add_special_tokens=False)
    answer_ids = tokenizer.encode(row["label"], add_special_tokens=False)
    if len(answer_ids) != 1 or not completion_ids or completion_ids[0] != answer_ids[0]:
        raise ValueError(f"Could not identify the answer token for {row['label']!r}.")
    if len(completion_ids) >= max_length:
        raise ValueError("Assistant answer and termination tokens exceed max_length.")
    prompt_ids = prompt_ids[-(max_length - len(completion_ids)):]
    input_ids = prompt_ids + completion_ids
    return {
        "input_ids": input_ids,
        "attention_mask": [1] * len(input_ids),
        "labels": [IGNORE_INDEX] * len(prompt_ids) + completion_ids,
        "class_index": LABELS.index(row["label"]),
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
        length = int(batch["input_ids"].shape[1])
        batch["labels"] = torch.tensor([
            row["labels"] + [IGNORE_INDEX] * (length - len(row["labels"]))
            for row in features
        ], dtype=torch.long)
        batch["class_index"] = torch.tensor(
            [row["class_index"] for row in features], dtype=torch.long
        )
        return batch
