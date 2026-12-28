"""Immutable split reuse and class-token-only examples for PubMedQA add_v11."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from datasets import Dataset

from config_add_v11 import (
    BASE_TRAIN_SIZE,
    LABELS,
    OUTPUT_ROOT,
    PQAA_ADDED_SIZE, #PQAA_MAYBE_SIZE,
    PROJECT_ROOT,
    TEST_DATA_PATH,
    TEST_SIZE,
    TRAIN_DATA_PATH,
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
            "pmid": str(pmid), "question": question, "contexts": contexts,
            "section_labels": sections, "label": answer,
        })
    return rows


def distribution(rows: list[dict[str, Any]]) -> dict[str, int]:
    counts = Counter(row["label"] for row in rows)
    return {label: counts[label] for label in LABELS}


def _order_by_manifest(rows, expected_pmids, split_name):
    by_pmid = {row["pmid"]: row for row in rows}
    if len(by_pmid) != len(rows) or set(by_pmid) != set(expected_pmids):
        raise ValueError(f"{split_name} does not match the v1 split manifest.")
    return [by_pmid[pmid] for pmid in expected_pmids]


def _split_base_and_pqaa(rows, expected_pmids):
    """Keep the immutable v1 train order, then append the 50 PQAA maybe rows."""
    by_pmid = {row["pmid"]: row for row in rows}
    if len(by_pmid) != len(rows):
        raise ValueError("The augmented training source contains duplicate PMIDs.")
    expected = set(expected_pmids)
    missing = expected - set(by_pmid)
    if missing:
        raise ValueError(
            f"The augmented training source is missing {len(missing)} v1 train PMIDs."
        )
    base = [by_pmid[pmid] for pmid in expected_pmids]
    pqaa = [row for row in rows if row["pmid"] not in expected]
    if len(base) != BASE_TRAIN_SIZE or len(pqaa) != PQAA_ADDED_SIZE:
        raise ValueError(
            "Expected exactly 450 immutable base rows plus 50 added PQAA rows."
        )
    expected_distribution = {
        "yes": 50,
        "no": 50,
        "maybe": 50,
    }
    if distribution(pqaa) != expected_distribution:
        raise ValueError(
            f"Expected PQAA distribution {expected_distribution}, "
            f"found {distribution(pqaa)}."
        )
    #if any(row["label"] != "maybe" for row in pqaa):
     #   raise ValueError("Every added PQAA row must have label 'maybe'.")
    return base, pqaa


def load_fixed_holdout() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if not V1_SPLIT_MANIFEST.is_file():
        raise FileNotFoundError(f"Required immutable split manifest: {V1_SPLIT_MANIFEST}")
    manifest = read_json(V1_SPLIT_MANIFEST)
    base_train, pqaa_train = _split_base_and_pqaa(
        load_records(TRAIN_DATA_PATH), manifest["train"]["pmids"]
    )
    train = base_train + pqaa_train
    validation = _order_by_manifest(
        load_records(TRAIN_VALIDATION_DIR / "dev_set.json"),
        manifest["validation"]["pmids"], "validation",
    )
    if len(train) != TRAIN_SIZE or len(validation) != VALIDATION_SIZE:
        raise ValueError("Expected exactly 500 training and 50 validation samples.")
    if {row["pmid"] for row in train} & {row["pmid"] for row in validation}:
        raise ValueError("Train and validation PMIDs overlap.")
    record = {
        "version": VERSION,
        "strategy": (
            "v1 ordered 450-example training split with 150 PQAA examples "
            "(50 yes, 50 no, 50 maybe) appended; unchanged v1 validation hold-out"
        ),
        "v1_manifest": str(V1_SPLIT_MANIFEST.relative_to(PROJECT_ROOT)),
        "train_source": str(TRAIN_DATA_PATH.relative_to(PROJECT_ROOT)),
        "validation_source": str(
            (TRAIN_VALIDATION_DIR / "dev_set.json").relative_to(PROJECT_ROOT)
        ),
        "train": {"size": len(train), "class_distribution": distribution(train),
                  "base_size": len(base_train), "pqaa_added_size": len(pqaa_train),
                  "pqaa_added_pmids": [row["pmid"] for row in pqaa_train],
                  "pmids": [row["pmid"] for row in train]},
        "validation": {"size": len(validation), "class_distribution": distribution(validation),
                       "pmids": [row["pmid"] for row in validation]},
    }
    write_json_once_or_validate(OUTPUT_ROOT / "data_split_manifest_add_v11.json", record)
    return train, validation


def load_final_test(train, validation) -> list[dict[str, Any]]:
    expected = PROJECT_ROOT / "pubmedqa_official" / "data" / "test_set.json"
    if TEST_DATA_PATH.resolve() != expected.resolve() or not TEST_DATA_PATH.is_file():
        raise FileNotFoundError(f"Required final test file; no substitute allowed: {expected}")
    test = load_records(TEST_DATA_PATH)
    ids = {row["pmid"] for row in test}
    if len(test) != TEST_SIZE or len(ids) != TEST_SIZE:
        raise ValueError(f"Final test must contain {TEST_SIZE} distinct samples.")
    if ids & {row["pmid"] for row in train + validation}:
        raise ValueError("Final test overlaps with train/validation.")
    return test


def build_messages(row: dict[str, Any]) -> list[dict[str, str]]:
    contexts = "\n\n".join(
        f"[{section.upper()}]\n{text}"
        for section, text in zip(row["section_labels"], row["contexts"])
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": (
            f"Question:\n{row['question']}\n\nContexts:\n{contexts}\n\nAnswer:"
        )},
    ]


def validate_label_tokens(tokenizer, example_row: dict[str, Any]) -> dict[str, Any]:
    prompt_messages = build_messages(example_row)
    prompt_text = tokenizer.apply_chat_template(
        prompt_messages, tokenize=False, add_generation_prompt=True
    )
    if not isinstance(prompt_text, str):
        raise TypeError("Chat template must render to text.")
    token_map = {}
    diagnostics = {}
    for label in LABELS:
        full_text = tokenizer.apply_chat_template(
            [*prompt_messages, {"role": "assistant", "content": label}],
            tokenize=False, add_generation_prompt=False,
        )
        if not full_text.startswith(prompt_text):
            raise ValueError("Chat template does not preserve the assistant prompt prefix.")
        suffix_text = full_text[len(prompt_text):]
        label_ids = tokenizer.encode(label, add_special_tokens=False)
        suffix_ids = tokenizer.encode(suffix_text, add_special_tokens=False)
        diagnostics[label] = {
            "label_text": label, "label_ids": label_ids,
            "assistant_suffix_text_repr": repr(suffix_text),
            "assistant_suffix_ids": suffix_ids,
        }
        if len(label_ids) != 1:
            raise ValueError(
                f"Label {label!r} is not one token in the exact prompt format: {label_ids}. "
                "add_v11 refuses to use only a partial label sequence."
            )
        if not suffix_ids or suffix_ids[0] != label_ids[0]:
            raise ValueError(f"Leading-space/context token mismatch for label {label!r}.")
        token_map[label] = label_ids[0]
    if len(set(token_map.values())) != len(LABELS):
        raise ValueError("yes/no/maybe must use distinct class token IDs.")
    return {"token_ids": token_map, "diagnostics": diagnostics}


def tokenize_record(row, tokenizer, max_length: int, token_ids: dict[str, int]):
    prompt_text = tokenizer.apply_chat_template(
        build_messages(row), tokenize=False, add_generation_prompt=True
    )
    prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
    class_token = token_ids[row["label"]]
    if max_length < 2:
        raise ValueError("max_length must fit prompt context plus a class token.")
    prompt_ids = prompt_ids[-(max_length - 1):]
    input_ids = prompt_ids + [class_token]
    return {
        "input_ids": input_ids,
        "attention_mask": [1] * len(input_ids),
        "labels": [IGNORE_INDEX] * len(prompt_ids) + [class_token],
        "class_index": LABELS.index(row["label"]),
    }


def prepare_dataset(rows, tokenizer, max_length: int, token_ids: dict[str, int]) -> Dataset:
    return Dataset.from_list(rows).map(
        lambda row: tokenize_record(row, tokenizer, max_length, token_ids),
        remove_columns=list(rows[0]), desc=f"Tokenizing PubMedQA {VERSION}",
    )


@dataclass
class ClassTokenCollator:
    tokenizer: Any

    def __call__(self, features):
        inputs = [
            {"input_ids": row["input_ids"], "attention_mask": row["attention_mask"]}
            for row in features
        ]
        batch = self.tokenizer.pad(
            inputs, padding=True, pad_to_multiple_of=8, return_tensors="pt"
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
    PQAA_ADDED_SIZE,
