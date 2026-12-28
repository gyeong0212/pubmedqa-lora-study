"""Immutable split reuse and class-token-only examples for PubMedQA v6."""

from __future__ import annotations

import json
import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from datasets import Dataset

from config_v6 import (
    CONTEXTDROP_PROBABILITY,
    LABELS,
    OUTPUT_ROOT,
    PREFERRED_DROP_SECTIONS,
    PROJECT_ROOT,
    PROTECTED_SECTIONS,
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


def load_fixed_holdout() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if not V1_SPLIT_MANIFEST.is_file():
        raise FileNotFoundError(f"Required immutable split manifest: {V1_SPLIT_MANIFEST}")
    manifest = read_json(V1_SPLIT_MANIFEST)
    train = _order_by_manifest(
        load_records(TRAIN_VALIDATION_DIR / "train_set.json"),
        manifest["train"]["pmids"], "train",
    )
    validation = _order_by_manifest(
        load_records(TRAIN_VALIDATION_DIR / "dev_set.json"),
        manifest["validation"]["pmids"], "validation",
    )
    if len(train) != TRAIN_SIZE or len(validation) != VALIDATION_SIZE:
        raise ValueError("The reused hold-out must contain exactly 450/50 samples.")
    if {row["pmid"] for row in train} & {row["pmid"] for row in validation}:
        raise ValueError("Train and validation PMIDs overlap.")
    record = {
        "version": VERSION,
        "strategy": "exact ordered reuse of v1 stratified 450/50 hold-out",
        "v1_manifest": str(V1_SPLIT_MANIFEST.relative_to(PROJECT_ROOT)),
        "train": {"size": len(train), "class_distribution": distribution(train),
                  "pmids": [row["pmid"] for row in train]},
        "validation": {"size": len(validation), "class_distribution": distribution(validation),
                       "pmids": [row["pmid"] for row in validation]},
    }
    write_json_once_or_validate(OUTPUT_ROOT / "data_split_manifest_v6.json", record)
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


def normalized_section(value: str) -> str:
    return " ".join(str(value).strip().upper().replace("_", " ").split())


def contextdrop_candidates(row: dict[str, Any]) -> list[int]:
    def contains(section: str, candidates: tuple[str, ...]) -> bool:
        return any(value in section for value in candidates)

    normalized = [normalized_section(section) for section in row["section_labels"]]
    eligible = [
        index for index, section in enumerate(normalized)
        if not contains(section, PROTECTED_SECTIONS)
    ]
    preferred = [
        index for index in eligible
        if contains(normalized[index], PREFERRED_DROP_SECTIONS)
    ]
    return preferred or eligible


def remove_context_pair(row: dict[str, Any], index: int) -> dict[str, Any]:
    if not 0 <= index < len(row["contexts"]):
        raise IndexError("ContextDrop index is out of range.")
    dropped = dict(row)
    dropped["contexts"] = [
        value for position, value in enumerate(row["contexts"]) if position != index
    ]
    dropped["section_labels"] = [
        value for position, value in enumerate(row["section_labels"]) if position != index
    ]
    if len(dropped["contexts"]) != len(dropped["section_labels"]):
        raise RuntimeError("ContextDrop must remove CONTEXTS and LABELS together.")
    return dropped


def deterministic_contextdrop(row: dict[str, Any]) -> tuple[dict[str, Any], bool, str | None]:
    candidates = contextdrop_candidates(row)
    if len(row["contexts"]) <= 1 or not candidates:
        return row, False, None
    index = candidates[0]
    return remove_context_pair(row, index), True, normalized_section(row["section_labels"][index])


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
            "leading_space_included": bool(suffix_text[:1].isspace()),
            "tokenized_sequence": tokenizer.convert_ids_to_tokens(suffix_ids),
        }
        if len(label_ids) != 1:
            raise ValueError(
                f"Label {label!r} is not one token in the exact prompt format: {label_ids}. "
                "v6 refuses to use only a partial label sequence."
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


def prepare_contextdrop_dataset(
    rows, tokenizer, max_length: int, token_ids: dict[str, int], seed: int
) -> Dataset:
    rng = random.Random(seed)
    encoded = []
    for row in rows:
        full = tokenize_record(row, tokenizer, max_length, token_ids)
        candidates = contextdrop_candidates(row) if len(row["contexts"]) > 1 else []
        applied = bool(candidates) and rng.random() < CONTEXTDROP_PROBABILITY
        if applied:
            drop_index = rng.choice(candidates)
            dropped_section = normalized_section(row["section_labels"][drop_index])
            dropped_row = remove_context_pair(row, drop_index)
            dropped = tokenize_record(dropped_row, tokenizer, max_length, token_ids)
        else:
            dropped_section = None
            dropped = full
        encoded.append({
            **full,
            "dropped_input_ids": dropped["input_ids"],
            "dropped_attention_mask": dropped["attention_mask"],
            "dropped_labels": dropped["labels"],
            "contextdrop_applied": int(applied),
            "dropped_section_label": dropped_section or "",
        })
    return Dataset.from_list(encoded)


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
        if "dropped_input_ids" in features[0]:
            dropped = self.tokenizer.pad(
                [{"input_ids": row["dropped_input_ids"],
                  "attention_mask": row["dropped_attention_mask"]} for row in features],
                padding=True, pad_to_multiple_of=8, return_tensors="pt",
            )
            dropped_length = int(dropped["input_ids"].shape[1])
            batch["dropped_input_ids"] = dropped["input_ids"]
            batch["dropped_attention_mask"] = dropped["attention_mask"]
            batch["dropped_labels"] = torch.tensor([
                row["dropped_labels"] + [IGNORE_INDEX] * (
                    dropped_length - len(row["dropped_labels"])
                ) for row in features
            ], dtype=torch.long)
            batch["contextdrop_applied"] = torch.tensor(
                [row["contextdrop_applied"] for row in features], dtype=torch.bool
            )
            batch["dropped_section_label"] = [
                row["dropped_section_label"] for row in features
            ]
        return batch
