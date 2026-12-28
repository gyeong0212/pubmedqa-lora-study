"""v11과 같은 조건으로 학습하는 직접 구현 LoRA 실험.

학습: python3 -m src.v11_direct_experiment --train
평가: python3 -m src.v11_direct_experiment --test
"""

import argparse
import gc
import json
import os
import random
import statistics
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from torch.nn import functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.v11_direct_lora import attach_lora, load_lora, save_lora, verify_lora


MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
LABELS = ("yes", "no", "maybe")
SEEDS = (42, 43, 44)

RANK = 16
ALPHA = 32
LORA_DROPOUT = 0.05
LEARNING_RATE = 1e-5
BATCH_SIZE = 1
ACCUMULATION_STEPS = 8
EPOCHS = 4
PATIENCE = 2
WARMUP_STEPS = 23
WEIGHT_DECAY = 0.01
MAX_GRAD_NORM = 1.0
MAX_LENGTH = 2048
LABEL_SMOOTHING = 0.02
CLASS_WEIGHTS = (1.0, 1.0, 1.5)

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "pubmedqa/data"
FOLD_DIR = DATA_DIR / "pqal_fold3"
OUTPUT_DIR = Path(os.environ.get("DIRECT_LORA_OUTPUT_ROOT", str(ROOT / "checkpoints/v11_direct_lora"))).resolve()
IGNORE_INDEX = -100

SYSTEM_PROMPT = (
    "You are answering a biomedical research question. "
    "Read the question and contexts carefully. "
    "Answer with exactly one word: yes, no, or maybe. "
    "Do not provide an explanation."
)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def read_json(path):
    with open(path, encoding="utf-8") as file:
        return json.load(file)


def write_json(value, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as file:
        json.dump(value, file, ensure_ascii=False, indent=2)


def load_rows(path):
    rows = []
    for pmid, sample in read_json(path).items():
        rows.append(
            {
                "pmid": pmid,
                "question": sample["QUESTION"],
                "contexts": sample["CONTEXTS"],
                "sections": sample["LABELS"],
                "label": sample["final_decision"].lower(),
            }
        )
    return rows


def messages(row):
    context = "\n\n".join(
        f"[{section.upper()}]\n{text}"
        for section, text in zip(row["sections"], row["contexts"])
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"Question:\n{row['question']}\n\n"
                f"Contexts:\n{context}\n\nAnswer:"
            ),
        },
    ]


def get_label_token_ids(tokenizer):
    result = {}
    for label in LABELS:
        ids = tokenizer.encode(label, add_special_tokens=False)
        if len(ids) != 1:
            raise ValueError(f"{label} must be one token: {ids}")
        result[label] = ids[0]
    return result


class PubMedDataset(Dataset):
    def __init__(self, rows, tokenizer, label_ids):
        self.examples = []
        for row in rows:
            prompt = tokenizer.apply_chat_template(
                messages(row), tokenize=False, add_generation_prompt=True
            )
            prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
            prompt_ids = prompt_ids[-(MAX_LENGTH - 1) :]
            answer_id = label_ids[row["label"]]
            self.examples.append(
                {
                    "input_ids": prompt_ids + [answer_id],
                    "labels": [IGNORE_INDEX] * len(prompt_ids) + [answer_id],
                    "class_index": LABELS.index(row["label"]),
                }
            )

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        return self.examples[index]


def collate(examples, tokenizer):
    length = max(len(row["input_ids"]) for row in examples)
    length = ((length + 7) // 8) * 8
    input_ids, attention_mask, labels = [], [], []
    for row in examples:
        padding = length - len(row["input_ids"])
        input_ids.append(row["input_ids"] + [tokenizer.pad_token_id] * padding)
        attention_mask.append([1] * len(row["input_ids"]) + [0] * padding)
        labels.append(row["labels"] + [IGNORE_INDEX] * padding)
    return {
        "input_ids": torch.tensor(input_ids),
        "attention_mask": torch.tensor(attention_mask),
        "labels": torch.tensor(labels),
        "class_index": torch.tensor([row["class_index"] for row in examples]),
    }


def make_loader(rows, tokenizer, label_ids, shuffle=False, seed=42):
    return DataLoader(
        PubMedDataset(rows, tokenizer, label_ids),
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        generator=torch.Generator().manual_seed(seed),
        collate_fn=lambda rows: collate(rows, tokenizer),
    )


def model_logits(model, batch, label_ids):
    labels = batch["labels"]
    shifted = labels[:, 1:]
    valid = shifted.ne(IGNORE_INDEX)
    if bool((valid.sum(dim=1) != 1).any()):
        raise ValueError("each sample must have one answer token")

    positions = valid.long().argmax(dim=1)
    rows = torch.arange(labels.size(0), device=labels.device)
    output = model(
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"],
        use_cache=False,
    )
    logits = output.logits[:, :-1, :][rows, positions].float()
    return logits[:, label_ids], batch["class_index"]


def loss_function(logits, targets, training=True):
    log_probs = F.log_softmax(logits, dim=-1)
    correct = log_probs.gather(1, targets[:, None]).squeeze(1)
    smoothing = LABEL_SMOOTHING if training else 0.0
    other = (log_probs.sum(dim=1) - correct) / 2
    losses = -((1 - smoothing) * correct + smoothing * other)

    if training:
        weights = torch.tensor(
            CLASS_WEIGHTS, device=targets.device, dtype=losses.dtype
        )[targets]
        losses = weights * losses
    return losses.mean()


def calculate_metrics(gold, predicted):
    return {
        "accuracy": accuracy_score(gold, predicted),
        "macro_f1": f1_score(gold, predicted, labels=LABELS, average="macro"),
        "class_f1": dict(
            zip(LABELS, f1_score(gold, predicted, labels=LABELS, average=None))
        ),
        "confusion_matrix": confusion_matrix(
            gold, predicted, labels=LABELS
        ).tolist(),
    }


@torch.inference_mode()
def evaluate(model, loader, rows, label_ids, device):
    model.eval()
    gold, predicted, predictions, losses = [], [], [], []
    for index, cpu_batch in enumerate(loader):
        batch = {name: value.to(device) for name, value in cpu_batch.items()}
        logits, targets = model_logits(model, batch, label_ids)
        losses.append(float(loss_function(logits, targets, training=False)))
        probabilities = torch.softmax(logits, dim=-1)[0].cpu()
        prediction = LABELS[int(probabilities.argmax())]
        row = rows[index]
        gold.append(row["label"])
        predicted.append(prediction)
        predictions.append(
            {
                "pmid": row["pmid"],
                "gold": row["label"],
                "prediction": prediction,
                "probabilities": {
                    label: float(probabilities[i])
                    for i, label in enumerate(LABELS)
                },
            }
        )
    result = calculate_metrics(gold, predicted)
    result["loss"] = statistics.fmean(losses)
    return result, predictions


def build_model(device):
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, dtype=torch.bfloat16
    ).to(device)
    model = attach_lora(model, RANK, ALPHA, LORA_DROPOUT)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    verify_lora(model)
    return model


def make_scheduler(optimizer, total_steps):
    def scale(step):
        if step < WARMUP_STEPS:
            return step / WARMUP_STEPS
        return max(0.0, (total_steps - step) / (total_steps - WARMUP_STEPS))

    return LambdaLR(optimizer, scale)


def selection_score(result):
    minimum_f1 = min(result["class_f1"].values())
    return 0.4 * result["accuracy"] + 0.4 * result["macro_f1"] + 0.2 * minimum_f1


def train_seed(seed, tokenizer, train_rows, dev_rows, token_map, device):
    run_dir = OUTPUT_DIR / f"seed{seed}"
    result_path = run_dir / "result.json"
    if result_path.exists():
        return read_json(result_path)
    run_dir.mkdir(parents=True, exist_ok=True)

    set_seed(seed)
    model = build_model(device)
    ordered_ids = [token_map[label] for label in LABELS]
    train_loader = make_loader(train_rows, tokenizer, token_map, True, seed)
    dev_loader = make_loader(dev_rows, tokenizer, token_map)
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = AdamW(parameters, lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    steps_per_epoch = (len(train_loader) + ACCUMULATION_STEPS - 1) // ACCUMULATION_STEPS
    scheduler = make_scheduler(optimizer, steps_per_epoch * EPOCHS)

    history, best_score, best_loss, no_improvement = [], -1.0, float("inf"), 0
    for epoch in range(1, EPOCHS + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        train_losses = []
        for step, cpu_batch in enumerate(train_loader, start=1):
            batch = {name: value.to(device) for name, value in cpu_batch.items()}
            logits, targets = model_logits(model, batch, ordered_ids)
            loss = loss_function(logits, targets)
            (loss / ACCUMULATION_STEPS).backward()
            train_losses.append(float(loss.detach()))

            if step % ACCUMULATION_STEPS == 0 or step == len(train_loader):
                torch.nn.utils.clip_grad_norm_(parameters, MAX_GRAD_NORM)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

        dev_result, dev_predictions = evaluate(
            model, dev_loader, dev_rows, ordered_ids, device
        )
        score = selection_score(dev_result)
        history.append(
            {
                "epoch": epoch,
                "train_loss": statistics.fmean(train_losses),
                "dev": dev_result,
                "selection_score": score,
            }
        )
        print(
            f"seed={seed} epoch={epoch} "
            f"accuracy={dev_result['accuracy']:.4f} "
            f"macro_f1={dev_result['macro_f1']:.4f}"
        )

        improved = score > best_score
        tied_but_lower_loss = score == best_score and dev_result["loss"] < best_loss
        if improved or tied_but_lower_loss:
            best_score, best_loss = score, dev_result["loss"]
            save_lora(model, run_dir / "best_lora.pt")
            write_json(dev_predictions, run_dir / "dev_predictions.json")
        no_improvement = 0 if improved else no_improvement + 1
        if no_improvement >= PATIENCE:
            break

    best = max(
        history, key=lambda row: (row["selection_score"], -row["dev"]["loss"])
    )
    result = {"seed": seed, "best_epoch": best["epoch"], "history": history}
    write_json(result, result_path)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return result


def soft_vote(prediction_sets):
    output = []
    for rows in zip(*prediction_sets):
        probabilities = {
            label: statistics.fmean(row["probabilities"][label] for row in rows)
            for label in LABELS
        }
        output.append(
            {
                "pmid": rows[0]["pmid"],
                "gold": rows[0]["gold"],
                "prediction": max(probabilities, key=probabilities.get),
                "probabilities": probabilities,
            }
        )
    return output, calculate_metrics(
        [row["gold"] for row in output],
        [row["prediction"] for row in output],
    )


def train_all(tokenizer, train_rows, dev_rows, token_map, device):
    results = [
        train_seed(seed, tokenizer, train_rows, dev_rows, token_map, device)
        for seed in SEEDS
    ]
    prediction_sets = [
        read_json(OUTPUT_DIR / f"seed{seed}" / "dev_predictions.json")
        for seed in SEEDS
    ]
    predictions, ensemble = soft_vote(prediction_sets)
    write_json(predictions, OUTPUT_DIR / "dev_ensemble_predictions.json")
    write_json(
        {"seed_results": results, "ensemble": ensemble},
        OUTPUT_DIR / "dev_results.json",
    )


def test_all(tokenizer, token_map, device):
    test_rows = load_rows(DATA_DIR / "test_set.json")
    test_loader = make_loader(test_rows, tokenizer, token_map)
    ordered_ids = [token_map[label] for label in LABELS]
    prediction_sets, seed_results = [], {}

    for seed in SEEDS:
        path = OUTPUT_DIR / f"seed{seed}" / "best_lora.pt"
        if not path.exists():
            raise FileNotFoundError(f"train first: {path}")
        model = build_model(device)
        load_lora(model, path)
        result, predictions = evaluate(
            model, test_loader, test_rows, ordered_ids, device
        )
        seed_results[str(seed)] = result
        prediction_sets.append(predictions)
        del model
        gc.collect()
        torch.cuda.empty_cache()

    predictions, ensemble = soft_vote(prediction_sets)
    write_json(predictions, OUTPUT_DIR / "test_predictions.json")
    write_json(
        {"seed_results": seed_results, "ensemble": ensemble},
        OUTPUT_DIR / "test_results.json",
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()
    if args.train == args.test:
        parser.error("choose exactly one: --train or --test")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True)
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    tokenizer.padding_side = "right"
    train_rows = load_rows(FOLD_DIR / "train_set.json")
    dev_rows = load_rows(FOLD_DIR / "dev_set.json")
    token_map = get_label_token_ids(tokenizer)
    device = torch.device("cuda")

    if args.train:
        train_all(tokenizer, train_rows, dev_rows, token_map, device)
    else:
        test_all(tokenizer, token_map, device)


if __name__ == "__main__":
    main()
