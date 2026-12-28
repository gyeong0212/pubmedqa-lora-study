"""Prepare ignored PubMedQA directories from an existing checkout or upstream."""

import argparse
import json
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def validate(folder):
    data = folder / "data"
    test = json.loads((data / "test_set.json").read_text())
    assert len(test) == 500, "Expected 500 official test rows"
    for fold in range(10):
        train = json.loads((data / f"pqal_fold{fold}/train_set.json").read_text())
        dev = json.loads((data / f"pqal_fold{fold}/dev_set.json").read_text())
        assert (len(train), len(dev)) == (450, 50)
        assert not (set(train) & set(dev) or set(train) & set(test) or set(dev) & set(test))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="Existing official PubMedQA checkout")
    args = parser.parse_args()
    first = ROOT / "assignment1/pubmedqa_official"
    if args.source:
        validate(args.source)
        if not first.exists():
            shutil.copytree(args.source, first, ignore=shutil.ignore_patterns(".git", "__pycache__"))
    elif not first.exists():
        subprocess.run(["git", "clone", "--depth", "1", "https://github.com/pubmedqa/pubmedqa.git", str(first)], check=True)
    validate(first)
    second = ROOT / "assignment2/pubmedqa"
    if not second.exists():
        shutil.copytree(first, second, ignore=shutil.ignore_patterns(".git", "__pycache__"))
    validate(second)
    print("Validated all 10 train/dev folds and official test for both assignments.")


if __name__ == "__main__":
    main()
