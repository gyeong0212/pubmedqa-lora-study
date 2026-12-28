"""Verify packaged code, preserved metrics and report files using only stdlib."""

import ast
import csv
import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_config(path):
    name = "portfolio_" + path.parent.name
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def main():
    output = subprocess.check_output(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
        cwd=ROOT,
    ).decode()
    files = sorted({ROOT / name for name in output.split("\0") if name and (ROOT / name).is_file()})
    assert files, "No portfolio files found"
    forbidden = {".pt", ".pth", ".safetensors", ".bin", ".ckpt"}
    assert not [p for p in files if p.suffix in forbidden or p.name == "tokenizer.json"]
    assert not (ROOT / "src").exists(), "Old Assignment1 src must not be packaged"
    assert len(list((ROOT / "reports").glob("*.pdf"))) == 3
    python_files = [p for p in files if p.suffix == ".py"]
    for path in python_files:
        ast.parse(path.read_text(encoding="utf-8"), filename=str(path))

    for version in ("v11", "add_v11"):
        config = load_config(ROOT / f"assignment1/src2/{version}/config_{version}.py")
        for method, directory in (("lora", "lora"), ("full", "full_finetuning")):
            for seed in (42, 43, 44):
                rate = config.METHOD_BASE_LEARNING_RATES[method]
                current = config.ExperimentConfig(method, seed, rate)
                path = current.run_dir / f"run_config_{version}.json"
                assert current.as_dict() == read(path), str(path)

    expected = {("v11", "lora"): (0.724, 0.5357544561206425), ("v11", "full_finetuning"): (0.722, None), ("add_v11", "lora"): (0.716, None), ("add_v11", "full_finetuning"): (0.740, None)}
    for (version, method), (accuracy, macro) in expected.items():
        path = ROOT / f"assignment1/output2/{version}/{method}/test_soft_voting/soft_voting_metrics_{version}.json"
        metrics = read(path)["metrics"]
        assert abs(metrics["accuracy"] - accuracy) < 1e-9
        if macro is not None:
            assert abs(metrics["macro_f1"] - macro) < 1e-9

    sweep = list(csv.DictReader((ROOT / "results/lora_sweep_144.csv").open()))
    assert len(sweep) == 144
    assert len({(r["module_group"], r["rank"], r["alpha_ratio"], r["learning_rate"]) for r in sweep}) == 144
    for row in sweep:
        metrics = read(ROOT / row["output_dir"] / "results.json")["test"]
        assert abs(metrics["test_accuracy"] - float(row["test_accuracy"])) < 1e-9
        assert abs(metrics["test_macro_f1"] - float(row["test_macro_f1"])) < 1e-9

    manifest_path = ROOT / "results/artifact_manifest.csv"
    with manifest_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["path", "bytes", "sha256"])
        for path in files:
            if path == manifest_path:
                continue
            writer.writerow([path.relative_to(ROOT).as_posix(), path.stat().st_size, hashlib.sha256(path.read_bytes()).hexdigest()])
    print(f"Passed: {len(python_files)} Python files; 12 saved/restored run configs; representative metrics; 144 sweep records; 3 PDFs; no model weights.")
    print(f"Upload candidates: {len(files)} files, {sum(p.stat().st_size for p in files) / 1024**2:.1f} MiB.")


if __name__ == "__main__":
    main()
