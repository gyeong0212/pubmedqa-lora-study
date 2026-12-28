"""Build portable result indexes from preserved metrics, without training."""

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    rows = []
    base = ROOT / "assignment1/output2"
    for path in sorted(base.rglob("*metrics*.json")):
        relative = path.relative_to(base)
        if "test" not in str(relative) and "baseline" not in str(relative):
            continue
        data = read(path)
        metrics = data.get("metrics", data)
        if not isinstance(metrics, dict) or "accuracy" not in metrics or "macro_f1" not in metrics:
            continue
        experiment = relative.parts[0]
        per_class = metrics.get("per_class", {})
        maybe_f1 = per_class.get("maybe", {}).get("f1", metrics.get("maybe_f1", ""))
        rows.append({
            "experiment": experiment,
            "method": "baseline" if "baseline" in relative.parts else data.get("method", relative.parts[1]),
            "evaluation": "soft_voting" if "test_soft_voting" in relative.parts else "individual_or_other",
            "seed": data.get("seed", ""),
            "accuracy": metrics["accuracy"], "macro_f1": metrics["macro_f1"],
            "maybe_f1": maybe_f1,
            "source": path.relative_to(ROOT).as_posix(),
        })
    fields = ["experiment", "method", "evaluation", "seed", "accuracy", "macro_f1", "maybe_f1", "source"]
    write_csv(RESULTS / "assignment1_experiment_summary.csv", rows, fields)

    descriptions = {
        "v1": "초기 hold-out 기준 실험", "v2": "Label smoothing",
        "v3": "정답 토큰 위치의 손실", "v4": "전체 vocabulary의 한 토큰 손실",
        "v5": "Restricted CE와 auxiliary loss (결과 폴더: v5_auxiliary)",
        "v6": "ContextDrop", "v7": "전체 vocabulary 한 토큰 학습",
        "v8": "v7에서 down_proj 점진 학습", "v9": "q/v/o 동시 학습",
        "v10": "Layer-wise learning rate", "v11": "보고서의 PEFT/Full FT 기준 실험",
        "v12": "MLP-only LoRA", "v13": "Attention+MLP hybrid",
        "v13_distill": "Hybrid LoRA distillation", "distill_v11": "Teacher distillation",
        "distill_focus_v11": "Distillation 대상 조정", "add_v11": "보고서의 Maybe 50개 보강",
        "add_v11_balanced": "후속 yes/no/maybe 각 50개 보강 (원본 코드를 별도 보존)",
        "v11_lr_swap": "LoRA/Full FT 학습률 교환", "v11_qkvo": "q/k/v/o 적용",
    }
    overview = ["# Assignment1 실험 목록", "", "수치는 [CSV](../results/assignment1_experiment_summary.csv)의 원본 파일 경로로 추적할 수 있습니다.", "", "| 코드 | 실험 내용 | 보존된 test 지표 파일 수 |", "|---|---|---:|"]
    for folder in sorted((ROOT / "assignment1/src2").iterdir()):
        if not folder.is_dir() or folder.name.startswith("__"):
            continue
        key = "v5_auxiliary" if folder.name == "v5" else folder.name
        count = sum(row["experiment"] == key for row in rows)
        overview.append(f"| [{folder.name}](../assignment1/src2/{folder.name}/) | {descriptions.get(folder.name, '후속 탐색')} | {count} |")
    overview += ["", "0은 보존된 test 지표 파일을 찾지 못했다는 뜻이며, 학습 실패나 미실행으로 단정하지 않습니다.", "", "추가 결과 폴더(가중치 1.5, question-only, 선택 규칙 등)도 output2에 보존했습니다. 현재 코드 기본값이 당시 조건과 다를 수 있으므로 run_config와 함께 해석하세요.", "", "후속 실험의 지표는 조건이 서로 다르므로 동일 조건의 순위표로 해석하지 않습니다. 중단된 실험은 최종 성능으로 제시하지 않습니다."]
    (ROOT / "docs/EXPERIMENTS.md").write_text("\n".join(overview) + "\n", encoding="utf-8")

    sweep_path = ROOT / "assignment2/checkpoints2/sweep_summary_fold0_seed42.csv"
    with sweep_path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        sweep_fields = reader.fieldnames
        sweep = list(reader)
    assert len(sweep) == 144 and all(row["status"] == "done" for row in sweep)
    for row in sweep:
        folder = Path(row["output_dir"]).name
        row["output_dir"] = f"assignment2/checkpoints2/{folder}"
        result = read(ROOT / row["output_dir"] / "results.json")
        assert abs(float(row["test_accuracy"]) - result["test"]["test_accuracy"]) < 1e-9
        assert abs(float(row["test_macro_f1"]) - result["test"]["test_macro_f1"]) < 1e-9
    write_csv(sweep_path, sweep, sweep_fields)
    write_csv(RESULTS / "lora_sweep_144.csv", sweep, sweep_fields)

    best = max(sweep, key=lambda row: float(row["test_accuracy"]))
    direct = read(ROOT / "assignment2/checkpoints/v11_direct_lora/test_results.json")["ensemble"]
    assert abs(direct["accuracy"] - 0.712) < 1e-9
    print(f"Indexed {len(rows)} Assignment1 test metric files; checked all 144 sweep rows against results.json.")
    print(f"Sweep observed best: {best['module_group']}, r={best['rank']}, alpha={best['alpha']}, lr={best['learning_rate']}, accuracy={best['test_accuracy']}")


if __name__ == "__main__":
    main()
