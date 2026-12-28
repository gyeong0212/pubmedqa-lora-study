#!/usr/bin/env python3
"""Build a source-linked Excel summary of the selected experiment families."""

from __future__ import annotations

import json
from pathlib import Path

import xlsxwriter


ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "experiment_results_summary.xlsx"

# Each entry: display group/variant/method, result directory, metrics filename suffix.
EXPERIMENTS = [
    ("v11 기준", "original", "LoRA", "v11", "lora", "v11"),
    ("v11 기준", "original", "Full fine-tuning", "v11", "full_finetuning", "v11"),
    ("데이터 보강", "PQA-A Maybe +50", "LoRA", "add_v11", "lora", "add_v11"),
    ("데이터 보강", "PQA-A Maybe +50", "Full fine-tuning", "add_v11", "full_finetuning", "add_v11"),
    ("LoRA 적용 모듈", "q/v/o", "LoRA", "v11", "lora", "v11"),
    ("LoRA 적용 모듈", "q/k/v/o", "LoRA", "v11_qkvo", "lora", "v11"),
    ("LoRA 적용 모듈", "gate/up/down", "LoRA", "v12", "lora", "v12"),
    ("LoRA 적용 모듈", "q/v/o/down", "LoRA", "v13", "lora", "v13"),
    ("Binary 보조 손실", "3-class loss 기준", "LoRA", "v11", "lora", "v11"),
    ("Binary 보조 손실", "+ binary loss (λ=0.25)", "LoRA", "v5_auxiliary", "lora", "v5"),
    ("Binary 보조 손실", "3-class loss 기준", "Full fine-tuning", "v11", "full_finetuning", "v11"),
    ("Binary 보조 손실", "+ binary loss (λ=0.25)", "Full fine-tuning", "v5_auxiliary", "full_finetuning", "v5"),
]


def read_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def metrics_path(item: tuple) -> Path:
    _, _, _, folder, method_dir, suffix = item
    return ROOT / "output2" / folder / method_dir / "test_soft_voting" / f"soft_voting_metrics_{suffix}.json"


def get_result(item: tuple) -> dict:
    p = metrics_path(item)
    if not p.exists():
        raise FileNotFoundError(p)
    result = read_json(p)
    result["_source"] = str(p.relative_to(ROOT))
    return result


def seed_results(item: tuple) -> list[dict]:
    _, _, method, folder, method_dir, suffix = item
    base = ROOT / "output2" / folder / method_dir / "test_individual"
    rows = []
    for seed in (42, 43, 44):
        p = base / f"seed{seed}_test_metrics_{suffix}.json"
        if p.exists():
            result = read_json(p)
            result["_source"] = str(p.relative_to(ROOT))
            result["_seed"] = seed
            rows.append(result)
    return rows


def add_table(ws, title: str, headers: list[str], rows: list[list], widths: list[int],
              formats: dict, start_row: int = 2, freeze: int = 3) -> int:
    ws.merge_range(0, 0, 0, len(headers) - 1, title, formats["title"])
    for col, header in enumerate(headers):
        ws.write(start_row - 1, col, header, formats["header"])
    for ri, row in enumerate(rows, start=start_row):
        for ci, val in enumerate(row):
            if val is None:
                ws.write_blank(ri, ci, None, formats["body"])
            elif isinstance(val, float):
                ws.write_number(ri, ci, val, formats["number"])
            else:
                ws.write(ri, ci, val, formats["body"])
    ws.freeze_panes(start_row, freeze)
    ws.autofilter(start_row - 1, 0, start_row - 1 + len(rows), len(headers) - 1)
    for col, width in enumerate(widths):
        ws.set_column(col, col, width)
    ws.set_row(0, 26)
    return start_row + len(rows)


def main() -> None:
    results = {item: get_result(item) for item in EXPERIMENTS}
    wb = xlsxwriter.Workbook(OUT)
    wb.set_properties({
        "title": "실험 결과 통합 정리",
        "subject": "v11, add_v11, LoRA target module, Binary auxiliary loss",
        "author": "OpenAI Codex",
    })
    fmt = {
        "title": wb.add_format({"bold": True, "font_size": 16, "font_color": "#FFFFFF", "bg_color": "#263B5A", "valign": "vcenter"}),
        "header": wb.add_format({"bold": True, "font_color": "#FFFFFF", "bg_color": "#496B91", "border": 1, "text_wrap": True, "valign": "vcenter"}),
        "body": wb.add_format({"border": 1, "valign": "top", "text_wrap": True}),
        "number": wb.add_format({"border": 1, "num_format": "0.000", "align": "center"}),
        "delta": wb.add_format({"border": 1, "num_format": "+0.000;-0.000;0.000", "align": "center"}),
        "note": wb.add_format({"text_wrap": True, "valign": "top", "font_color": "#404040"}),
        "section": wb.add_format({"bold": True, "font_size": 12, "font_color": "#263B5A", "bottom": 1}),
        "metric_header": wb.add_format({"bold": True, "font_color": "#FFFFFF", "bg_color": "#496B91", "border": 1, "align": "center"}),
    }

    # Overview
    ws = wb.add_worksheet("요약")
    ws.hide_gridlines(2)
    ws.merge_range("A1:D1", "추가 실험 결과 요약", fmt["title"])
    ws.set_row(0, 30)
    overview = [
        ["실험군", "무엇을 비교했나", "주요 관찰(테스트 soft voting)", "비교 시 주의점"],
        ["v11 기준", "기존 450개, LoRA / Full", "Full은 Maybe-F1 0.236, LoRA는 0.095. Yes/No와 Maybe의 성능 차이가 큼.", "세 seed 확률 평균 결과."],
        ["add_v11", "PQAA Maybe 50개 추가", "LoRA Macro-F1 0.536→0.546, Maybe-F1 0.095→0.139. Full은 Accuracy 0.722→0.740, Maybe-F1 0.236→0.098.", "학습 수 450→500뿐 아니라 Maybe 가중치 1.5→1.0도 변경됨. 효과를 데이터 추가만의 결과로 분리할 수 없음."],
        ["LoRA target module", "q/v/o 기준으로 적용 모듈 조정", "q/v/o가 Accuracy와 Macro-F1에서 가장 높았고, q/k/v/o는 Maybe-F1이 가장 높았지만 전체 지표는 낮았음.", "나머지 주요 학습 설정과 seed/평가 데이터는 동일한 구성."],
        ["Binary auxiliary loss", "3-class CE에 Maybe-vs-non-Maybe 손실 추가", "LoRA는 기준과 거의 차이 없음. Full은 Macro-F1이 비슷하고 Maybe-F1은 0.236→0.218로 소폭 감소.", "현재 저장된 v5_auxiliary 평가 JSON 기준. 슬라이드에 과거 기입한 값과 다르면 이 원자료 값 우선 확인."],
    ]
    for r, row in enumerate(overview, start=2):
        for c, val in enumerate(row):
            ws.write(r, c, val, fmt["header"] if r == 2 else fmt["body"])
    ws.set_column("A:A", 22); ws.set_column("B:B", 37); ws.set_column("C:C", 68); ws.set_column("D:D", 62)
    ws.freeze_panes(3, 0)
    ws.set_row(2, 28)
    for r in range(3, 7): ws.set_row(r, 68)
    ws.merge_range("A9:D9", "모든 성능 값은 저장된 test soft-voting JSON에서 읽었습니다. Seed별 결과와 혼동행렬은 별도 시트에 있습니다.", fmt["note"])
    ws.set_row(8, 30)

    # Aggregate metrics across all experiment variants.
    rows = []
    for item in EXPERIMENTS:
        family, variant, method, folder, method_dir, suffix = item
        obj = results[item]
        m = obj["metrics"]
        maybe = m["per_class"]["maybe"]
        rows.append([family, variant, method, m["accuracy"], m["macro_f1"],
                     m["per_class"]["yes"]["f1"], m["per_class"]["no"]["f1"],
                     maybe["f1"], maybe["predicted_count"], m["confusion_matrix"][2][2],
                     obj["learning_rate"], obj["_source"]])
    ws = wb.add_worksheet("Soft voting 결과")
    ws.hide_gridlines(2)
    add_table(ws, "테스트 세트 · 3 seed soft voting", ["실험군", "세부 조건", "학습 방식", "Accuracy", "Macro-F1", "Yes-F1", "No-F1", "Maybe-F1", "Maybe 예측 수", "Maybe 정답 수", "LR", "원자료"], rows,
              [22, 24, 20, 12, 12, 12, 12, 12, 14, 14, 12, 58], fmt, freeze=3)
    ws.set_column("D:H", 12, fmt["number"])
    ws.conditional_format(2, 7, 1 + len(rows), 7, {"type": "3_color_scale", "min_color": "#F4CCCC", "mid_color": "#FFF2CC", "max_color": "#D9EAD3"})

    # Seed-wise results for every run family that has all three seed files.
    seed_rows = []
    for item in EXPERIMENTS:
        family, variant, method, *_ = item
        for obj in seed_results(item):
            m = obj["metrics"]
            seed_rows.append([family, variant, method, obj["_seed"], m["accuracy"], m["macro_f1"],
                              m["per_class"]["yes"]["f1"], m["per_class"]["no"]["f1"],
                              m["per_class"]["maybe"]["f1"], m["per_class"]["maybe"]["predicted_count"],
                              m["selection_score"], obj["_source"]])
    ws = wb.add_worksheet("Seed별 결과")
    ws.hide_gridlines(2)
    add_table(ws, "Seed별 단일 모델 테스트 결과", ["실험군", "세부 조건", "학습 방식", "Seed", "Accuracy", "Macro-F1", "Yes-F1", "No-F1", "Maybe-F1", "Maybe 예측 수", "선택 점수", "원자료"], seed_rows,
              [22, 24, 20, 9, 12, 12, 12, 12, 12, 14, 12, 66], fmt, freeze=4)
    ws.set_column("E:I", 12, fmt["number"])

    # Confusion matrices, flattened into count columns.
    matrix_rows = []
    for item in EXPERIMENTS:
        family, variant, method, *_ = item
        obj = results[item]
        cm = obj["metrics"]["confusion_matrix"]
        matrix_rows.append([family, variant, method, *cm[0], *cm[1], *cm[2], obj["_source"]])
    ws = wb.add_worksheet("혼동행렬")
    ws.hide_gridlines(2)
    add_table(ws, "혼동행렬 수치 (행=정답, 열=예측: Yes / No / Maybe)",
              ["실험군", "세부 조건", "학습 방식", "Yes→Yes", "Yes→No", "Yes→Maybe", "No→Yes", "No→No", "No→Maybe", "Maybe→Yes", "Maybe→No", "Maybe→Maybe", "원자료"],
              matrix_rows, [22, 24, 20, 12, 12, 14, 12, 12, 14, 14, 14, 16, 60], fmt, freeze=3)

    # A concise module-only comparison.
    module_items = [EXPERIMENTS[i] for i in (4, 5, 6, 7)]
    module_rows = []
    for item in module_items:
        _, variant, _, _, _, _ = item
        m = results[item]["metrics"]
        module_rows.append([variant, ", ".join({"q/v/o": ["q_proj", "v_proj", "o_proj"],
                                                "q/k/v/o": ["q_proj", "k_proj", "v_proj", "o_proj"],
                                                "gate/up/down": ["gate_proj", "up_proj", "down_proj"],
                                                "q/v/o/down": ["q_proj", "v_proj", "o_proj", "down_proj"]}[variant]),
                            m["accuracy"], m["macro_f1"], m["per_class"]["yes"]["f1"], m["per_class"]["no"]["f1"],
                            m["per_class"]["maybe"]["f1"], results[item]["_source"]])
    ws = wb.add_worksheet("LoRA 모듈")
    ws.hide_gridlines(2)
    add_table(ws, "LoRA target module 비교", ["모듈 조합", "실제 target module", "Accuracy", "Macro-F1", "Yes-F1", "No-F1", "Maybe-F1", "원자료"],
              module_rows, [22, 42, 12, 12, 12, 12, 12, 66], fmt, freeze=2)
    ws.set_column("C:G", 12, fmt["number"])
    ws.merge_range("A9:H9", "공통 설정: LoRA r=16, alpha=32, dropout=0.05, LR=1e-5, label smoothing=0.02, Maybe class weight=1.5, seed 42/43/44 soft voting.", fmt["note"])
    ws.set_row(8, 30)

    # Paired augmentation comparison, include score deltas.
    add_pairs = [
        (EXPERIMENTS[0], EXPERIMENTS[2]),
        (EXPERIMENTS[1], EXPERIMENTS[3]),
    ]
    add_rows = []
    for base, aug in add_pairs:
        for item, label in ((base, "original"), (aug, "PQA-A Maybe +50")):
            m = results[item]["metrics"]
            add_rows.append([item[2], label, m["accuracy"], m["macro_f1"], m["per_class"]["yes"]["f1"],
                             m["per_class"]["no"]["f1"], m["per_class"]["maybe"]["f1"],
                             m["per_class"]["maybe"]["predicted_count"], m["confusion_matrix"][2][2],
                             results[item]["_source"]])
        bm, am = results[base]["metrics"], results[aug]["metrics"]
        add_rows.append([base[2], "변화 (추가−기준)", am["accuracy"]-bm["accuracy"], am["macro_f1"]-bm["macro_f1"],
                         am["per_class"]["yes"]["f1"]-bm["per_class"]["yes"]["f1"],
                         am["per_class"]["no"]["f1"]-bm["per_class"]["no"]["f1"],
                         am["per_class"]["maybe"]["f1"]-bm["per_class"]["maybe"]["f1"],
                         am["per_class"]["maybe"]["predicted_count"]-bm["per_class"]["maybe"]["predicted_count"],
                         am["confusion_matrix"][2][2]-bm["confusion_matrix"][2][2], "계산값"])
    ws = wb.add_worksheet("데이터 보강")
    ws.hide_gridlines(2)
    add_table(ws, "v11 대비 PQA-A Maybe 50개 추가 결과", ["학습 방식", "데이터 조건", "Accuracy", "Macro-F1", "Yes-F1", "No-F1", "Maybe-F1", "Maybe 예측 수", "Maybe 정답 수", "원자료"], add_rows,
              [22, 24, 12, 12, 12, 12, 12, 14, 14, 64], fmt, freeze=2)
    ws.set_column("C:G", 12, fmt["number"])
    ws.set_column("H:I", 14, fmt["delta"])
    ws.merge_range("A11:J11", "해석 주의: original은 Maybe 가중치 1.5, add_v11은 1.0입니다. 데이터 수와 클래스 가중치가 함께 변했으므로 데이터 추가 효과만의 인과 비교는 아닙니다.", fmt["note"])
    ws.set_row(10, 38)

    # Auxiliary loss comparison and exact definition.
    aux_rows = []
    for base, aux in ((EXPERIMENTS[8], EXPERIMENTS[9]), (EXPERIMENTS[10], EXPERIMENTS[11])):
        b, a = results[base]["metrics"], results[aux]["metrics"]
        for item, label in ((base, "3-class loss"), (aux, "3-class + binary auxiliary loss")):
            m = results[item]["metrics"]
            aux_rows.append([item[2], label, m["accuracy"], m["macro_f1"], m["per_class"]["yes"]["f1"],
                             m["per_class"]["no"]["f1"], m["per_class"]["maybe"]["f1"],
                             m["per_class"]["maybe"]["predicted_count"], results[item]["_source"]])
        aux_rows.append([base[2], "변화 (보조−기준)", a["accuracy"]-b["accuracy"], a["macro_f1"]-b["macro_f1"],
                         a["per_class"]["yes"]["f1"]-b["per_class"]["yes"]["f1"],
                         a["per_class"]["no"]["f1"]-b["per_class"]["no"]["f1"],
                         a["per_class"]["maybe"]["f1"]-b["per_class"]["maybe"]["f1"],
                         a["per_class"]["maybe"]["predicted_count"]-b["per_class"]["maybe"]["predicted_count"], "계산값"])
    ws = wb.add_worksheet("Binary 보조손실")
    ws.hide_gridlines(2)
    add_table(ws, "Binary Maybe-vs-non-Maybe auxiliary loss", ["학습 방식", "손실 설정", "Accuracy", "Macro-F1", "Yes-F1", "No-F1", "Maybe-F1", "Maybe 예측 수", "원자료"], aux_rows,
              [22, 38, 12, 12, 12, 12, 12, 14, 66], fmt, freeze=2)
    ws.set_column("C:G", 12, fmt["number"])
    ws.set_column("H:H", 14, fmt["delta"])
    ws.merge_range("A9:I9", "L_total = L_3-class + 0.25 × L_Maybe-vs-non-Maybe. Binary auxiliary loss는 학습 중 적용, 평가 시에는 3-class 결과를 사용.", fmt["note"])
    ws.set_row(8, 32)

    # Shared settings and comparability notes.
    settings = [
        ["항목", "v11 기준", "add_v11", "LoRA 모듈 실험", "Binary 보조손실"],
        ["모델", "Qwen2.5-1.5B-Instruct", "Qwen2.5-1.5B-Instruct", "Qwen2.5-1.5B-Instruct", "Qwen2.5-1.5B-Instruct"],
        ["학습 데이터", "기존 450개", "기존 450 + PQAA Maybe 50 = 500개", "기존 450개", "기존 450개"],
        ["LR", "LoRA 1e-5 / Full 2e-5", "LoRA 1e-5 / Full 2e-5", "1e-5", "LoRA 1e-5 / Full 2e-5"],
        ["LoRA target", "q_proj, v_proj, o_proj", "q_proj, v_proj, o_proj", "실험별로 변경", "q_proj, v_proj, o_proj"],
        ["Loss", "Restricted 3-class CE", "Restricted 3-class CE", "Restricted 3-class CE", "3-class CE + 0.25×binary auxiliary"],
        ["Maybe class weight", "1.5", "1.0", "1.5", "1.5"],
        ["Label smoothing", "0.02", "0.02", "0.02", "0.02"],
        ["Seed / inference", "42, 43, 44 / equal soft voting", "42, 43, 44 / equal soft voting", "42, 43, 44 / equal soft voting", "42, 43, 44 / equal soft voting"],
        ["평가 데이터", "독립 test 500개", "독립 test 500개", "독립 test 500개", "독립 test 500개"],
        ["비교 한계", "기준", "데이터와 Maybe weight가 동시에 변함", "target module 외 설정 고정", "목표 손실 추가 효과 비교"],
    ]
    ws = wb.add_worksheet("실험 설정")
    ws.hide_gridlines(2)
    add_table(ws, "실험 조건 정리 및 비교 가능성", settings[0], settings[1:], [25, 35, 42, 37, 42], fmt, freeze=1)
    ws.set_row(2, 34)
    for rr in range(3, 13): ws.set_row(rr, 30)
    ws.merge_range("A14:E14", "※ `original` v11과 add_v11 비교는 Maybe 가중치도 달라졌습니다. 발표에서는 'PQAA 50개 추가 실험에서 관찰된 변화'라고 쓰고, 변화 원인을 데이터 추가만으로 단정하지 않는 것이 안전합니다.", fmt["note"])
    ws.set_row(13, 44)

    wb.close()
    print(f"Saved: {OUT}")


if __name__ == "__main__":
    main()
