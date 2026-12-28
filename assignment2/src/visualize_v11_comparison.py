"""직접 구현 LoRA와 v11 PEFT 결과를 보고서용 SVG/표로 만든다."""

import argparse
import csv
import json
import shutil
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
DIRECT_DIR = ROOT / "checkpoints/v11_direct_lora"
PEFT_DIR = ROOT.parent / "assignment1/output2/v11/lora"
OUTPUT_DIR = ROOT / "analysis/v11_lora_comparison"
LABELS = ("yes", "no", "maybe")
COLORS = {"Non-library": "#74A9D8", "PyTorch (PEFT)": "#8BC9A3"}


def read(path):
    with path.open(encoding="utf-8") as file:
        return json.load(file)


def esc(text):
    return str(text).replace("&", "&amp;").replace("<", "&lt;")


def text(x, y, value, size=18, anchor="middle", weight="normal", color="#111827"):
    return (
        f'<text x="{x}" y="{y}" text-anchor="{anchor}" '
        f'font-family="Arial, sans-serif" font-size="{size}" '
        f'font-weight="{weight}" fill="{color}">{esc(value)}</text>'
    )


def load_results():
    direct = read(DIRECT_DIR / "test_results.json")
    direct_seeds = [direct["seed_results"][str(seed)] for seed in (42, 43, 44)]
    peft_seeds = [
        read(PEFT_DIR / f"test_individual/seed{seed}_test_metrics_v11.json")["metrics"]
        for seed in (42, 43, 44)
    ]
    peft_ensemble = read(
        PEFT_DIR / "test_soft_voting/soft_voting_metrics_v11.json"
    )["metrics"]
    return direct, direct_seeds, peft_seeds, peft_ensemble


def performance_svg(direct, peft_ensemble):
    width, height = 1100, 620
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
    ]
    values = {
        "Non-library": direct["ensemble"],
        "PyTorch (PEFT)": peft_ensemble,
    }
    left, right, bottom = 30, 1070, 550
    maximum, plot_height = 0.8, 500
    for tick in range(9):
        value = tick / 10
        y = bottom - (value / maximum) * plot_height
        svg.append(f'<line x1="{left}" y1="{y}" x2="{right}" y2="{y}" stroke="#D1D5DB"/>')
        svg.append(text(left - 7, y + 6, f"{value:.1f}", 14, anchor="end", color="#4B5563"))

    methods = ("PyTorch (PEFT)", "Non-library")
    for metric_index, (key, label) in enumerate((("accuracy", "Accuracy"), ("macro_f1", "Macro F1"))):
        center = 285 + metric_index * 510
        for method_index, method in enumerate(methods):
            value = values[method][key]
            x = center - 165 + method_index * 180
            y = bottom - (value / maximum) * plot_height
            svg.append(
                f'<rect x="{x}" y="{y}" width="150" height="{bottom-y}" '
                f'fill="{COLORS[method]}"/>'
            )
            svg.append(text(x + 75, y - 13, f"{value:.3f}", 19, weight="bold"))
        svg.append(text(center, 588, label, 20, weight="bold"))

    legend_start = 380
    for index, method in enumerate(methods):
        x = legend_start + index * 250
        svg.append(f'<rect x="{x}" y="8" width="35" height="15" fill="{COLORS[method]}"/>')
        svg.append(text(x + 48, 22, method, 17, anchor="start"))
    svg.append("</svg>")
    (OUTPUT_DIR / "performance_comparison.svg").write_text("\n".join(svg), encoding="utf-8")


def confusion_svg(direct_matrix, peft_matrix):
    width, height = 1080, 570
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<text x="28" y="292" transform="rotate(-90 28 292)" text-anchor="middle" '
        'font-family="Arial, sans-serif" font-size="17" font-weight="bold" '
        'fill="#111827">True class</text>',
        text(540, 555, "Predicted class", 17, weight="bold"),
    ]
    for panel, (title, matrix) in enumerate(
        (("Non-library", direct_matrix), ("PyTorch (PEFT)", peft_matrix))
    ):
        left = 95 + panel * 510
        top, cell = 105, 125
        svg.append(text(left + 187.5, 78, title, 20, weight="bold"))
        for column, label in enumerate(LABELS):
            svg.append(text(left + column * cell + cell / 2, 100, label, 16, weight="bold"))
        for row, label in enumerate(LABELS):
            svg.append(text(left - 15, top + row * cell + cell / 2 + 6, label, 16, anchor="end", weight="bold"))
            total = sum(matrix[row])
            for column in range(3):
                count = matrix[row][column]
                ratio = count / total
                # White-to-blue scale based on #74A9D8.
                red = int(238 + (116 - 238) * ratio)
                green = int(246 + (169 - 246) * ratio)
                blue = int(252 + (216 - 252) * ratio)
                color = f"rgb({red},{green},{blue})"
                x, y = left + column * cell, top + row * cell
                svg.append(f'<rect x="{x}" y="{y}" width="{cell}" height="{cell}" fill="{color}" stroke="white" stroke-width="3"/>')
                font_color = "#111827"
                svg.append(text(x + cell / 2, y + 55, count, 24, weight="bold", color=font_color))
                svg.append(text(x + cell / 2, y + 82, f"{ratio*100:.1f}%", 16, color=font_color))
    svg.append("</svg>")
    (OUTPUT_DIR / "confusion_matrices.svg").write_text("\n".join(svg), encoding="utf-8")


def write_table(direct, peft):
    supports = {label: sum(direct["confusion_matrix"][i]) for i, label in enumerate(LABELS)}
    rows = []
    for label in LABELS:
        direct_f1 = direct["class_f1"][label]
        peft_f1 = peft["per_class"][label]["f1"]
        rows.append((label, supports[label], direct_f1, peft_f1, direct_f1 - peft_f1))

    with (OUTPUT_DIR / "class_f1_table.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["Class", "Test support", "Non-library F1", "PyTorch (PEFT) F1", "Difference"])
        writer.writerows(rows)

    lines = [
        "| Class | Test support | Non-library F1 | PyTorch (PEFT) F1 | Non-library − PEFT |",
        "|---|---:|---:|---:|---:|",
    ]
    lines.extend(
        f"| {label} | {support} | {direct_f1:.4f} | {peft_f1:.4f} | {difference:+.4f} |"
        for label, support, direct_f1, peft_f1, difference in rows
    )
    (OUTPUT_DIR / "class_f1_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_analysis(direct, peft):
    dm, pm = direct["confusion_matrix"], peft["confusion_matrix"]
    lines = [
        "# 오분류 경향 분석",
        "",
        "- 직접 구현 모델의 가장 큰 문제는 `maybe` 판별이다. maybe 55개 중 3개만 맞혔고, 38개를 yes, 14개를 no로 예측했다.",
        f"- no→yes 오분류는 직접 구현 {dm[1][0]}개, PEFT {pm[1][0]}개로 직접 구현에서 {dm[1][0]-pm[1][0]}개 많다.",
        f"- yes→no 오분류는 두 모델 모두 {dm[0][1]}개로 동일하다.",
        f"- maybe 정답 행의 혼동 양상은 두 모델이 완전히 같다: yes {dm[2][0]}개, no {dm[2][1]}개, maybe {dm[2][2]}개.",
        "- 따라서 앙상블 Accuracy 차이의 주원인은 maybe가 아니라 yes/no 경계, 특히 no를 yes로 판단하는 경향이다.",
        "- 클래스 불균형(train maybe 49개)과 보수적인 learning rate에서 maybe=1.5 가중치만으로는 소수 클래스를 충분히 학습하지 못했다.",
    ]
    (OUTPUT_DIR / "misclassification_analysis.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_report(direct, peft):
    analysis = (OUTPUT_DIR / "misclassification_analysis.md").read_text(encoding="utf-8")
    analysis = analysis.removeprefix("# 오분류 경향 분석\n")
    report = f"""# 직접 구현 LoRA와 PEFT v11 비교

![성능 비교](performance_comparison.png)

직접 구현과 PEFT의 3-seed 평균 Accuracy는 모두 0.7187이다. 직접 구현의 평균 Macro F1은 0.5244, PEFT는 0.5182이다. Soft-voting에서는 직접 구현이 Accuracy {direct['accuracy']:.3f}, Macro F1 {direct['macro_f1']:.4f}, PEFT가 Accuracy {peft['accuracy']:.3f}, Macro F1 {peft['macro_f1']:.4f}이다.

## 클래스별 F1

{(OUTPUT_DIR / 'class_f1_table.md').read_text(encoding='utf-8')}

## 오분류 경향

![혼동행렬](confusion_matrices.png)

{analysis}
"""
    (OUTPUT_DIR / "report.md").write_text(report.rstrip() + "\n", encoding="utf-8")


def render_png(svg_name, width, height):
    firefox = shutil.which("firefox")
    if firefox:
        subprocess.run(
            [
                firefox,
                "--headless",
                "--screenshot",
                str(OUTPUT_DIR / svg_name.replace(".svg", ".png")),
                "--window-size",
                f"{width},{height}",
                (OUTPUT_DIR / svg_name).as_uri(),
            ],
            check=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--svg-only", action="store_true", help="Skip optional Firefox PNG rendering")
    args = parser.parse_args()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    direct_all, direct_seeds, peft_seeds, peft = load_results()
    direct = direct_all["ensemble"]
    performance_svg(direct_all, peft)
    confusion_svg(direct["confusion_matrix"], peft["confusion_matrix"])
    if not args.svg_only:
        render_png("performance_comparison.svg", 1100, 620)
        render_png("confusion_matrices.svg", 1080, 570)
    write_table(direct, peft)
    write_analysis(direct, peft)
    write_report(direct, peft)
    print(f"saved to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
