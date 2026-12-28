"""Create an editable PPT slide for the v11 Maybe error analysis."""

from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "04_v11_maybe_error_analysis.pptx"

FONT = "Noto Sans CJK KR"
BURGUNDY = RGBColor(145, 0, 45)
BURGUNDY_DARK = RGBColor(108, 0, 34)
NAVY = RGBColor(31, 58, 89)
SLATE = RGBColor(112, 125, 143)
PALE = RGBColor(246, 247, 249)
PALE_RED = RGBColor(251, 242, 245)
MID_GRAY = RGBColor(116, 116, 116)
LIGHT_GRAY = RGBColor(213, 210, 203)
DARK = RGBColor(22, 22, 22)
WHITE = RGBColor(255, 255, 255)


def add_text(slide, text, x, y, w, h, size=18, color=DARK, bold=False,
             align=PP_ALIGN.LEFT, valign=MSO_ANCHOR.MIDDLE):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    frame = box.text_frame
    frame.clear()
    frame.margin_left = 0
    frame.margin_right = 0
    frame.margin_top = 0
    frame.margin_bottom = 0
    frame.vertical_anchor = valign
    paragraph = frame.paragraphs[0]
    paragraph.alignment = align
    run = paragraph.add_run()
    run.text = text
    run.font.name = FONT
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color
    return box


def add_rect(slide, x, y, w, h, fill, line=None, radius=False):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE
    shape = slide.shapes.add_shape(
        shape_type, Inches(x), Inches(y), Inches(w), Inches(h)
    )
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill
    if line is None:
        shape.line.fill.background()
    else:
        shape.line.color.rgb = line
        shape.line.width = Pt(1)
    return shape


def add_stacked_bar(slide, label, y, counts):
    x0, total_w, h = 1.30, 5.55, 0.48
    add_text(slide, label, 0.60, y, 0.62, h, 17, DARK, True,
             PP_ALIGN.RIGHT)
    colors = (NAVY, SLATE, BURGUNDY)
    names = ("Yes", "No", "정답")
    total = sum(counts)
    cursor = x0
    for index, (count, color, name) in enumerate(zip(counts, colors, names)):
        width = total_w * count / total
        add_rect(slide, cursor, y, width, h, color)
        percentage = count / total * 100
        label_text = f"{name} {count}\n({percentage:.1f}%)"
        add_text(slide, label_text, cursor, y + 0.01, width, h - 0.02,
                 11 if width > 0.65 else 9, WHITE, True, PP_ALIGN.CENTER)
        cursor += width


def add_metric_card(slide, y, title, subtitle, metrics, fill):
    x, w, h = 7.48, 5.20, 1.42
    add_rect(slide, x, y, w, h, fill, LIGHT_GRAY, True)
    add_text(slide, title, x + 0.22, y + 0.13, 1.45, 0.32, 17,
             BURGUNDY_DARK, True)
    add_text(slide, subtitle, x + 1.48, y + 0.13, 3.45, 0.32, 14,
             DARK, True)
    col_w = 1.45
    start_x = x + 0.35
    for i, (value, label) in enumerate(metrics):
        cx = start_x + i * col_w
        add_text(slide, value, cx, y + 0.55, col_w - 0.08, 0.40, 23,
                 BURGUNDY if i == len(metrics) - 1 else NAVY, True,
                 PP_ALIGN.CENTER)
        add_text(slide, label, cx, y + 0.96, col_w - 0.08, 0.27, 11,
                 MID_GRAY, False, PP_ALIGN.CENTER)


def build_slide():
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = WHITE

    add_text(slide, "실험 결과 및 분석", 0.63, 0.25, 3.0, 0.30,
             14, MID_GRAY)
    add_text(slide, "학습 방식에 따른 Maybe 실패 양상", 0.63, 0.53,
             9.7, 0.56, 29, DARK, True)
    add_rect(slide, 0.63, 1.18, 10.68, 0.045, BURGUNDY)
    add_rect(slide, 11.31, 1.18, 1.39, 0.045, LIGHT_GRAY)

    add_text(slide, "실제 Maybe 55개의 예측 분포", 0.63, 1.42,
             6.3, 0.36, 18, DARK, True)
    add_stacked_bar(slide, "LoRA", 1.93, (38, 14, 3))
    add_stacked_bar(slide, "Full", 2.62, (32, 10, 13))

    add_text(slide,
             "LoRA는 실제 Maybe 대부분을 Yes/No로 확정한 반면,\n"
             "Full은 Maybe 정답이 증가했지만 클래스 경계 혼동이 지속됨",
             0.78, 3.28, 6.28, 0.68, 14, DARK, False)

    add_text(slide, "모델별 실패 특성", 7.48, 1.42, 5.0, 0.36,
             18, DARK, True)
    add_metric_card(
        slide, 1.85, "LoRA", "Maybe 선택 회피",
        (("8건", "Maybe 예측"), ("3건", "정답"), ("5.5%", "Recall")),
        PALE,
    )
    add_metric_card(
        slide, 3.43, "Full", "Yes·No와 경계 혼동",
        (("55건", "Maybe 예측"), ("13건", "정답"), ("42건", "False Positive")),
        PALE_RED,
    )

    add_rect(slide, 0.63, 4.98, 12.05, 1.73, PALE, LIGHT_GRAY, True)
    add_text(slide, "Seed를 바꿔도 반복되는 공통 오류", 0.90, 5.13,
             5.0, 0.34, 18, DARK, True)
    add_text(slide, "LoRA", 1.03, 5.66, 0.72, 0.28, 13, MID_GRAY, True,
             PP_ALIGN.CENTER)
    add_text(slide, "48/55", 1.75, 5.53, 1.35, 0.52, 28,
             BURGUNDY, True, PP_ALIGN.CENTER)
    add_text(slide, "동일 오분류 (87.3%)", 1.33, 6.03, 2.15, 0.27,
             12, MID_GRAY, False, PP_ALIGN.CENTER)

    add_text(slide, "Full", 3.86, 5.66, 0.72, 0.28, 13, MID_GRAY, True,
             PP_ALIGN.CENTER)
    add_text(slide, "30/55", 4.58, 5.53, 1.35, 0.52, 28,
             BURGUNDY, True, PP_ALIGN.CENTER)
    add_text(slide, "동일 오분류 (54.5%)", 4.16, 6.03, 2.15, 0.27,
             12, MID_GRAY, False, PP_ALIGN.CENTER)

    add_rect(slide, 6.54, 5.30, 0.025, 1.00, LIGHT_GRAY)
    add_text(slide,
             "실패 형태는 달랐지만 동일 사례에서 오류가 반복됨\n"
             "→ 단순 seed 변동보다 공통적인 Maybe 학습 한계 가능성",
             6.92, 5.39, 5.37, 0.78, 15, DARK, True)

    add_text(slide,
             "결론  모델 조정보다 다양한 불확실성 유형을 직접 제공하는 데이터 보강 필요",
             0.78, 6.91, 11.93, 0.34, 16, BURGUNDY_DARK, True,
             PP_ALIGN.CENTER)
    add_text(slide, "Source: v11 3-seed soft-voting, test n=500",
             9.45, 7.27, 3.25, 0.16, 8, MID_GRAY, False,
             PP_ALIGN.RIGHT)

    prs.save(OUTPUT)
    return OUTPUT


if __name__ == "__main__":
    print(build_slide())
