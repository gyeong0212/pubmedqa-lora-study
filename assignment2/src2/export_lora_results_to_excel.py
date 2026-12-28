"""Create one Excel sheet per completed LoRA or Full FT experiment."""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import re
from typing import Any

from openpyxl import Workbook, load_workbook
from openpyxl.formatting.rule import ColorScaleRule
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.table import Table, TableStyleInfo


ROOT = Path(__file__).resolve().parents[1]
CHECKPOINTS = ROOT / "checkpoints2"
OUTPUT = ROOT / "analysis" / "qwen25_lora_experiment_results.xlsx"


def flatten(value: Any, prefix: str = "") -> dict[str, Any]:
    flattened: dict[str, Any] = {}
    if isinstance(value, dict):
        for key, child in value.items():
            field = f"{prefix}.{key}" if prefix else key
            flattened.update(flatten(child, field))
    elif isinstance(value, list):
        flattened[prefix] = json.dumps(value, ensure_ascii=False)
    else:
        flattened[prefix] = value
    return flattened


def module_group(targets: Any) -> str:
    if targets == "all-linear":
        return "all-linear"
    target_set = set(targets or [])
    if target_set == {
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    }:
        return "all-linear"
    if target_set == {"q_proj", "k_proj", "v_proj", "o_proj"}:
        return "attention q/k/v/o"
    if target_set == {"q_proj", "v_proj"}:
        return "attention q/v"
    if target_set == {"gate_proj", "up_proj", "down_proj"}:
        return "mlp gate/up/down"
    return ", ".join(targets) if isinstance(targets, list) else str(targets)


def layer_group(layers: Any) -> str:
    if layers is None:
        return "all 28"
    if isinstance(layers, list) and layers:
        if layers == list(range(layers[0], layers[-1] + 1)):
            return f"{layers[0]}-{layers[-1]} ({len(layers)} layers)"
        return ", ".join(map(str, layers))
    return str(layers)


def collect() -> list[dict[str, Any]]:
    experiments = []
    for result_path in sorted(CHECKPOINTS.glob("*/results.json")):
        result = json.loads(result_path.read_text(encoding="utf-8"))
        experiment = result.get("experiment")
        if not isinstance(experiment, dict):
            continue
        lora = experiment.get("lora")
        is_lora = isinstance(lora, dict)
        is_full = experiment.get("method") == "full_finetuning"
        if not is_lora and not is_full:
            continue

        flat = flatten(result)
        if is_lora:
            training = experiment.get("training", {})
            implementation = (
                "Direct PyTorch"
                if result_path.parent.name.startswith("direct_")
                else "PEFT"
            )
            method = "LoRA"
            modules = module_group(lora.get("target_modules"))
            layers = layer_group(lora.get("layers_to_transform"))
            rank = lora.get("r")
            alpha = lora.get("alpha")
        else:
            training = experiment
            implementation = "Transformers Trainer"
            method = "Full fine-tuning"
            modules = "all parameters"
            layers = "all 28"
            rank = None
            alpha = None

        experiments.append(
            {
                "source_folder": result_path.parent.name,
                "result_file": str(result_path.resolve()),
                "method": method,
                "implementation": implementation,
                "module_group": modules,
                "layers": layers,
                "rank": rank,
                "alpha": alpha,
                "learning_rate": training.get("learning_rate"),
                "seed": experiment.get("seed"),
                "fold": experiment.get("fold"),
                "json": flat,
            }
        )
    return experiments


def format_cell(cell: Any, field: str) -> None:
    if field.endswith(("accuracy", "macro_f1", "precision", "recall", "_f1")):
        cell.number_format = "0.00%"
    elif "learning_rate" in field:
        cell.number_format = "0.00E+00"
    elif isinstance(cell.value, float):
        cell.number_format = "0.000000"
    cell.alignment = Alignment(vertical="top", wrap_text=True)


def field_category(field: str) -> str:
    if field.startswith("experiment."):
        return "조건"
    if field.startswith("baseline."):
        return "Baseline"
    if field.startswith("test."):
        return "Test 결과"
    if field.startswith("best_") or field == "train_loss":
        return "학습·선택 결과"
    return "기본 정보"


CATEGORY_ORDER = {
    "조건": 0,
    "기본 정보": 1,
    "Baseline": 2,
    "학습·선택 결과": 3,
    "Test 결과": 4,
}

PREFERRED_FIELDS = [
    "experiment.experiment_name", "experiment.model", "experiment.fold",
    "experiment.seed", "experiment.max_length",
    "experiment.method", "experiment.model_id",
    "experiment.num_train_epochs", "experiment.train_batch_size",
    "experiment.eval_batch_size", "experiment.gradient_accumulation_steps",
    "experiment.learning_rate", "experiment.optimizer",
    "experiment.weight_decay", "experiment.lr_scheduler",
    "experiment.warmup_ratio", "experiment.max_grad_norm",
    "experiment.early_stopping_patience",
    "experiment.selection_metric",
    "experiment.training.num_train_epochs", "experiment.training.train_batch_size",
    "experiment.training.eval_batch_size",
    "experiment.training.gradient_accumulation_steps",
    "experiment.training.learning_rate", "experiment.training.optimizer",
    "experiment.training.weight_decay", "experiment.training.lr_scheduler",
    "experiment.training.warmup_ratio", "experiment.training.max_grad_norm",
    "experiment.lora.target_modules", "experiment.lora.layers_to_transform",
    "experiment.lora.r", "experiment.lora.alpha", "experiment.lora.dropout",
    "experiment.early_stopping.patience",
    "experiment.early_stopping.selection_metric",
    "model", "fold", "train_size", "validation_size", "test_size",
    "baseline.eval_loss", "baseline.eval_accuracy", "baseline.eval_macro_f1",
    "best_validation", "best_epoch", "best_checkpoint_name", "train_loss",
    "test.test_loss", "test.test_accuracy", "test.test_macro_f1",
    "test.test_yes_precision", "test.test_yes_recall", "test.test_yes_f1",
    "test.test_no_precision", "test.test_no_recall", "test.test_no_f1",
    "test.test_maybe_precision", "test.test_maybe_recall", "test.test_maybe_f1",
    "test.test_runtime", "test.test_samples_per_second",
]


def unique_sheet_name(index: int, folder: str) -> str:
    safe = re.sub(r"[\\/*?:\[\]]", "_", folder)
    return f"{index:02d}_{safe}"[:31]


def checkpoint_step(path: Path) -> int:
    match = re.search(r"checkpoint-(\d+)", str(path))
    return int(match.group(1)) if match else 0


def epoch_validation_rows(experiment: dict[str, Any]) -> tuple[list[dict[str, Any]], str | None]:
    """Read the most complete trainer state belonging to this result."""
    run_dir = CHECKPOINTS / experiment["source_folder"]
    states = sorted(
        run_dir.glob("checkpoint-*/trainer_state.json"),
        key=checkpoint_step,
    )
    if not states:
        return [], None

    data = experiment["json"]
    best_epoch = data.get("best_epoch")
    patience = data.get(
        "experiment.early_stopping.patience",
        data.get("experiment.early_stopping_patience"),
    )
    configured_epochs = data.get(
        "experiment.training.num_train_epochs",
        data.get("experiment.num_train_epochs"),
    )
    best_checkpoint = data.get("best_checkpoint_name")
    best_step = checkpoint_step(Path(str(best_checkpoint or "")))

    expected_step = None
    if best_epoch and patience is not None and configured_epochs is not None and best_step:
        expected_stop_epoch = min(float(configured_epochs), float(best_epoch) + int(patience))
        steps_per_epoch = best_step / float(best_epoch)
        expected_step = round(expected_stop_epoch * steps_per_epoch)

    if expected_step is not None:
        candidates = [state for state in states if checkpoint_step(state) <= expected_step]
        state_path = max(candidates, key=checkpoint_step) if candidates else states[-1]
    else:
        state_path = states[-1]

    trainer_state = json.loads(state_path.read_text(encoding="utf-8"))
    rows = []
    for record in trainer_state.get("log_history", []):
        if "eval_accuracy" not in record:
            continue
        epoch = record.get("epoch")
        rows.append(
            {
                "epoch": epoch,
                "step": record.get("step"),
                "validation_accuracy": record.get("eval_accuracy"),
                "validation_macro_f1": record.get("eval_macro_f1"),
                "validation_loss": record.get("eval_loss"),
                "yes_f1": record.get("eval_yes_f1"),
                "no_f1": record.get("eval_no_f1"),
                "maybe_f1": record.get("eval_maybe_f1"),
                "best_epoch": (
                    best_epoch is not None
                    and epoch is not None
                    and abs(float(epoch) - float(best_epoch)) < 1e-6
                ),
            }
        )
    return rows, str(state_path.resolve())


def add_index(workbook: Workbook, experiments: list[dict[str, Any]], names: list[str]) -> None:
    sheet = workbook.active
    sheet.title = "실험목록"
    headers = [
        "sheet", "source_folder", "method", "implementation", "module_group", "layers",
        "rank", "alpha", "learning_rate", "seed", "fold", "best_validation",
        "best_epoch", "train_loss", "test_accuracy", "test_macro_f1",
        "test_runtime", "result_file",
    ]
    sheet.append(headers)
    for name, experiment in zip(names, experiments):
        data = experiment["json"]
        sheet.append(
            [
                name, experiment["source_folder"], experiment["method"],
                experiment["implementation"], experiment["module_group"],
                experiment["layers"], experiment["rank"],
                experiment["alpha"], experiment["learning_rate"], experiment["seed"],
                experiment["fold"], data.get("best_validation"), data.get("best_epoch"),
                data.get("train_loss"), data.get("test.test_accuracy"),
                data.get("test.test_macro_f1"), data.get("test.test_runtime"),
                experiment["result_file"],
            ]
        )

    header_fill = PatternFill("solid", fgColor="1F4E78")
    for cell in sheet[1]:
        cell.fill = header_fill
        cell.font = Font(color="FFFFFF", bold=True)
        cell.alignment = Alignment(horizontal="center")
    sheet.freeze_panes = "B2"
    table = Table(displayName="ExperimentIndex", ref=sheet.dimensions)
    table.tableStyleInfo = TableStyleInfo(
        name="TableStyleMedium2", showFirstColumn=False, showLastColumn=False,
        showRowStripes=True, showColumnStripes=False,
    )
    sheet.add_table(table)
    for column_index, header in enumerate(headers, 1):
        values = [sheet.cell(row, column_index).value for row in range(2, sheet.max_row + 1)]
        lengths = [len(header) + 2] + [len(str(value)) + 2 for value in values if value is not None]
        sheet.column_dimensions[get_column_letter(column_index)].width = min(max(11, *lengths), 34)
        for row in range(2, sheet.max_row + 1):
            format_cell(sheet.cell(row, column_index), header)
    for row, (name, experiment) in enumerate(zip(names, experiments), 2):
        sheet.cell(row, 1).hyperlink = f"#'{name}'!A1"
        sheet.cell(row, 1).style = "Hyperlink"
        sheet.cell(row, len(headers)).hyperlink = f"file://{experiment['result_file']}"
        sheet.cell(row, len(headers)).style = "Hyperlink"
    for metric in ("best_validation", "test_accuracy", "test_macro_f1"):
        column = get_column_letter(headers.index(metric) + 1)
        sheet.conditional_formatting.add(
            f"{column}2:{column}{sheet.max_row}",
            ColorScaleRule(
                start_type="min", start_color="F8696B",
                mid_type="percentile", mid_value=50, mid_color="FFEB84",
                end_type="max", end_color="63BE7B",
            ),
        )


def add_experiment_sheet(
    workbook: Workbook,
    sheet_name: str,
    experiment: dict[str, Any],
    table_index: int,
) -> None:
    sheet = workbook.create_sheet(sheet_name)
    blue = PatternFill("solid", fgColor="1F4E78")
    sheet.merge_cells("A1:C1")
    sheet["A1"] = experiment["source_folder"]
    sheet["A1"].fill = blue
    sheet["A1"].font = Font(size=15, bold=True, color="FFFFFF")
    sheet["A2"] = "results.json"
    sheet["B2"] = experiment["result_file"]
    sheet["B2"].hyperlink = f"file://{experiment['result_file']}"
    sheet["B2"].style = "Hyperlink"
    sheet["E1"] = "← 실험목록"
    sheet["E1"].hyperlink = "#'실험목록'!A1"
    sheet["E1"].style = "Hyperlink"
    sheet.append([])
    sheet.append(["구분", "JSON 필드", "값"])
    header_row = sheet.max_row

    preference = {field: index for index, field in enumerate(PREFERRED_FIELDS)}
    fields = sorted(
        experiment["json"],
        key=lambda field: (
            CATEGORY_ORDER[field_category(field)],
            preference.get(field, 10_000),
            field,
        ),
    )
    for field in fields:
        sheet.append([field_category(field), field, experiment["json"][field]])

    for cell in sheet[header_row]:
        cell.fill = blue
        cell.font = Font(color="FFFFFF", bold=True)
        cell.alignment = Alignment(horizontal="center")
    sheet.freeze_panes = f"A{header_row + 1}"
    table = Table(
        displayName=f"Experiment{table_index:02d}",
        ref=f"A{header_row}:C{sheet.max_row}",
    )
    table.tableStyleInfo = TableStyleInfo(
        name="TableStyleMedium2", showFirstColumn=False, showLastColumn=False,
        showRowStripes=True, showColumnStripes=False,
    )
    sheet.add_table(table)
    sheet.column_dimensions["A"].width = 19
    sheet.column_dimensions["B"].width = 48
    sheet.column_dimensions["C"].width = 85
    sheet.column_dimensions["E"].width = 15
    fills = {
        "조건": "D9EAF7", "기본 정보": "E2F0D9", "Baseline": "FFF2CC",
        "학습·선택 결과": "FCE4D6", "Test 결과": "E4DFEC",
    }
    for row in range(header_row + 1, sheet.max_row + 1):
        category = sheet.cell(row, 1).value
        sheet.cell(row, 1).fill = PatternFill("solid", fgColor=fills[category])
        sheet.cell(row, 1).font = Font(bold=True)
        field = sheet.cell(row, 2).value
        format_cell(sheet.cell(row, 3), field)
        for column in range(1, 4):
            sheet.cell(row, column).alignment = Alignment(
                vertical="top", wrap_text=column == 3
            )

    epoch_rows, state_path = epoch_validation_rows(experiment)
    if epoch_rows:
        title_row = sheet.max_row + 2
        sheet.merge_cells(
            start_row=title_row,
            start_column=1,
            end_row=title_row,
            end_column=9,
        )
        sheet.cell(title_row, 1).value = "Epoch별 검증 결과"
        sheet.cell(title_row, 1).fill = blue
        sheet.cell(title_row, 1).font = Font(size=13, bold=True, color="FFFFFF")
        sheet.cell(title_row + 1, 1).value = "trainer_state.json"
        sheet.cell(title_row + 1, 2).value = state_path
        sheet.cell(title_row + 1, 2).hyperlink = f"file://{state_path}"
        sheet.cell(title_row + 1, 2).style = "Hyperlink"

        epoch_headers = [
            "epoch", "step", "validation_accuracy", "validation_macro_f1",
            "validation_loss", "yes_f1", "no_f1", "maybe_f1", "best_epoch",
        ]
        epoch_header_row = title_row + 2
        for column, header in enumerate(epoch_headers, 1):
            cell = sheet.cell(epoch_header_row, column, header)
            cell.fill = blue
            cell.font = Font(color="FFFFFF", bold=True)
            cell.alignment = Alignment(horizontal="center")
        for epoch_row in epoch_rows:
            sheet.append([epoch_row.get(header) for header in epoch_headers])

        epoch_table = Table(
            displayName=f"EpochValidation{table_index:02d}",
            ref=f"A{epoch_header_row}:I{sheet.max_row}",
        )
        epoch_table.tableStyleInfo = TableStyleInfo(
            name="TableStyleMedium4", showFirstColumn=False, showLastColumn=False,
            showRowStripes=True, showColumnStripes=False,
        )
        sheet.add_table(epoch_table)
        for column, header in enumerate(epoch_headers, 1):
            sheet.column_dimensions[get_column_letter(column)].width = max(
                sheet.column_dimensions[get_column_letter(column)].width or 0,
                min(max(12, len(header) + 2), 25),
            )
            for row in range(epoch_header_row + 1, sheet.max_row + 1):
                format_cell(sheet.cell(row, column), header)
        accuracy_column = get_column_letter(epoch_headers.index("validation_accuracy") + 1)
        sheet.conditional_formatting.add(
            f"{accuracy_column}{epoch_header_row + 1}:{accuracy_column}{sheet.max_row}",
            ColorScaleRule(
                start_type="min", start_color="F8696B",
                mid_type="percentile", mid_value=50, mid_color="FFEB84",
                end_type="max", end_color="63BE7B",
            ),
        )


def add_guide(workbook: Workbook, count: int) -> None:
    sheet = workbook.create_sheet("안내", 1)
    rows = [
        ("LoRA 및 Full fine-tuning results.json 실험별 정리",),
        ("생성 시각", datetime.now()),
        ("완료 실험", count),
        ("실험목록", "조건별 필터 및 각 실험 시트로 이동"),
        ("개별 시트", "results.json 하나당 시트 하나; 조건/Baseline/학습·선택/Test 결과 구분"),
        ("Epoch별 검증", "각 시트 아래 trainer_state.json의 epoch별 Accuracy, Macro F1, loss와 클래스 F1 표시"),
        ("데이터 원칙", "목록의 필터 편의 열 외에는 results.json에 실제 저장된 값만 사용"),
        ("제외", "학습 시간 추정이나 계산으로 만든 성능 지표는 포함하지 않음"),
        ("갱신", "python3 src2/export_lora_results_to_excel.py"),
    ]
    for row in rows:
        sheet.append(row)
    sheet["A1"].fill = PatternFill("solid", fgColor="1F4E78")
    sheet["A1"].font = Font(size=16, bold=True, color="FFFFFF")
    sheet.column_dimensions["A"].width = 19
    sheet.column_dimensions["B"].width = 100
    sheet["B2"].number_format = "yyyy-mm-dd hh:mm:ss"
    for row in range(2, sheet.max_row + 1):
        sheet.cell(row, 1).font = Font(bold=True)
        sheet.cell(row, 2).alignment = Alignment(wrap_text=True)


def main() -> None:
    experiments = collect()
    if not experiments:
        raise RuntimeError(f"No completed fine-tuning results found in {CHECKPOINTS}")
    names = [
        unique_sheet_name(index, experiment["source_folder"])
        for index, experiment in enumerate(experiments, 1)
    ]
    workbook = Workbook()
    add_index(workbook, experiments, names)
    add_guide(workbook, len(experiments))
    for index, (name, experiment) in enumerate(zip(names, experiments), 1):
        add_experiment_sheet(workbook, name, experiment, index)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    workbook.save(OUTPUT)
    checked = load_workbook(OUTPUT, read_only=True)
    checked.close()
    method_counts: dict[str, int] = {}
    for experiment in experiments:
        method = experiment["method"]
        method_counts[method] = method_counts.get(method, 0) + 1
    print(f"Completed fine-tuning experiments: {len(experiments)}")
    for method, count in sorted(method_counts.items()):
        print(f"  {method}: {count}")
    print(f"Experiment sheets: {len(names)}")
    print(f"Saved Excel: {OUTPUT}")


if __name__ == "__main__":
    main()
