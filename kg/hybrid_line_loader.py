from statistics import mean

import openpyxl
import pandas as pd

from kg.builder_input_loader import load_builder_text_inputs


def safe_float(x, default=0.0) -> float:
    try:
        if x is None:
            return float(default)
        if isinstance(x, str):
            s = x.strip()
            if s in {"", "-", "n/a", "N/A"}:
                return float(default)
        return float(x)
    except Exception:
        return float(default)


def load_press_stats(press_eventlog_path: str) -> dict:
    df = pd.read_excel(press_eventlog_path, sheet_name="EventLog")
    df["MachineState"] = df["MachineState"].astype(str).str.strip().str.lower()

    working = df[df["MachineState"] == "working"]["Duration_s"].tolist()
    failed = df[df["MachineState"] == "failed"]["Duration_s"].tolist()

    mean_working = mean(working) if working else 93.93
    mean_failed = mean(failed) if failed else 194.0

    total_working = sum(working) if working else 0.0
    total_failed = sum(failed) if failed else 0.0
    availability = (
        100.0 * total_working / (total_working + total_failed)
        if (total_working + total_failed) > 0
        else 96.67
    )

    return {
        "mean_working_s": round(mean_working, 2),
        "mean_failed_s": round(mean_failed, 2),
        "availability_pct": round(availability, 2),
        "mttr_s": round(mean_failed, 2),
    }


def build_hybrid_line_stations_table(line_data_path: str, press_eventlog_path: str) -> str:
    wb = openpyxl.load_workbook(line_data_path, data_only=True)
    ws = wb["CFSMachinePerformanceMetrics"]

    press_stats = load_press_stats(press_eventlog_path)
    rows = []

    for row in ws.iter_rows(min_row=2, values_only=True):
        op, op_type, ct, avb, mttr, p_proc, p_idle, p_trans = row
        if op is None:
            continue

        op = str(op).strip()

        if op == "OP70.1-3":
            for name in ["OP70_1", "OP70_2", "OP70_3"]:
                rows.append({
                    "MachineName": name,
                    "Type": op_type,
                    "Avg_Time_per_part_s": press_stats["mean_working_s"],
                    "Availability_%": press_stats["availability_pct"],
                    "MTTR_s": press_stats["mttr_s"],
                    "EnergyWorking": safe_float(p_proc, 1.0),
                })
        elif op.startswith("OP"):
            rows.append({
                "MachineName": op,
                "Type": op_type,
                "Avg_Time_per_part_s": safe_float(ct, 0.0),
                "Availability_%": safe_float(avb, 100.0),
                "MTTR_s": safe_float(mttr, 0.0),
                "EnergyWorking": safe_float(p_proc, 0.0),
            })

    df = pd.DataFrame(rows)
    return df.to_string(index=False)


def build_hybrid_line_sequence_text() -> str:
    return """Directly-follows relationships:
OP10 -> C1
C1 -> OP20
OP20 -> OP30
OP30 -> OP40
OP40 -> OP50
OP50 -> OP60
OP60 -> OP70_1 / OP70_2 / OP70_3
OP70_1 / OP70_2 / OP70_3 -> OP80
OP80 -> OP90
OP90 -> OP100
OP100 -> OP110
OP110 -> OP120
OP120 -> OP130

Parallel relationships:
OP70_1, OP70_2, and OP70_3 are parallel identical presses representing the OP70 stage.
"""


def load_hybrid_line_inputs(scenario: dict) -> dict:
    data_sources = scenario["data_sources"]
    line_data_path = data_sources["line_data_path"]
    press_eventlog_path = data_sources["press_eventlog_path"]

    if not line_data_path or not press_eventlog_path:
        raise ValueError("Hybrid-line scenario does not define the required data files.")

    builder_texts = load_builder_text_inputs(scenario)

    stations_md = build_hybrid_line_stations_table(line_data_path, press_eventlog_path)
    sequence_text = build_hybrid_line_sequence_text()

    return {
        "stations_md": stations_md,
        "sequence_text": sequence_text,
        "buffers_info": builder_texts["buffers_info"],
        "defect_info": builder_texts["defect_info"],
        "cpd_info": builder_texts["cpd_info"],
        "source_summary": {
            "input_mode": "parameter",
            "mode_name": "parameter mode",
            "line_data_path": line_data_path,
            "press_eventlog_path": press_eventlog_path,
        },
    }