from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import pandas as pd

from kg.builder_input_loader import load_builder_text_inputs


# ---------------------------------------------------------------------
# Basic helpers
# ---------------------------------------------------------------------

_REQUIRED_SHEETS = {
    "resources",
    "flow_edges",
    "parallel_groups",
    "demand_policies",
    "demand_variants",
    "production_calendar",
    "defect_rules",
}


def _resolve_path(path_value: str) -> str:
    path = Path(path_value)
    if not path.exists():
        raise FileNotFoundError(f"Parameter workbook not found: {path}")
    return str(path.resolve())


def _read_sheet(workbook_path: str, sheet_name: str) -> pd.DataFrame:
    try:
        df = pd.read_excel(workbook_path, sheet_name=sheet_name)
    except ValueError as exc:
        raise ValueError(
            f"Required sheet '{sheet_name}' was not found in parameter workbook: "
            f"{workbook_path}"
        ) from exc

    df = df.dropna(how="all")
    df.columns = [str(col).strip() for col in df.columns]
    return df


def _read_optional_sheet(workbook_path: str, sheet_name: str) -> pd.DataFrame:
    try:
        return _read_sheet(workbook_path, sheet_name)
    except ValueError:
        return pd.DataFrame()


def _clean_scalar(value: Any) -> Any:
    if pd.isna(value):
        return None

    if isinstance(value, str):
        value = value.strip()
        return value if value else None

    return value


def _clean_records(df: pd.DataFrame) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []

    for raw_record in df.to_dict(orient="records"):
        record = {
            str(key).strip(): _clean_scalar(value)
            for key, value in raw_record.items()
        }

        if any(value is not None for value in record.values()):
            records.append(record)

    return records


def _as_text(value: Any, default: str = "") -> str:
    value = _clean_scalar(value)
    if value is None:
        return default
    return str(value).strip()


def _as_float(value: Any, default: Optional[float] = None) -> Optional[float]:
    value = _clean_scalar(value)

    if value is None:
        return default

    try:
        return float(value)
    except Exception:
        return default


def _as_bool(value: Any, default: bool = False) -> bool:
    value = _clean_scalar(value)

    if value is None:
        return default

    if isinstance(value, bool):
        return value

    text = str(value).strip().lower()

    if text in {"true", "1", "yes", "y"}:
        return True

    if text in {"false", "0", "no", "n"}:
        return False

    return default


def _format_number(value: Any) -> Any:
    value = _clean_scalar(value)

    if value is None:
        return ""

    if isinstance(value, float):
        if value.is_integer():
            return int(value)
        return round(value, 6)

    return value


def _records_to_dataframe(records: List[Dict[str, Any]], columns: List[str]) -> pd.DataFrame:
    rows = []

    for record in records:
        rows.append({column: _format_number(record.get(column)) for column in columns})

    return pd.DataFrame(rows, columns=columns)


def _validate_workbook_schema(workbook_path: str) -> None:
    xls = pd.ExcelFile(workbook_path)
    actual_sheets = set(xls.sheet_names)

    missing = sorted(_REQUIRED_SHEETS - actual_sheets)
    if missing:
        raise ValueError(
            "Parameter workbook is missing required sheets: "
            + ", ".join(missing)
            + f". Workbook path: {workbook_path}"
        )


# ---------------------------------------------------------------------
# Resource summary for ModelBuilder prompt
# ---------------------------------------------------------------------

def _build_stations_md(resources: List[Dict[str, Any]]) -> str:
    """
    Build a human-readable resource summary for the model builder.

    The name 'stations_md' is preserved for the existing main.py contract,
    but the content now follows the canonical parameter workbook schema.
    """

    filtered = [
        record
        for record in resources
        if _as_text(record.get("object_id"))
    ]

    columns = [
        "object_id",
        "flow_node_type",
        "stage_process_type",
        "process_time_s",
        "availability_pct",
        "mttr_s",
        "speed_m_s",
        "length_m",
        "capacity_parts",
        "working_power_kw",
        "waiting_power_kw",
        "transition_energy_per_event",
    ]

    df = _records_to_dataframe(filtered, columns)

    if df.empty:
        return "No resources were found in the parameter workbook."

    return df.to_string(index=False)


# ---------------------------------------------------------------------
# Sequence text for ModelBuilder prompt
# ---------------------------------------------------------------------

def _build_flow_lines(flow_edges: List[Dict[str, Any]], relation_filter: str) -> List[str]:
    lines: List[str] = []

    relation_map = {
        "feedsInto": "feeds_into",
        "feeds_into": "feeds_into",
        "side_input": "side_input",
        "defect_scrap": "defect_scrap",
        "fulfilled_from": "fulfilled_from",
        "fulfills_into": "fulfills_into",
    }

    for edge in flow_edges:
        raw_relation = _as_text(edge.get("relation_type"))
        relation = relation_map.get(raw_relation, raw_relation)

        if relation != relation_filter:
            continue

        src = _as_text(edge.get("source_node_id"))
        dst = _as_text(edge.get("target_node_id"))

        if not src or not dst:
            continue

        condition = _as_text(edge.get("condition"))
        probability = _as_float(edge.get("probability"))

        suffix_parts = []

        if condition:
            suffix_parts.append(f"condition={condition}")

        if probability is not None:
            suffix_parts.append(f"probability={probability:g}")

        suffix = f" ({', '.join(suffix_parts)})" if suffix_parts else ""
        lines.append(f"{src} -> {dst}{suffix}")

    return lines


def _build_parallel_group_lines(parallel_groups: List[Dict[str, Any]]) -> List[str]:
    grouped: Dict[str, List[str]] = {}

    for row in parallel_groups:
        group_id = _as_text(row.get("group_id"))
        member_id = _as_text(row.get("member_id"))

        if not group_id or not member_id:
            continue

        grouped.setdefault(group_id, []).append(member_id)

    lines = []

    for group_id, members in sorted(grouped.items()):
        unique_members = sorted(set(members))
        member_text = ", ".join(unique_members)
        lines.append(f"{group_id}: {member_text}")

    return lines


def _build_sequence_text(
    flow_edges: List[Dict[str, Any]],
    parallel_groups: List[Dict[str, Any]],
) -> str:
    sections: List[str] = []

    main_flow = _build_flow_lines(flow_edges, "feeds_into")
    if main_flow:
        sections.append("Directly-follows relationships:")
        sections.extend(main_flow)

    side_inputs = _build_flow_lines(flow_edges, "side_input")
    if side_inputs:
        sections.append("")
        sections.append("Side-input relationships:")
        sections.extend(side_inputs)

    defect_flows = _build_flow_lines(flow_edges, "defect_scrap")
    if defect_flows:
        sections.append("")
        sections.append("Defect / scrap relationships:")
        sections.extend(defect_flows)

    fulfillment_flows = _build_flow_lines(flow_edges, "fulfilled_from")
    fulfillment_flows.extend(_build_flow_lines(flow_edges, "fulfills_into"))
    if fulfillment_flows:
        sections.append("")
        sections.append("Demand / fulfillment relationships:")
        sections.extend(fulfillment_flows)

    parallel_lines = _build_parallel_group_lines(parallel_groups)
    if parallel_lines:
        sections.append("")
        sections.append("Parallel relationships:")
        sections.extend(parallel_lines)

    if not sections:
        return "No flow relationships were found in the parameter workbook."

    return "\n".join(sections)


# ---------------------------------------------------------------------
# Source summary
# ---------------------------------------------------------------------

def _summarize_workbook(
    workbook_path: str,
    resources: List[Dict[str, Any]],
    flow_edges: List[Dict[str, Any]],
    parallel_groups: List[Dict[str, Any]],
    demand_policies: List[Dict[str, Any]],
    demand_variants: List[Dict[str, Any]],
    production_calendar: List[Dict[str, Any]],
    defect_rules: List[Dict[str, Any]],
) -> Dict[str, Any]:
    resource_type_counts: Dict[str, int] = {}

    for record in resources:
        flow_node_type = _as_text(record.get("flow_node_type"), "Unknown")
        resource_type_counts[flow_node_type] = resource_type_counts.get(flow_node_type, 0) + 1

    return {
        "input_mode": "parameter",
        "mode_name": "parameter mode",
        "parameter_workbook_path": workbook_path,
        "resource_count": len(resources),
        "resource_type_counts": resource_type_counts,
        "flow_edge_count": len(flow_edges),
        "parallel_group_row_count": len(parallel_groups),
        "demand_policy_count": len(demand_policies),
        "demand_variant_count": len(demand_variants),
        "production_calendar_row_count": len(production_calendar),
        "defect_rule_count": len(defect_rules),
    }


# ---------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------

def load_parameter_inputs(scenario: dict) -> dict:
    """
    Load CFS parameter-mode inputs from a canonical parameter workbook.

    Expected scenario schema:
    scenario["data_sources"]["parameter_workbook_path"] = ".../cfs_parameters.xlsx"

    The returned dictionary intentionally matches the old loader contract:
    - stations_md
    - sequence_text
    - buffers_info
    - defect_info
    - cpd_info
    - source_summary

    This allows main.py and the current ModelBuilder prompt path to keep working
    while the backend data source is migrated to the canonical workbook.
    """

    data_sources = scenario.get("data_sources", {})
    workbook_path_raw = data_sources.get("parameter_workbook_path")

    if not workbook_path_raw:
        raise KeyError(
            "Scenario data_sources is missing required key "
            "'parameter_workbook_path' for parameter mode."
        )

    workbook_path = _resolve_path(str(workbook_path_raw))
    _validate_workbook_schema(workbook_path)

    builder_texts = load_builder_text_inputs(scenario)

    resources = _clean_records(_read_sheet(workbook_path, "resources"))
    flow_edges = _clean_records(_read_sheet(workbook_path, "flow_edges"))
    parallel_groups = _clean_records(_read_sheet(workbook_path, "parallel_groups"))
    demand_policies = _clean_records(_read_sheet(workbook_path, "demand_policies"))
    demand_variants = _clean_records(_read_sheet(workbook_path, "demand_variants"))
    production_calendar = _clean_records(_read_sheet(workbook_path, "production_calendar"))
    defect_rules = _clean_records(_read_sheet(workbook_path, "defect_rules"))

    stations_md = _build_stations_md(resources)
    sequence_text = _build_sequence_text(
        flow_edges=flow_edges,
        parallel_groups=parallel_groups,
    )

    source_summary = _summarize_workbook(
        workbook_path=workbook_path,
        resources=resources,
        flow_edges=flow_edges,
        parallel_groups=parallel_groups,
        demand_policies=demand_policies,
        demand_variants=demand_variants,
        production_calendar=production_calendar,
        defect_rules=defect_rules,
    )

    return {
        "stations_md": stations_md,
        "sequence_text": sequence_text,
        "buffers_info": builder_texts["buffers_info"],
        "defect_info": builder_texts["defect_info"],
        "cpd_info": builder_texts["cpd_info"],
        "source_summary": source_summary,
    }