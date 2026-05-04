from __future__ import annotations

from datetime import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import pandas as pd

from kg.schema.scenario_ir import (
    IREdge,
    IRDemandPolicy,
    IRNode,
    IRParallelGroup,
    IRParameterFact,
    IRSourceRef,
    IRTimetable,
    IRTimetableEntry,
    ScenarioIR,
)


# ---------------------------------------------------------------------
# Workbook schema
# ---------------------------------------------------------------------

REQUIRED_SHEETS = {
    "resources",
    "flow_edges",
    "parallel_groups",
    "demand_policies",
    "demand_variants",
    "production_calendar",
    "defect_rules",
}

OPTIONAL_SHEETS = {
    "README",
    "setup_times_matrix",
    "setup_times_long",
    "source_traceability",
}

VALID_SEMANTIC_TYPES = {
    "Operation",
    "Assembly",
    "Conveyor",
    "Buffer",
    "Store",
    "FinishedGoodsInventory",
    "Source",
    "Sink",
    "DemandNode",
    "ParallelGroup",
    "Timetable",
    "ScheduleEntry",
    "Custom",
}

VALID_IR_RELATIONS = {
    "feeds_into",
    "side_input",
    "fulfilled_from",
    "applies_timetable_to",
    "member_of_parallel_group",
    "controls_demand_for",
    "custom",
}


PARAMETER_FIELD_MAPPING = [
    ("process_time_s", "process_time", "s"),
    ("availability_pct", "availability", "%"),
    ("mttr_s", "mttr", "s"),
    ("speed_m_s", "speed", "m/s"),
    ("length_m", "length", "m"),
    ("capacity_parts", "capacity", "parts"),
    ("working_power_kw", "working_power", "kW"),
    ("waiting_power_kw", "waiting_power", "kW"),
    ("transition_power_kw", "transition_consumption", "kW"),
]


# ---------------------------------------------------------------------
# Basic helpers
# ---------------------------------------------------------------------

def _clean_scalar(value: Any) -> Any:
    if value is None:
        return None

    try:
        if pd.isna(value):
            return None
    except Exception:
        pass

    if isinstance(value, str):
        value = value.strip()
        return value if value else None

    return value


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


def _as_int(value: Any, default: Optional[int] = None) -> Optional[int]:
    number = _as_float(value, None)
    if number is None:
        return default
    return int(number)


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


def _split_list(value: Any) -> List[str]:
    text = _as_text(value)

    if not text:
        return []

    if text.upper() == "ALL":
        return ["ALL"]

    for sep in [";", "|"]:
        text = text.replace(sep, ",")

    return [item.strip() for item in text.split(",") if item.strip()]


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


def _resolve_parameter_workbook_path(scenario: Dict[str, Any]) -> str:
    data_sources = scenario.get("data_sources", {})
    path_value = data_sources.get("parameter_workbook_path")

    if not path_value:
        raise KeyError(
            "Scenario data_sources is missing required key "
            "'parameter_workbook_path' for parameter IR extraction."
        )

    path = Path(str(path_value))

    if not path.exists():
        raise FileNotFoundError(f"Parameter workbook not found: {path}")

    return str(path.resolve())


def _validate_workbook_schema(workbook_path: str) -> None:
    xls = pd.ExcelFile(workbook_path)
    actual_sheets = set(xls.sheet_names)

    missing = sorted(REQUIRED_SHEETS - actual_sheets)
    if missing:
        raise ValueError(
            "Parameter workbook is missing required sheets: "
            + ", ".join(missing)
            + f". Workbook path: {workbook_path}"
        )


def _hhmm_to_minute(value: Any) -> int:
    value = _clean_scalar(value)

    if value is None:
        raise ValueError("Empty time value cannot be converted to minutes.")

    if isinstance(value, time):
        return value.hour * 60 + value.minute

    if hasattr(value, "hour") and hasattr(value, "minute"):
        return int(value.hour) * 60 + int(value.minute)

    text = str(value).strip()

    if text == "24:00":
        return 1440

    if ":" not in text:
        raise ValueError(f"Invalid HH:MM time value: {value}")

    hour_text, minute_text = text.split(":", 1)
    hour = int(hour_text)
    minute = int(minute_text)

    if hour == 24 and minute == 0:
        return 1440

    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        raise ValueError(f"Invalid HH:MM time value: {value}")

    return hour * 60 + minute


def _all_production_resource_ids(ir: ScenarioIR) -> List[str]:
    included = {"Operation", "Assembly", "Conveyor"}
    return [
        node.node_id
        for node in ir.nodes
        if node.semantic_type in included
    ]


def _edge_identity(edge: IREdge) -> Tuple[str, str, str, Tuple[Tuple[str, str], ...]]:
    attr_items = tuple(sorted((str(k), str(v)) for k, v in edge.attributes.items()))
    return edge.src, edge.dst, edge.relation, attr_items


# ---------------------------------------------------------------------
# Extractor
# ---------------------------------------------------------------------

class ParameterIRExtractor:
    """
    Canonical parameter-mode IR extractor.

    Source of truth:
      scenario["data_sources"]["parameter_workbook_path"]

    This extractor intentionally avoids CFS-specific fallbacks. If a fact is
    needed by the IR, it should be represented in the canonical workbook.
    """

    def __init__(self, scenario: Dict[str, Any]) -> None:
        self.scenario = scenario
        self.workbook_path = _resolve_parameter_workbook_path(scenario)
        _validate_workbook_schema(self.workbook_path)

        self.resources = _clean_records(_read_sheet(self.workbook_path, "resources"))
        self.flow_edges = _clean_records(_read_sheet(self.workbook_path, "flow_edges"))
        self.parallel_groups = _clean_records(_read_sheet(self.workbook_path, "parallel_groups"))
        self.demand_policies = _clean_records(_read_sheet(self.workbook_path, "demand_policies"))
        self.demand_variants = _clean_records(_read_sheet(self.workbook_path, "demand_variants"))
        self.production_calendar = _clean_records(_read_sheet(self.workbook_path, "production_calendar"))
        self.defect_rules = _clean_records(_read_sheet(self.workbook_path, "defect_rules"))

        self.setup_times_long = _clean_records(_read_optional_sheet(self.workbook_path, "setup_times_long"))
        self.source_traceability = _clean_records(_read_optional_sheet(self.workbook_path, "source_traceability"))

        self.source_refs = self._build_source_refs()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def extract(self) -> ScenarioIR:
        ir = ScenarioIR(
            scenario_id=self.scenario["scenario_id"],
            business_notes=list(self.scenario.get("builder_notes", [])),
            metadata={
                "input_mode": self.scenario.get("input_mode", "parameter"),
                "extractor": "ParameterIRExtractor",
                "source_summary": {
                    "parameter_workbook_path": self.workbook_path,
                    "resource_count": len(self.resources),
                    "flow_edge_count": len(self.flow_edges),
                    "parallel_group_row_count": len(self.parallel_groups),
                    "demand_policy_count": len(self.demand_policies),
                    "demand_variant_count": len(self.demand_variants),
                    "production_calendar_row_count": len(self.production_calendar),
                    "defect_rule_count": len(self.defect_rules),
                    "setup_time_row_count": len(self.setup_times_long),
                },
                "source_traceability": self.source_traceability,
            },
        )

        for source_ref in self.source_refs.values():
            ir.add_source_ref(source_ref)

        for node in self._build_nodes():
            ir.add_node(node)

        for group in self._build_parallel_groups():
            if ir.get_node(group.group_id) is None:
                ir.add_node(self._build_parallel_group_node(group))

            ir.add_parallel_group(group)

            for member in group.members:
                ir.add_edge(
                    IREdge(
                        src=member,
                        dst=group.group_id,
                        relation="member_of_parallel_group",
                        attributes={
                            "source_sheet": "parallel_groups",
                            "stage_scope": group.stage_scope,
                        },
                    )
                )

        for edge in self._build_flow_edges():
            ir.add_edge(edge)

        for edge in self._build_demand_edges():
            ir.add_edge(edge)

        for edge in self._build_defect_edges():
            ir.add_edge(edge)

        for timetable in self._build_timetables(ir):
            ir.add_timetable(timetable)

        for policy in self._build_demand_policies():
            ir.add_demand_policy(policy)

        self._deduplicate_edges(ir)
        ir.validate()
        return ir

    # ------------------------------------------------------------------
    # Source refs
    # ------------------------------------------------------------------
    def _build_source_refs(self) -> Dict[str, IRSourceRef]:
        sheet_names = [
            "resources",
            "flow_edges",
            "parallel_groups",
            "demand_policies",
            "demand_variants",
            "production_calendar",
            "defect_rules",
            "setup_times_long",
            "source_traceability",
        ]

        refs: Dict[str, IRSourceRef] = {}

        for sheet_name in sheet_names:
            refs[sheet_name] = IRSourceRef(
                source_id=sheet_name,
                source_type="spreadsheet",
                source_path=self.workbook_path,
                source_field=sheet_name,
                note=f"Canonical parameter workbook sheet: {sheet_name}",
            )

        return refs

    # ------------------------------------------------------------------
    # Nodes
    # ------------------------------------------------------------------
    def _build_nodes(self) -> List[IRNode]:
        nodes: List[IRNode] = []

        for record in self.resources:
            object_id = _as_text(record.get("object_id"))
            if not object_id:
                continue

            semantic_type = _as_text(record.get("semantic_type"), "Custom")
            if semantic_type not in VALID_SEMANTIC_TYPES:
                raise ValueError(
                    f"Invalid semantic_type '{semantic_type}' for resource '{object_id}'."
                )

            labels = _split_list(record.get("labels"))

            raw_type = _as_text(record.get("raw_type"))
            source_note = _as_text(record.get("source_note"))

            attributes = {
                "node_category": semantic_type,
                "source_sheet": "resources",
            }

            if raw_type:
                attributes["raw_type"] = raw_type

            if source_note:
                attributes["source_note"] = source_note

            node = IRNode(
                node_id=object_id,
                semantic_type=semantic_type,
                capability_profile=_as_text(record.get("capability_profile")) or None,
                energy_model=_as_text(record.get("energy_model")) or None,
                is_machine_like=_as_bool(record.get("is_machine_like"), self._default_machine_like(semantic_type)),
                labels=labels,
                parameter_facts=self._build_parameter_facts(record),
                attributes=attributes,
            )

            nodes.append(node)

        return nodes

    def _build_parameter_facts(self, record: Dict[str, Any]) -> List[IRParameterFact]:
        facts: List[IRParameterFact] = []

        locked = _as_bool(record.get("locked"), False)
        source_note = _as_text(record.get("source_note"))

        for field_name, parameter_name, unit in PARAMETER_FIELD_MAPPING:
            value = _as_float(record.get(field_name))

            if value is None:
                continue

            facts.append(
                IRParameterFact(
                    name=parameter_name,
                    value=value,
                    unit=unit,
                    locked=locked,
                    source_ref=self.source_refs["resources"],
                    extra={
                        "source_column": field_name,
                        "source_note": source_note,
                    },
                )
            )

        return facts

    def _default_machine_like(self, semantic_type: str) -> bool:
        return semantic_type in {"Operation", "Assembly", "Conveyor"}

    # ------------------------------------------------------------------
    # Parallel groups
    # ------------------------------------------------------------------
    def _build_parallel_groups(self) -> List[IRParallelGroup]:
        grouped: Dict[str, Dict[str, Any]] = {}

        for record in self.parallel_groups:
            group_id = _as_text(record.get("group_id"))
            member_id = _as_text(record.get("member_id"))

            if not group_id or not member_id:
                continue

            item = grouped.setdefault(
                group_id,
                {
                    "members": [],
                    "stage_scope": _as_text(record.get("stage_scope"), "whole_stage"),
                    "capability_profile": _as_text(record.get("capability_profile"), "ParallelStageProfile"),
                    "must_apply_to_all_members": _as_bool(record.get("must_apply_to_all_members"), False),
                    "notes": [],
                },
            )

            item["members"].append(member_id)

            note = _as_text(record.get("note"))
            if note:
                item["notes"].append(note)

        groups: List[IRParallelGroup] = []

        for group_id, item in sorted(grouped.items()):
            members = sorted(set(item["members"]))

            groups.append(
                IRParallelGroup(
                    group_id=group_id,
                    members=members,
                    stage_scope=item["stage_scope"],
                    capability_profile=item["capability_profile"] or "ParallelStageProfile",
                    attributes={
                        "node_category": "ParallelGroup",
                        "source_sheet": "parallel_groups",
                        "must_apply_to_all_members": bool(item["must_apply_to_all_members"]),
                        "notes": sorted(set(item["notes"])),
                    },
                )
            )

        return groups

    def _build_parallel_group_node(self, group: IRParallelGroup) -> IRNode:
        return IRNode(
            node_id=group.group_id,
            semantic_type="ParallelGroup",
            capability_profile=group.capability_profile,
            is_machine_like=False,
            parameter_facts=[
                IRParameterFact(
                    name="number_of_parallel_units",
                    value=float(len(group.members)),
                    unit="count",
                    locked=False,
                    source_ref=self.source_refs["parallel_groups"],
                    extra={
                        "members": list(group.members),
                    },
                )
            ],
            attributes={
                "node_category": "ParallelGroup",
                "source_sheet": "parallel_groups",
                **dict(group.attributes),
            },
        )

    # ------------------------------------------------------------------
    # Edges
    # ------------------------------------------------------------------
    def _build_flow_edges(self) -> List[IREdge]:
        edges: List[IREdge] = []

        for record in self.flow_edges:
            src = _as_text(record.get("src"))
            dst = _as_text(record.get("dst"))
            relation_raw = _as_text(record.get("relation"), "feeds_into")

            if not src or not dst:
                continue

            attributes = self._edge_attributes(record)
            attributes["source_sheet"] = "flow_edges"

            if relation_raw == "defect_scrap":
                edges.append(
                    IREdge(
                        src=src,
                        dst=dst,
                        relation="custom",
                        attributes={
                            **attributes,
                            "kind": "defect_scrap",
                            "original_relation": relation_raw,
                        },
                    )
                )

            elif relation_raw == "fulfills_into":
                edges.append(
                    IREdge(
                        src=src,
                        dst=dst,
                        relation="feeds_into",
                        attributes={
                            **attributes,
                            "original_relation": relation_raw,
                        },
                    )
                )

            elif relation_raw in VALID_IR_RELATIONS:
                edges.append(
                    IREdge(
                        src=src,
                        dst=dst,
                        relation=relation_raw,
                        attributes=attributes,
                    )
                )

            else:
                edges.append(
                    IREdge(
                        src=src,
                        dst=dst,
                        relation="custom",
                        attributes={
                            **attributes,
                            "kind": relation_raw,
                            "original_relation": relation_raw,
                        },
                    )
                )

        return edges

    def _build_demand_edges(self) -> List[IREdge]:
        edges: List[IREdge] = []

        for record in self.demand_policies:
            demand_node_id = _as_text(record.get("demand_node_id"))
            fulfilled_from_node_id = _as_text(record.get("fulfilled_from_node_id"))

            if not demand_node_id or not fulfilled_from_node_id:
                continue

            edges.append(
                IREdge(
                    src=demand_node_id,
                    dst=fulfilled_from_node_id,
                    relation="fulfilled_from",
                    attributes={
                        "source_sheet": "demand_policies",
                        "policy_id": _as_text(record.get("policy_id")),
                    },
                )
            )

        return edges

    def _build_defect_edges(self) -> List[IREdge]:
        edges: List[IREdge] = []

        for record in self.defect_rules:
            source_node = _as_text(record.get("source_node"))
            defect_sink = _as_text(record.get("defect_sink"))

            if not source_node or not defect_sink:
                continue

            defect_rate = _as_float(record.get("defect_rate"))
            action = _as_text(record.get("action"))
            note = _as_text(record.get("note"))

            attributes: Dict[str, Any] = {
                "source_sheet": "defect_rules",
                "kind": "defect_scrap",
                "rule_id": _as_text(record.get("rule_id")),
            }

            if defect_rate is not None:
                attributes["defect_rate"] = defect_rate

            if action:
                attributes["action"] = action

            if note:
                attributes["note"] = note

            edges.append(
                IREdge(
                    src=source_node,
                    dst=defect_sink,
                    relation="custom",
                    attributes=attributes,
                )
            )

        return edges

    def _edge_attributes(self, record: Dict[str, Any]) -> Dict[str, Any]:
        attributes: Dict[str, Any] = {}

        condition = _as_text(record.get("condition"))
        probability = _as_float(record.get("probability"))
        note = _as_text(record.get("note"))

        if condition:
            attributes["condition"] = condition

        if probability is not None:
            attributes["probability"] = probability

        if note:
            attributes["note"] = note

        return attributes

    def _deduplicate_edges(self, ir: ScenarioIR) -> None:
        seen = set()
        unique_edges: List[IREdge] = []

        for edge in ir.edges:
            identity = _edge_identity(edge)

            if identity in seen:
                continue

            seen.add(identity)
            unique_edges.append(edge)

        ir.edges = unique_edges

    # ------------------------------------------------------------------
    # Timetables
    # ------------------------------------------------------------------
    def _build_timetables(self, ir: ScenarioIR) -> List[IRTimetable]:
        grouped: Dict[str, List[Dict[str, Any]]] = {}

        for record in self.production_calendar:
            calendar_id = _as_text(record.get("calendar_id"), "Timetable1")
            grouped.setdefault(calendar_id, []).append(record)

        timetables: List[IRTimetable] = []

        default_applies_to = _all_production_resource_ids(ir)

        for calendar_id, records in sorted(grouped.items()):
            entries: List[IRTimetableEntry] = []
            applies_to_set = set()

            for record in records:
                day_text = _as_text(record.get("day_of_week"))
                start_value = _clean_scalar(record.get("start_time"))
                end_value = _clean_scalar(record.get("end_time"))

                # Skip blank, note-only, or incomplete rows in the calendar sheet.
                # A valid calendar row must define day, start_time, and end_time.
                if not day_text and start_value is None and end_value is None:
                    continue

                if not day_text or start_value is None or end_value is None:
                    raise ValueError(
                        "Invalid production calendar row. Each active row must define "
                        f"day, start_time, and end_time. Row data: {record}"
                    )

                day = _normalize_day(day_text)
                start_minute = _hhmm_to_minute(start_value)
                end_minute = _hhmm_to_minute(end_value)
                is_open_window = _as_bool(record.get("is_open_window"), True)

                entries.append(
                    IRTimetableEntry(
                        day_of_week=day,
                        start_minute=start_minute,
                        end_minute=end_minute,
                        is_open_window=is_open_window,
                    )
                )

                applies_to_values = _split_list(record.get("applies_to"))
                if not applies_to_values or "ALL" in applies_to_values:
                    applies_to_set.update(default_applies_to)
                else:
                    applies_to_set.update(applies_to_values)

            entries.sort(key=lambda x: (_day_order(x.day_of_week), x.start_minute, x.end_minute))

            timetables.append(
                IRTimetable(
                    timetable_id=calendar_id,
                    entries=entries,
                    applies_to=sorted(applies_to_set),
                    calendar_name=_as_text(records[0].get("calendar_name"), calendar_id),
                    attributes={
                        "source_sheet": "production_calendar",
                    },
                )
            )

        return timetables

    # ------------------------------------------------------------------
    # Demand policies
    # ------------------------------------------------------------------
    def _build_demand_policies(self) -> List[IRDemandPolicy]:
        policies: List[IRDemandPolicy] = []
        variant_demands_by_policy = self._variant_demands_by_policy()

        for record in self.demand_policies:
            policy_id = _as_text(record.get("policy_id"), "DemandPolicy1")
            demand_node_id = _as_text(record.get("demand_node_id"))
            fulfilled_from_node_id = _as_text(record.get("fulfilled_from_node_id"))

            if not demand_node_id or not fulfilled_from_node_id:
                raise ValueError(
                    f"Demand policy '{policy_id}' must define demand_node_id and fulfilled_from_node_id."
                )

            attributes = {
                "source_sheet": "demand_policies",
                "variant_demands": variant_demands_by_policy.get(policy_id, []),
            }

            policies.append(
                IRDemandPolicy(
                    policy_id=policy_id,
                    demand_node_id=demand_node_id,
                    fulfilled_from_node_id=fulfilled_from_node_id,
                    frequency=_as_text(record.get("frequency"), "weekly"),
                    variation_min_factor=float(_as_float(record.get("variation_min_factor"), 1.0)),
                    variation_max_factor=float(_as_float(record.get("variation_max_factor"), 1.0)),
                    backlog_allowed=_as_bool(record.get("backlog_allowed"), False),
                    must_eventually_fulfill=_as_bool(record.get("must_eventually_fulfill"), False),
                    attributes=attributes,
                )
            )

        return policies

    def _variant_demands_by_policy(self) -> Dict[str, List[Dict[str, Any]]]:
        out: Dict[str, List[Dict[str, Any]]] = {}

        for record in self.demand_variants:
            policy_id = _as_text(record.get("policy_id"), "DemandPolicy1")
            variant = _as_text(record.get("variant"))
            average_weekly_demand = _as_float(record.get("average_weekly_demand"))

            if not variant:
                continue

            item: Dict[str, Any] = {
                "variant": variant,
            }

            if average_weekly_demand is not None:
                item["average_weekly_demand"] = average_weekly_demand

            for optional_key in ["width_m", "length_m", "note"]:
                value = _clean_scalar(record.get(optional_key))
                if value is not None:
                    item[optional_key] = value

            out.setdefault(policy_id, []).append(item)

        return out


# ---------------------------------------------------------------------
# Day helpers
# ---------------------------------------------------------------------

def _normalize_day(value: str) -> str:
    key = value.strip().lower()

    mapping = {
        "mon": "Mon",
        "monday": "Mon",
        "tue": "Tue",
        "tuesday": "Tue",
        "wed": "Wed",
        "wednesday": "Wed",
        "thu": "Thu",
        "thursday": "Thu",
        "fri": "Fri",
        "friday": "Fri",
        "sat": "Sat",
        "saturday": "Sat",
        "sun": "Sun",
        "sunday": "Sun",
    }

    if key not in mapping:
        raise ValueError(f"Unsupported production calendar day: {value}")

    return mapping[key]


def _day_order(day: str) -> int:
    return {
        "Mon": 0,
        "Tue": 1,
        "Wed": 2,
        "Thu": 3,
        "Fri": 4,
        "Sat": 5,
        "Sun": 6,
    }.get(day, 99)


# ---------------------------------------------------------------------
# Public function for pipeline_loader
# ---------------------------------------------------------------------

def extract_parameter_ir(scenario: Dict[str, Any]) -> ScenarioIR:
    return ParameterIRExtractor(scenario).extract()