from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from openpyxl import load_workbook

from kg.hybrid_line_loader import load_hybrid_line_inputs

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


class HybridLineIRExtractor:
    def __init__(self, scenario: Dict[str, Any]) -> None:
        self.scenario = scenario
        self.project_root = Path(__file__).resolve().parents[2]

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def extract(self) -> ScenarioIR:
        scenario_id = self.scenario["scenario_id"]

        ir = ScenarioIR(
            scenario_id=scenario_id,
            business_notes=list(self.scenario.get("builder_notes", [])),
            metadata={
                "input_mode": self.scenario.get("input_mode", ""),
                "extractor": "HybridLineIRExtractor",
            },
        )

        loaded = load_hybrid_line_inputs(self.scenario)
        source_summary = loaded["source_summary"]

        ir.metadata["source_summary"] = dict(source_summary)

        source_refs = self._build_source_refs(source_summary)
        for ref in source_refs.values():
            ir.add_source_ref(ref)

        line_data_path_str = source_summary.get("line_data_path", "")
        if not line_data_path_str:
            raise FileNotFoundError("load_hybrid_line_inputs() did not provide line_data_path in source_summary")
        line_data_path = Path(line_data_path_str).resolve()

        press_eventlog_path_str = source_summary.get("press_eventlog_path", "")
        press_eventlog_path = Path(press_eventlog_path_str).resolve() if press_eventlog_path_str else None

        machine_metrics = self._read_machine_metrics(line_data_path)
        conveyor_specs = self._read_conveyor_specs(line_data_path)

        eventlog_override_cfg = self._get_eventlog_override_config()
        if press_eventlog_path is not None and eventlog_override_cfg is not None:
            press_stats = self._read_press_stats(press_eventlog_path)
            targets = eventlog_override_cfg.get("targets", [])
            for target in targets:
                machine_metrics[target] = {
                    "type": eventlog_override_cfg.get("semantic_type", "Operation"),
                    "process_time": press_stats["mean_working_s"],
                    "availability": press_stats["availability_pct"],
                    "mttr": press_stats["mttr_s"],
                    "working_power": eventlog_override_cfg.get("working_power", 1.0),
                    "waiting_power": eventlog_override_cfg.get("waiting_power", 1.0),
                    "transition_consumption": eventlog_override_cfg.get("transition_consumption", 0.0),
                    "source_key": "press_eventlog",
                }

        # --------------------------------------------------------------
        # Core nodes from config (sources / sinks / special stores)
        # --------------------------------------------------------------
        for node in self._build_core_nodes(source_refs):
            ir.add_node(node)

        # --------------------------------------------------------------
        # Buffer nodes
        # --------------------------------------------------------------
        for node in self._build_buffer_nodes(source_refs):
            ir.add_node(node)
        
        # --------------------------------------------------------------
        # Non-machine transport nodes
        # --------------------------------------------------------------
        for node in self._build_transport_nodes(conveyor_specs, source_refs):
            ir.add_node(node)

        # --------------------------------------------------------------
        # Machine / station nodes from metrics + semantic inference
        # --------------------------------------------------------------
        for node in self._build_station_nodes(machine_metrics, conveyor_specs, source_refs):
            ir.add_node(node)

        # --------------------------------------------------------------
        # Parallel groups
        # --------------------------------------------------------------
        for group in self._build_parallel_groups():
            ir.add_parallel_group(group)

            if ir.get_node(group.group_id) is None:
                ir.add_node(
                    IRNode(
                        node_id=group.group_id,
                        semantic_type="ParallelGroup",
                        capability_profile=group.capability_profile,
                        is_machine_like=False,
                        attributes={
                            "node_category": "ParallelGroup",
                            **group.attributes,
                        },
                        parameter_facts=[
                            IRParameterFact(
                                name="number_of_parallel_units",
                                value=float(len(group.members)),
                                unit="count",
                                locked=False,
                                source_ref=source_refs.get("cpd_info"),
                            )
                        ],
                    )
                )

            for member in group.members:
                ir.add_edge(
                    IREdge(
                        src=member,
                        dst=group.group_id,
                        relation="member_of_parallel_group",
                        attributes={},
                    )
                )

        # --------------------------------------------------------------
        # Flow edges
        # --------------------------------------------------------------
        for edge in self._build_main_flow_edges():
            ir.add_edge(edge)

        for edge in self._build_side_input_edges():
            ir.add_edge(edge)

        for edge in self._build_custom_edges():
            ir.add_edge(edge)

        # --------------------------------------------------------------
        # Timetables
        # --------------------------------------------------------------
        for timetable in self._build_timetables(ir):
            ir.add_timetable(timetable)

        # --------------------------------------------------------------
        # Demand policies
        # --------------------------------------------------------------
        for policy in self._build_demand_policies():
            ir.add_demand_policy(policy)

        self._apply_semantic_overrides(ir)
        ir.validate()
        return ir


    # ------------------------------------------------------------------
    # semantic_overrides
    # ------------------------------------------------------------------
    def _apply_semantic_overrides(self, ir: ScenarioIR) -> None:
        """
        Apply scenario-level semantic overrides to already extracted nodes.

        Expected config shape:
        "semantic_overrides": {
            "OP40": {
                "semantic_type": "Assembly",
                "capability_profile": "AssemblyProfile",
                "energy_model": "AssemblyBEnergyModel",
                "is_machine_like": true,
                "labels": ["Assembly"],
                "attributes": {"node_category": "Assembly"},
                "enforcement": "hard",
                "reason": "OP40 joins one main part and one carbon-fiber stripe."
            }
        }

        Rules:
        - Overrides only apply to existing nodes.
        - For enforcement == "hard", missing targets raise errors.
        - For enforcement == "soft", missing targets are skipped.
        """
        overrides = self.scenario.get("semantic_overrides", {})
        if not overrides:
            return

        if not isinstance(overrides, dict):
            raise TypeError(
                f"Scenario '{self.scenario.get('scenario_id', '<unknown>')}' field "
                f"'semantic_overrides' must be a dict."
            )

        for node_id, spec in overrides.items():
            if not isinstance(spec, dict):
                raise TypeError(
                    f"semantic_overrides['{node_id}'] must be a dict."
                )

            enforcement = str(spec.get("enforcement", "hard")).strip().lower()
            if enforcement not in {"hard", "soft"}:
                raise ValueError(
                    f"semantic_overrides['{node_id}'].enforcement must be 'hard' or 'soft'."
                )

            node = ir.get_node(node_id)

            if node is None:
                if enforcement == "hard":
                    raise ValueError(
                        f"semantic override target '{node_id}' does not exist in ScenarioIR."
                    )
                continue

            # -----------------------------
            # semantic_type
            # -----------------------------
            if "semantic_type" in spec:
                expected = str(spec["semantic_type"]).strip()
                current = str(node.semantic_type).strip() if node.semantic_type is not None else ""

                if enforcement == "hard" and current and current != expected:
                    raise ValueError(
                        f"Hard semantic override conflict for node '{node_id}': "
                        f"extracted semantic_type='{current}' but override requires '{expected}'."
                    )

                node.semantic_type = expected

            # -----------------------------
            # capability_profile
            # -----------------------------
            if "capability_profile" in spec:
                value = spec["capability_profile"]
                node.capability_profile = str(value).strip() if value is not None else None

            # -----------------------------
            # energy_model
            # -----------------------------
            if "energy_model" in spec:
                value = spec["energy_model"]
                node.energy_model = str(value).strip() if value is not None else None

            # -----------------------------
            # is_machine_like
            # -----------------------------
            if "is_machine_like" in spec:
                node.is_machine_like = bool(spec["is_machine_like"])

            # -----------------------------
            # labels
            # -----------------------------
            if "labels" in spec:
                labels = spec.get("labels", [])
                if not isinstance(labels, list):
                    raise TypeError(
                        f"semantic_overrides['{node_id}'].labels must be a list."
                    )

                merged_labels = list(node.labels or [])
                for label in labels:
                    label_str = str(label).strip()
                    if label_str and label_str not in merged_labels:
                        merged_labels.append(label_str)
                node.labels = merged_labels

            # -----------------------------
            # attributes
            # -----------------------------
            if "attributes" in spec:
                attrs = spec.get("attributes", {})
                if not isinstance(attrs, dict):
                    raise TypeError(
                        f"semantic_overrides['{node_id}'].attributes must be a dict."
                    )

                merged_attrs = dict(node.attributes or {})
                merged_attrs.update(attrs)
                node.attributes = merged_attrs

    # ------------------------------------------------------------------
    # Source refs
    # ------------------------------------------------------------------
    def _build_source_refs(self, source_summary: Dict[str, Any]) -> Dict[str, IRSourceRef]:
        refs: Dict[str, IRSourceRef] = {}

        # 这两个路径不要再自己猜配置字段，直接复用 hybrid_line_loader 的解析结果
        line_data_path_str = str(source_summary.get("line_data_path", "")).strip()
        press_eventlog_path_str = str(source_summary.get("press_eventlog_path", "")).strip()

        buffers_info_path = self._resolve_optional_path(
            [("builder_inputs", "buffers_info_path")]
        )
        defect_info_path = self._resolve_optional_path(
            [("builder_inputs", "defect_info_path")]
        )
        cpd_info_path = self._resolve_optional_path(
            [("builder_inputs", "cpd_info_path")]
        )

        refs["line_data"] = IRSourceRef(
            source_id="line_data",
            source_type="spreadsheet",
            source_path=line_data_path_str,
        )

        if press_eventlog_path_str:
            refs["press_eventlog"] = IRSourceRef(
                source_id="press_eventlog",
                source_type="eventlog",
                source_path=press_eventlog_path_str,
            )

        if buffers_info_path is not None:
            refs["buffers_info"] = IRSourceRef(
                source_id="buffers_info",
                source_type="business_logic_text",
                source_path=str(buffers_info_path),
            )

        if defect_info_path is not None:
            refs["defect_info"] = IRSourceRef(
                source_id="defect_info",
                source_type="business_logic_text",
                source_path=str(defect_info_path),
            )

        if cpd_info_path is not None:
            refs["cpd_info"] = IRSourceRef(
                source_id="cpd_info",
                source_type="business_logic_text",
                source_path=str(cpd_info_path),
            )

        return refs

    # ------------------------------------------------------------------
    # Core nodes
    # ------------------------------------------------------------------
    def _build_core_nodes(self, source_refs: Dict[str, IRSourceRef]) -> List[IRNode]:
        nodes: List[IRNode] = []

        core_nodes_cfg = self.scenario.get("core_nodes")
        if core_nodes_cfg:
            for item in core_nodes_cfg:
                parameter_facts = []

                for pf in item.get("parameter_facts", []):
                    source_ref_name = pf.get("source_ref")

                    parameter_facts.append(
                        IRParameterFact(
                            name=pf["name"],
                            value=float(pf["value"]),
                            unit=pf.get("unit", ""),
                            locked=bool(pf.get("locked", False)),
                            source_ref=source_refs.get(source_ref_name) if source_ref_name else None,
                        )
                    )

                nodes.append(
                    IRNode(
                        node_id=item["node_id"],
                        semantic_type=item["semantic_type"],
                        capability_profile=item.get("capability_profile"),
                        energy_model=item.get("energy_model"),
                        is_machine_like=item.get("is_machine_like"),
                        labels=list(item.get("labels", [])),
                        parameter_facts=parameter_facts,
                        attributes=dict(item.get("attributes", {})),
                    )
                )
            return nodes

        # ---- CFS-compatible fallback ----
        default_nodes = [
            ("SourceParts", "Source", None, False, {"node_category": "Source"}),
            ("SourceCarbonFiberStripes", "Source", None, False, {"node_category": "Source"}),
            ("SinkParts", "Sink", None, False, {"node_category": "Sink"}),
            ("SinkDefects", "Sink", None, False, {"node_category": "Sink"}),
            ("StoreFGI", "FinishedGoodsInventory", "FGIStoreProfile", False, {"node_category": "Store"}),
            ("Demand1", "DemandNode", "DemandFulfillmentProfile", False, {"node_category": "Demand"}),
        ]

        for node_id, semantic_type, profile, is_machine_like, attrs in default_nodes:
            nodes.append(
                IRNode(
                    node_id=node_id,
                    semantic_type=semantic_type,
                    capability_profile=profile,
                    is_machine_like=is_machine_like,
                    attributes=attrs,
                )
            )

        return nodes

    # ------------------------------------------------------------------
    # Buffer nodes
    # ------------------------------------------------------------------
    def _build_buffer_nodes(self, source_refs: Dict[str, IRSourceRef]) -> List[IRNode]:
        nodes: List[IRNode] = []

        buffer_specs = self.scenario.get("buffer_specs")
        if buffer_specs is None:
            buffer_specs = self._default_cfs_buffer_specs()

        for node_id, spec in buffer_specs.items():
            parameter_facts = [
                IRParameterFact(
                    name="capacity",
                    value=float(spec["capacity"]),
                    unit="parts",
                    locked=bool(spec.get("capacity_locked", False)),
                    source_ref=source_refs.get("buffers_info"),
                )
            ]

            if "process_time" in spec:
                parameter_facts.append(
                    IRParameterFact(
                        name="process_time",
                        value=float(spec["process_time"]),
                        unit="s",
                        locked=bool(spec.get("process_time_locked", False)),
                        source_ref=source_refs.get("buffers_info"),
                    )
                )

            nodes.append(
                IRNode(
                    node_id=node_id,
                    semantic_type="Buffer",
                    capability_profile=spec.get("capability_profile", "FiniteBufferProfile"),
                    is_machine_like=False,
                    parameter_facts=parameter_facts,
                    attributes={
                        "node_category": "Buffer",
                        **dict(spec.get("attributes", {})),
                    },
                )
            )

        return nodes

    # ------------------------------------------------------------------
    # Transport nodes
    # ------------------------------------------------------------------

    def _build_transport_nodes(
        self,
        conveyor_specs: Dict[str, Dict[str, float]],
        source_refs: Dict[str, IRSourceRef],
    ) -> List[IRNode]:
        nodes: List[IRNode] = []

        transport_nodes_cfg = self.scenario.get("transport_nodes")
        if transport_nodes_cfg:
            for item in transport_nodes_cfg:
                node_id = item["node_id"]
                parameter_facts: List[IRParameterFact] = []

                if "speed" in item:
                    parameter_facts.append(
                        IRParameterFact(
                            name="speed",
                            value=float(item["speed"]),
                            unit="m/s",
                            locked=bool(item.get("speed_locked", False)),
                            source_ref=source_refs.get("line_data"),
                        )
                    )

                if "length" in item:
                    parameter_facts.append(
                        IRParameterFact(
                            name="length",
                            value=float(item["length"]),
                            unit="m",
                            locked=bool(item.get("length_locked", False)),
                            source_ref=source_refs.get("line_data"),
                        )
                    )

                nodes.append(
                    IRNode(
                        node_id=node_id,
                        semantic_type="Conveyor",
                        capability_profile=item.get("capability_profile", "PassiveTransportProfile"),
                        energy_model=item.get("energy_model", "NegligibleEnergyModel"),
                        is_machine_like=bool(item.get("is_machine_like", False)),
                        parameter_facts=parameter_facts,
                        attributes={
                            "node_category": "Conveyor",
                            **dict(item.get("attributes", {})),
                        },
                    )
                )
            return nodes

        # ---- CFS-compatible fallback ----
        if self.scenario["scenario_id"] == "cfs_line":
            c1_spec = conveyor_specs.get("C1", {"speed": 0.1, "length": 15.0})

            nodes.append(
                IRNode(
                    node_id="C1",
                    semantic_type="Conveyor",
                    capability_profile="PassiveTransportProfile",
                    energy_model="NegligibleEnergyModel",
                    is_machine_like=False,
                    parameter_facts=[
                        IRParameterFact(
                            name="speed",
                            value=float(c1_spec.get("speed", 0.1)),
                            unit="m/s",
                            locked=False,
                            source_ref=source_refs.get("line_data"),
                        ),
                        IRParameterFact(
                            name="length",
                            value=float(c1_spec.get("length", 15.0)),
                            unit="m",
                            locked=False,
                            source_ref=source_refs.get("line_data"),
                        ),
                    ],
                    attributes={
                        "node_category": "Conveyor",
                        "transport_role": "passive_transport_link",
                    },
                )
            )

        return nodes

    # ------------------------------------------------------------------
    # Station nodes
    # ------------------------------------------------------------------
    def _build_station_nodes(
        self,
        machine_metrics: Dict[str, Dict[str, Any]],
        conveyor_specs: Dict[str, Dict[str, float]],
        source_refs: Dict[str, IRSourceRef],
    ) -> List[IRNode]:
        nodes: List[IRNode] = []

        semantic_overrides = self.scenario.get("semantic_overrides", {})

        for node_id, metrics in sorted(machine_metrics.items()):
            override = semantic_overrides.get(node_id, {})

            semantic_type = override.get("semantic_type") or self._infer_semantic_type(
                node_id=node_id,
                raw_type=metrics.get("type", ""),
            )

            capability_profile = override.get("capability_profile") or self._infer_capability_profile(
                node_id=node_id,
                semantic_type=semantic_type,
            )

            energy_model = override.get("energy_model") or self._infer_energy_model(
                node_id=node_id,
                semantic_type=semantic_type,
            )

            is_machine_like = (
                override["is_machine_like"]
                if "is_machine_like" in override
                else self._infer_machine_like(
                    node_id=node_id,
                    semantic_type=semantic_type,
                )
            )

            attrs = {
                "node_category": semantic_type,
                "raw_type": metrics.get("type", ""),
                **dict(override.get("attributes", {})),
            }

            parameter_facts: List[IRParameterFact] = []

            source_ref = (
                source_refs.get("press_eventlog")
                if metrics.get("source_key") == "press_eventlog"
                else source_refs.get("line_data")
            )

            if semantic_type in {"Operation", "Assembly"}:
                parameter_facts.extend(
                    self._build_standard_machine_parameter_facts(
                        metrics=metrics,
                        source_ref=source_ref,
                    )
                )

            elif semantic_type == "Conveyor":
                parameter_facts.extend(
                    self._build_conveyor_parameter_facts(
                        node_id=node_id,
                        metrics=metrics,
                        conveyor_specs=conveyor_specs.get(node_id, {}),
                        source_ref_line=source_refs.get("line_data"),
                        source_ref_metrics=source_ref,
                    )
                )

            else:
                parameter_facts.extend(
                    self._build_standard_machine_parameter_facts(
                        metrics=metrics,
                        source_ref=source_ref,
                    )
                )

            nodes.append(
                IRNode(
                    node_id=node_id,
                    semantic_type=semantic_type,
                    capability_profile=capability_profile,
                    energy_model=energy_model,
                    is_machine_like=is_machine_like,
                    parameter_facts=parameter_facts,
                    attributes=attrs,
                )
            )

        return nodes

    def _build_standard_machine_parameter_facts(
        self,
        metrics: Dict[str, Any],
        source_ref: Optional[IRSourceRef],
    ) -> List[IRParameterFact]:
        process_locked = metrics.get("source_key") == "press_eventlog"

        return [
            IRParameterFact(
                name="process_time",
                value=float(metrics["process_time"]),
                unit="s",
                locked=process_locked,
                source_ref=source_ref,
            ),
            IRParameterFact(
                name="availability",
                value=float(metrics["availability"]),
                unit="%",
                locked=False,
                source_ref=source_ref,
            ),
            IRParameterFact(
                name="mttr",
                value=float(metrics["mttr"]),
                unit="s",
                locked=False,
                source_ref=source_ref,
            ),
            IRParameterFact(
                name="working_power",
                value=float(metrics["working_power"]),
                unit="kW",
                locked=False,
                source_ref=source_ref,
            ),
            IRParameterFact(
                name="waiting_power",
                value=float(metrics["waiting_power"]),
                unit="kW",
                locked=False,
                source_ref=source_ref,
            ),
        ]

    def _build_conveyor_parameter_facts(
        self,
        node_id: str,
        metrics: Dict[str, Any],
        conveyor_specs: Dict[str, float],
        source_ref_line: Optional[IRSourceRef],
        source_ref_metrics: Optional[IRSourceRef],
    ) -> List[IRParameterFact]:
        facts: List[IRParameterFact] = []

        if "speed" in conveyor_specs:
            facts.append(
                IRParameterFact(
                    name="speed",
                    value=float(conveyor_specs["speed"]),
                    unit="m/s",
                    locked=False,
                    source_ref=source_ref_line,
                )
            )

        if "length" in conveyor_specs:
            facts.append(
                IRParameterFact(
                    name="length",
                    value=float(conveyor_specs["length"]),
                    unit="m",
                    locked=False,
                    source_ref=source_ref_line,
                )
            )

        facts.append(
            IRParameterFact(
                name="availability",
                value=float(metrics["availability"]),
                unit="%",
                locked=False,
                source_ref=source_ref_metrics,
            )
        )
        facts.append(
            IRParameterFact(
                name="mttr",
                value=float(metrics["mttr"]),
                unit="s",
                locked=False,
                source_ref=source_ref_metrics,
            )
        )

        if float(metrics.get("working_power", 0.0)):
            facts.append(
                IRParameterFact(
                    name="working_power",
                    value=float(metrics["working_power"]),
                    unit="kW",
                    locked=False,
                    source_ref=source_ref_metrics,
                )
            )

        if float(metrics.get("waiting_power", 0.0)):
            facts.append(
                IRParameterFact(
                    name="waiting_power",
                    value=float(metrics["waiting_power"]),
                    unit="kW",
                    locked=False,
                    source_ref=source_ref_metrics,
                )
            )

        if float(metrics.get("transition_consumption", 0.0)):
            facts.append(
                IRParameterFact(
                    name="transition_consumption",
                    value=float(metrics["transition_consumption"]),
                    unit="kW",
                    locked=False,
                    source_ref=source_ref_metrics,
                )
            )

        return facts

    # ------------------------------------------------------------------
    # Parallel groups
    # ------------------------------------------------------------------
    def _build_parallel_groups(self) -> List[IRParallelGroup]:
        groups_cfg = self.scenario.get("parallel_groups")
        groups: List[IRParallelGroup] = []

        if groups_cfg:
            for group_id, payload in groups_cfg.items():
                groups.append(
                    IRParallelGroup(
                        group_id=group_id,
                        members=list(payload["members"]),
                        stage_scope=payload.get("stage_scope", "whole_stage"),
                        capability_profile=payload.get("capability_profile", "ParallelStageProfile"),
                        attributes=dict(payload.get("attributes", {})),
                    )
                )
            return groups

        # ---- CFS-compatible fallback ----
        if self.scenario["scenario_id"] == "cfs_line":
            groups.append(
                IRParallelGroup(
                    group_id="PG70",
                    members=["OP70_1", "OP70_2", "OP70_3"],
                    stage_scope="whole_stage",
                    capability_profile="ParallelStageProfile",
                    attributes={"node_category": "ParallelGroup"},
                )
            )

        return groups

    # ------------------------------------------------------------------
    # Edges
    # ------------------------------------------------------------------
    def _build_main_flow_edges(self) -> List[IREdge]:
        flow_edges_cfg = self.scenario.get("flow_edges")
        if flow_edges_cfg:
            return [IREdge(src=src, dst=dst, relation="feeds_into") for src, dst in flow_edges_cfg]

        if self.scenario["scenario_id"] == "cfs_line":
            return [
                IREdge("SourceParts", "OP10", "feeds_into"),
                IREdge("OP10", "C1", "feeds_into"),
                IREdge("C1", "OP20", "feeds_into"),
                IREdge("OP20", "B1", "feeds_into"),
                IREdge("B1", "OP30", "feeds_into"),
                IREdge("OP30", "B2", "feeds_into"),
                IREdge("B2", "OP40", "feeds_into"),
                IREdge("OP40", "B3", "feeds_into"),
                IREdge("B3", "OP50", "feeds_into"),
                IREdge("OP50", "B4", "feeds_into"),
                IREdge("B4", "OP60", "feeds_into"),
                IREdge("OP60", "B5", "feeds_into"),
                IREdge("B5", "PG70", "feeds_into"),
                IREdge("PG70", "B6", "feeds_into"),
                IREdge("B6", "OP80", "feeds_into"),
                IREdge("OP80", "B7", "feeds_into"),
                IREdge("B7", "OP90", "feeds_into"),
                IREdge("OP90", "B8", "feeds_into"),
                IREdge("B8", "OP100", "feeds_into"),
                IREdge("OP100", "OP110", "feeds_into"),
                IREdge("OP110", "OP120", "feeds_into"),
                IREdge("OP120", "OP130", "feeds_into"),
                IREdge("OP130", "StoreFGI", "feeds_into"),
                IREdge("StoreFGI", "SinkParts", "feeds_into"),
            ]

        return []

    def _build_side_input_edges(self) -> List[IREdge]:
        edges_cfg = self.scenario.get("side_input_edges")
        if edges_cfg:
            return [IREdge(src=src, dst=dst, relation="side_input") for src, dst in edges_cfg]

        if self.scenario["scenario_id"] == "cfs_line":
            return [
                IREdge("SourceCarbonFiberStripes", "OP40", "side_input"),
            ]

        return []

    def _build_custom_edges(self) -> List[IREdge]:
        edges: List[IREdge] = []

        defect_edges_cfg = self.scenario.get("defect_edges")
        if defect_edges_cfg:
            for item in defect_edges_cfg:
                edges.append(
                    IREdge(
                        src=item["src"],
                        dst=item["dst"],
                        relation="custom",
                        attributes=dict(item.get("attributes", {})),
                    )
                )
            return edges

        if self.scenario["scenario_id"] == "cfs_line":
            edges.append(
                IREdge(
                    src="OP100",
                    dst="SinkDefects",
                    relation="custom",
                    attributes={"kind": "defect_scrap"},
                )
            )

        return edges

    # ------------------------------------------------------------------
    # Timetables
    # ------------------------------------------------------------------
    def _build_timetables(self, ir: ScenarioIR) -> List[IRTimetable]:
        calendars_cfg = self.scenario.get("production_calendar")
        if calendars_cfg is None and self.scenario["scenario_id"] == "cfs_line":
            calendars_cfg = {
                "mon_fri": [["00:00", "24:00"]],
                "sat": [["13:30", "23:00"]],
                "sun": [["12:30", "24:00"]],
            }

        if calendars_cfg is None:
            return []

        applies_to_cfg = self.scenario.get("timetable_applies_to")
        if applies_to_cfg is None:
            applies_to_cfg = [
                node.node_id
                for node in ir.nodes
                if node.semantic_type in {"Operation", "Assembly", "Conveyor"}
            ]

        entries = self._parse_production_calendar(calendars_cfg)

        return [
            IRTimetable(
                timetable_id=self.scenario.get("default_timetable_id", "Timetable1"),
                calendar_name=self.scenario.get("default_timetable_name", "DefaultProductionCalendar"),
                entries=entries,
                applies_to=list(applies_to_cfg),
            )
        ]

    def _parse_production_calendar(self, calendar_cfg: Dict[str, Any]) -> List[IRTimetableEntry]:
        entries: List[IRTimetableEntry] = []

        expanded = self._expand_calendar_keys(calendar_cfg)

        for day, windows in expanded.items():
            normalized_windows = windows
            if isinstance(normalized_windows, tuple):
                normalized_windows = [list(normalized_windows)]
            if isinstance(normalized_windows, list) and normalized_windows and isinstance(normalized_windows[0], str):
                normalized_windows = [normalized_windows]

            for window in normalized_windows:
                if len(window) != 2:
                    raise ValueError(f"Invalid production calendar window for {day}: {window}")

                start_minute = self._hhmm_to_minute(window[0])
                end_minute = self._hhmm_to_minute(window[1])

                entries.append(
                    IRTimetableEntry(
                        day_of_week=day,
                        start_minute=start_minute,
                        end_minute=end_minute,
                        is_open_window=True,
                    )
                )

        day_order = {"Mon": 0, "Tue": 1, "Wed": 2, "Thu": 3, "Fri": 4, "Sat": 5, "Sun": 6}
        entries.sort(key=lambda x: (day_order.get(x.day_of_week, 99), x.start_minute, x.end_minute))
        return entries

    def _expand_calendar_keys(self, calendar_cfg: Dict[str, Any]) -> Dict[str, Any]:
        out: Dict[str, Any] = {}

        for key, value in calendar_cfg.items():
            k = str(key).strip().lower()

            if k in {"mon", "monday"}:
                out["Mon"] = value
            elif k in {"tue", "tuesday"}:
                out["Tue"] = value
            elif k in {"wed", "wednesday"}:
                out["Wed"] = value
            elif k in {"thu", "thursday"}:
                out["Thu"] = value
            elif k in {"fri", "friday"}:
                out["Fri"] = value
            elif k in {"sat", "saturday"}:
                out["Sat"] = value
            elif k in {"sun", "sunday"}:
                out["Sun"] = value
            elif k in {"mon_fri", "weekdays"}:
                for day in ["Mon", "Tue", "Wed", "Thu", "Fri"]:
                    out[day] = value
            elif k in {"weekend", "sat_sun"}:
                out["Sat"] = value
                out["Sun"] = value
            elif k in {"all_days", "daily"}:
                for day in ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]:
                    out[day] = value
            else:
                raise ValueError(f"Unsupported production_calendar key: {key}")

        return out

    # ------------------------------------------------------------------
    # Demand policies
    # ------------------------------------------------------------------
    def _build_demand_policies(self) -> List[IRDemandPolicy]:
        cfg = self.scenario.get("demand_policy")

        if cfg is None and self.scenario["scenario_id"] == "cfs_line":
            cfg = {
                "policy_id": "DemandPolicy1",
                "demand_node_id": "Demand1",
                "fulfilled_from_node_id": "StoreFGI",
                "frequency": "weekly",
                "variation_min_factor": 0.95,
                "variation_max_factor": 1.05,
                "backlog_allowed": True,
                "must_eventually_fulfill": True,
            }

        if cfg is None:
            return []

        return [
            IRDemandPolicy(
                policy_id=cfg.get("policy_id", "DemandPolicy1"),
                demand_node_id=cfg["demand_node_id"],
                fulfilled_from_node_id=cfg["fulfilled_from_node_id"],
                frequency=cfg.get("frequency", "weekly"),
                variation_min_factor=float(cfg.get("variation_min_factor", 1.0)),
                variation_max_factor=float(cfg.get("variation_max_factor", 1.0)),
                backlog_allowed=bool(cfg.get("backlog_allowed", False)),
                must_eventually_fulfill=bool(cfg.get("must_eventually_fulfill", False)),
                attributes=dict(cfg.get("attributes", {})),
            )
        ]

    # ------------------------------------------------------------------
    # Inference helpers
    # ------------------------------------------------------------------
    def _infer_semantic_type(self, node_id: str, raw_type: str) -> str:
        raw = str(raw_type).strip().lower()

        if node_id == "OP40" or raw == "assembly":
            return "Assembly"

        if raw == "conveyor" or node_id in {"C1", "OP20", "OP120"}:
            return "Conveyor"

        return "Operation"

    def _infer_capability_profile(self, node_id: str, semantic_type: str) -> Optional[str]:
        if node_id == "C1":
            return "PassiveTransportProfile"
        if node_id == "OP20":
            return "WasherConveyorProfile"
        if node_id == "OP120":
            return "CuringConveyorProfile"
        if semantic_type == "Assembly":
            return "AssemblyProfile"
        if semantic_type == "Operation":
            return "StandardOperationProfile"
        if semantic_type == "Conveyor":
            return "PassiveTransportProfile"
        return None

    def _infer_energy_model(self, node_id: str, semantic_type: str) -> Optional[str]:
        if node_id == "C1":
            return "NegligibleEnergyModel"
        if node_id == "OP20":
            return "ExtendedConveyorBEnergyModel"
        if node_id == "OP120":
            return "ConveyorAEnergyModel"
        if semantic_type == "Assembly":
            return "AssemblyBEnergyModel"
        if semantic_type == "Operation":
            return "OperationBEnergyModel"
        return None

    def _infer_machine_like(self, node_id: str, semantic_type: str) -> bool:
        if node_id == "C1":
            return False
        if semantic_type in {"Operation", "Assembly", "Conveyor"}:
            return True
        return False

    # ------------------------------------------------------------------
    # Scenario config helpers
    # ------------------------------------------------------------------
    def _get_eventlog_override_config(self) -> Optional[Dict[str, Any]]:
        cfg = self.scenario.get("eventlog_override")
        if cfg is not None:
            return cfg

        if self.scenario["scenario_id"] == "cfs_line":
            return {
                "targets": ["OP70_1", "OP70_2", "OP70_3"],
                "semantic_type": "Operation",
                "working_power": 1.0,
                "waiting_power": 1.0,
                "transition_consumption": 0.0,
            }

        return None

    def _resolve_required_path(self, candidates: List[Any]) -> Path:
        path = self._resolve_optional_path(candidates)
        if path is None:
            raise FileNotFoundError(f"Cannot resolve required path from candidates: {candidates}")
        return path

    def _resolve_optional_path(self, candidates: List[Any]) -> Optional[Path]:
        for candidate in candidates:
            value = self._deep_get(candidate)
            if value:
                p = Path(str(value))
                if not p.is_absolute():
                    p = self.project_root / p
                return p.resolve()
        return None

    def _deep_get(self, key_spec: Any) -> Any:
        if isinstance(key_spec, str):
            return self.scenario.get(key_spec)

        if isinstance(key_spec, tuple):
            cur: Any = self.scenario
            for part in key_spec:
                if not isinstance(cur, dict) or part not in cur:
                    return None
                cur = cur[part]
            return cur

        return None

    # ------------------------------------------------------------------
    # Spreadsheet readers
    # ------------------------------------------------------------------
    def _read_machine_metrics(self, line_data_path: Path) -> Dict[str, Dict[str, Any]]:
        wb = load_workbook(line_data_path, data_only=True)
        ws = wb["CFSMachinePerformanceMetrics"]

        rows = list(ws.iter_rows(values_only=True))
        if not rows:
            raise ValueError("CFSMachinePerformanceMetrics sheet is empty.")

        out: Dict[str, Dict[str, Any]] = {}

        for row in rows[1:]:
            if not row or row[0] is None:
                continue

            op = str(row[0]).strip()
            op_type = str(row[1]).strip() if row[1] is not None else ""
            ct = self._safe_float(row[2], 0.0)
            avb = self._safe_float(row[3], 100.0)
            mttr = self._safe_float(row[4], 0.0)
            p_proc = self._safe_float(row[5], 0.0)
            p_idle = self._safe_float(row[6], 0.0)
            p_trans = self._safe_float(row[7], 0.0) if len(row) > 7 else 0.0

            if op == "OP70.1-3":
                continue

            # 只接受真正的工站 ID，例如 OP10 / OP120 / OP70_1
            if not re.fullmatch(r"OP\d+(?:_\d+)?", op):
                continue

            out[op] = {
                "type": op_type,
                "process_time": ct,
                "availability": avb,
                "mttr": mttr,
                "working_power": p_proc,
                "waiting_power": p_idle,
                "transition_consumption": p_trans,
                "source_key": "line_data",
            }

        return out

    def _read_press_stats(self, press_eventlog_path: Path) -> Dict[str, float]:
        wb = load_workbook(press_eventlog_path, data_only=True)
        ws = wb["EventLog"]

        rows = list(ws.iter_rows(values_only=True))
        if not rows:
            raise ValueError("Press event log sheet is empty.")

        header = [self._norm(h) for h in rows[0]]
        idx_state = self._find_header_index(header, ["machinestate", "state"])
        idx_duration = self._find_header_index(header, ["duration_s", "duration", "durations"])

        working: List[float] = []
        failed: List[float] = []

        for row in rows[1:]:
            state = str(row[idx_state]).strip().lower() if row[idx_state] is not None else ""
            duration = self._safe_float(row[idx_duration], 0.0)

            if state == "working":
                working.append(duration)
            elif state == "failed":
                failed.append(duration)

        mean_working = sum(working) / len(working) if working else 93.93
        mean_failed = sum(failed) / len(failed) if failed else 194.0
        total_working = sum(working)
        total_failed = sum(failed)

        availability = (
            100.0 * total_working / (total_working + total_failed)
            if (total_working + total_failed) > 0
            else 96.67
        )

        return {
            "mean_working_s": round(mean_working, 2),
            "mttr_s": round(mean_failed, 2),
            "availability_pct": round(availability, 2),
        }

    def _read_conveyor_specs(self, line_data_path: Path) -> Dict[str, Dict[str, float]]:
        wb = load_workbook(line_data_path, data_only=True)
        if "CFSConveyorBuffer" not in wb.sheetnames:
            return {
                "C1": {"speed": 0.1, "length": 15.0},
                "OP20": {"speed": 0.032, "length": 20.0},
                "OP120": {"speed": 0.017, "length": 16.5},
            }

        ws = wb["CFSConveyorBuffer"]
        rows = list(ws.iter_rows(values_only=True))
        if not rows:
            return {}

        header = [self._norm(h) for h in rows[0]]

        idx_name = self._find_header_index(
            header,
            ["machinename", "name", "object", "buffer", "conveyor", "station"],
            allow_missing=True,
        )
        idx_speed = self._find_header_index(header, ["speed", "speed_m_s"], allow_missing=True)
        idx_length = self._find_header_index(header, ["length", "length_m"], allow_missing=True)

        specs: Dict[str, Dict[str, float]] = {}

        for row in rows[1:]:
            if not row:
                continue

            name_cell = row[idx_name] if idx_name is not None else row[0]
            if name_cell is None:
                continue

            name = str(name_cell).strip()
            if not name:
                continue

            entry: Dict[str, float] = {}
            if idx_speed is not None:
                entry["speed"] = self._safe_float(row[idx_speed], 0.0)
            if idx_length is not None:
                entry["length"] = self._safe_float(row[idx_length], 0.0)

            specs[name] = entry

        specs.setdefault("C1", {"speed": 0.1, "length": 15.0})
        specs.setdefault("OP20", {"speed": 0.032, "length": 20.0})
        specs.setdefault("OP120", {"speed": 0.017, "length": 16.5})
        return specs

    # ------------------------------------------------------------------
    # Defaults / small helpers
    # ------------------------------------------------------------------
    def _default_cfs_buffer_specs(self) -> Dict[str, Dict[str, Any]]:
        return {
            "B1": {"capacity": 4, "process_time": 5},
            "B2": {"capacity": 6, "process_time": 0},
            "B3": {"capacity": 100, "process_time": 0},
            "B4": {"capacity": 2, "process_time": 10},
            "B5": {"capacity": 3, "process_time": 32},
            "B6": {"capacity": 3, "process_time": 32},
            "B7": {"capacity": 20, "process_time": 0},
            "B8": {"capacity": 5, "process_time": 0},
        }

    def _find_header_index(
        self,
        normalized_header: List[str],
        candidates: List[str],
        allow_missing: bool = False,
    ) -> Optional[int]:
        candidates_norm = {self._norm(c) for c in candidates}
        for idx, item in enumerate(normalized_header):
            if item in candidates_norm:
                return idx
        if allow_missing:
            return None
        raise KeyError(f"Cannot find header among candidates: {candidates}")

    def _norm(self, value: Any) -> str:
        if value is None:
            return ""
        return str(value).strip().lower().replace(" ", "").replace("-", "_")

    def _safe_float(self, value: Any, default: float = 0.0) -> float:
        try:
            if value is None:
                return float(default)
            if isinstance(value, str):
                s = value.strip()
                if s in {"", "-", "n/a", "N/A"}:
                    return float(default)
            return float(value)
        except Exception:
            return float(default)

    def _hhmm_to_minute(self, hhmm: str) -> int:
        text = str(hhmm).strip()
        if text == "24:00":
            return 1440

        parts = text.split(":")
        if len(parts) != 2:
            raise ValueError(f"Invalid HH:MM time string: {hhmm}")

        hh = int(parts[0])
        mm = int(parts[1])
        if not (0 <= hh <= 24 and 0 <= mm < 60):
            raise ValueError(f"Invalid HH:MM time string: {hhmm}")

        if hh == 24 and mm != 0:
            raise ValueError(f"Invalid HH:MM time string: {hhmm}")

        return hh * 60 + mm


def extract_hybrid_line_ir(scenario: Dict[str, Any]) -> ScenarioIR:
    return HybridLineIRExtractor(scenario).extract()