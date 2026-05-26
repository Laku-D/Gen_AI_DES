from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import pandas as pd

from kg.schema.scenario_ir import (
    IRDefectPolicy,
    IRDemandPolicy,
    IREnergyModel,
    IRFlowEdge,
    IRFlowNode,
    IRFulfillmentState,
    IRInventoryModel,
    IRParameterFact,
    IRProcessBehaviorModel,
    IRProcessingTimeModel,
    IRProcessStage,
    IRProductVariant,
    IRProductionCalendarPolicy,
    IRReliabilityModel,
    IRResource,
    IRScheduleEntry,
    IRSetupTimeModel,
    IRSimulationControl,
    IRSourceRef,
    IRTransportBehaviorModel,
    IRVariantFulfillmentState,
    ScenarioIR,
)


# ── Sheet requirements ───────────────────────────────────────────────────────

REQUIRED_SHEETS = {
    "resources",
    "flow_edges",
    "parallel_groups",
    "demand_policies",
    "production_calendar",
    "defect_rules",
    "parameter_locks",
}

OPTIONAL_SHEETS = {"setup_times_long", "source_traceability", "schema_values"}

SOURCE_SHEETS = REQUIRED_SHEETS | OPTIONAL_SHEETS

# ── Controlled vocabularies ──────────────────────────────────────────────────

FLOW_NODE_TYPES   = {"EntryNode", "ExitNode", "ActivityNode", "InventoryNode", "DemandNode"}
STAGE_PROCESS_TYPES = {"OperationProcess", "AssemblyProcess", "DisassemblyProcess", "TransportProcess"}
OPERATION_TYPES   = {"OperationProcess", "AssemblyProcess", "DisassemblyProcess"}
DAYS = {"Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"}


# ── Utility helpers ──────────────────────────────────────────────────────────

def _clean(v: Any) -> Any:
    if v is None:
        return None
    try:
        if pd.isna(v):
            return None
    except Exception:
        pass
    if isinstance(v, str):
        v = v.strip()
        return v or None
    return v


def _text(v: Any, default: str = "") -> str:
    v = _clean(v)
    return default if v is None else str(v).strip()


def _float(v: Any) -> Optional[float]:
    v = _clean(v)
    return None if v is None else float(v)


def _int(v: Any) -> Optional[int]:
    v = _clean(v)
    return None if v is None else int(v)


def _bool(v: Any, default: bool = False) -> bool:
    v = _clean(v)
    if v is None:
        return default
    if isinstance(v, bool):
        return v
    s = str(v).strip().lower()
    if s in {"true", "1", "yes", "y"}:
        return True
    if s in {"false", "0", "no", "n"}:
        return False
    raise ValueError(f"Invalid boolean value: {v!r}")


def _split(v: Any) -> List[str]:
    s = _text(v)
    if not s:
        return []
    for sep in [";", "|"]:
        s = s.replace(sep, ",")
    return [x.strip() for x in s.split(",") if x.strip()]


def _safe(v: str) -> str:
    return str(v).strip().replace(" ", "_").replace("/", "_").replace("\\", "_").replace(":", "_")


def _stage_id(x: str) -> str:
    return f"Stage_{x}"


def _read(path: str, sheet: str) -> List[Dict[str, Any]]:
    try:
        df = pd.read_excel(path, sheet_name=sheet).dropna(how="all")
    except ValueError:
        return []
    df.columns = [str(c).strip() for c in df.columns]
    return [
        {str(k).strip(): _clean(v) for k, v in row.items()}
        for row in df.to_dict(orient="records")
        if any(_clean(v) is not None for v in row.values())
    ]


# ── Extractor ────────────────────────────────────────────────────────────────

class ParameterIRExtractor:
    """Extracts ScenarioIR from the v2 parameter workbook.

    Flow-node type is INFERRED from data columns and topology;
    users never fill in simulation-specific type labels.
    """

    def __init__(self, scenario: Dict[str, Any]) -> None:
        self.scenario = scenario
        self.path = self._workbook_path(scenario)

        sheets = set(pd.ExcelFile(self.path).sheet_names)
        missing = REQUIRED_SHEETS - sheets
        if missing:
            raise ValueError(f"Missing required workbook sheets: {sorted(missing)}")

        self.resources           = _read(self.path, "resources")
        self.flow_edges          = _read(self.path, "flow_edges")
        self.parallel_groups     = _read(self.path, "parallel_groups")
        self.demand_policies     = _read(self.path, "demand_policies")
        self.production_calendar = _read(self.path, "production_calendar")
        self.defect_rules        = _read(self.path, "defect_rules")
        self.parameter_locks     = _read(self.path, "parameter_locks")
        self.setup_times         = _read(self.path, "setup_times_long") if "setup_times_long" in sheets else []

        # (object_id, parameter_name) → is_locked; default True (conservative)
        self.locks: Dict[Tuple[str, str], bool] = {
            (_text(r.get("object_id")), _text(r.get("parameter_name"))): _bool(r.get("is_locked"), True)
            for r in self.parameter_locks
            if _text(r.get("object_id")) and _text(r.get("parameter_name"))
        }

        # ── Pre-compute topology for FlowNodeType inference ──────────────────
        self._incoming: Set[str] = set()   # nodes with ≥1 incoming edge
        self._outgoing: Set[str] = set()   # nodes with ≥1 outgoing edge
        for r in self.flow_edges:
            src = _text(r.get("source_node_id"))
            dst = _text(r.get("target_node_id"))
            if src:
                self._outgoing.add(src)
            if dst:
                self._incoming.add(dst)

        # DemandNode IDs (from demand_policies sheet)
        self._demand_node_ids: Set[str] = {
            _text(r.get("demand_node_id"))
            for r in self.demand_policies
            if _text(r.get("demand_node_id"))
        }

        # resource_id → stage_process_type lookup (from resources sheet)
        self._resource_spt: Dict[str, str] = {
            _text(r.get("object_id")): _text(r.get("stage_process_type"))
            for r in self.resources
            if _text(r.get("object_id"))
        }

        # parallel group member IDs (used to skip atomic-stage creation)
        self._parallel_member_ids: Set[str] = {
            _text(r.get("member_id"))
            for r in self.parallel_groups
            if _text(r.get("member_id"))
        }

    # ── Public entry point ───────────────────────────────────────────────────

    def extract(self) -> ScenarioIR:
        ir = ScenarioIR(
            scenario_id=self.scenario["scenario_id"],
            simulation_control=self._simulation_control(),
            business_notes=list(self.scenario.get("builder_notes", [])),
            metadata={
                "input_mode": self.scenario.get("input_mode", "parameter"),
                "extractor": "ParameterIRExtractor",
                "ontology_schema": "production_system_ontology",
                "parameter_workbook_path": self.path,
                "simulation_control_source": "scenario_json",
            },
        )

        for sheet in sorted(SOURCE_SHEETS):
            ir.add_source_ref(IRSourceRef(
                source_id=sheet,
                source_type="spreadsheet",
                source_identifier=Path(self.path).name,
                source_location=sheet,
                source_path=self.path,
                source_field=sheet,
            ))

        for node, resource in self._nodes_and_resources():
            ir.add_flow_node(node)
            if resource:
                ir.add_resource(resource)

        for node in self._demand_nodes(ir):
            ir.add_flow_node(node)

        for edge in self._edges():
            ir.add_flow_edge(edge)

        for stage in self._stages():
            ir.add_process_stage(stage)

        for variant in self._variants():
            ir.add_product_variant(variant)

        for state in self._fulfillment_states():
            ir.add_fulfillment_state(state)

        for policy in self._demand_policy_objects():
            ir.add_demand_policy(policy)

        for policy in self._defect_policy_objects():
            ir.add_defect_policy(policy)

        for policy in self._calendar_policy_objects(ir):
            ir.add_production_calendar_policy(policy)

        self._attach_policy_ids(ir)
        return ir

    # ── Workbook path and simulation control ─────────────────────────────────

    @staticmethod
    def _workbook_path(scenario: Dict[str, Any]) -> str:
        raw = scenario.get("data_sources", {}).get("parameter_workbook_path")
        if not raw:
            raise KeyError("Missing scenario['data_sources']['parameter_workbook_path']")
        path = Path(str(raw))
        if not path.exists():
            raise FileNotFoundError(f"Parameter workbook not found: {path}")
        return str(path.resolve())

    def _simulation_control(self) -> IRSimulationControl:
        values = self.scenario.get("simulation_control")
        if not isinstance(values, dict):
            raise ValueError("scenario['simulation_control'] must be a dict")

        required = {"simulation_time_s", "warm_up_time_s", "replications"}
        missing = required - set(values)
        if missing:
            raise ValueError(f"scenario['simulation_control'] missing: {sorted(missing)}")

        sim   = _float(values.get("simulation_time_s"))
        warm  = _float(values.get("warm_up_time_s"))
        reps  = _int(values.get("replications"))

        if not sim or sim <= 0:
            raise ValueError("simulation_time_s must be > 0")
        if warm is None or warm < 0:
            raise ValueError("warm_up_time_s must be >= 0")
        if warm >= sim:
            raise ValueError("warm_up_time_s must be < simulation_time_s")
        if not reps or reps <= 0:
            raise ValueError("replications must be a positive integer")

        return IRSimulationControl(
            simulation_time_s=sim,
            warm_up_time_s=warm,
            replications=reps,
            attributes={"source": "scenario_json", "parameter_keys": sorted(values)},
        )

    # ── Lock lookup ──────────────────────────────────────────────────────────

    def _locked(self, owner: str, parameter: str) -> bool:
        return self.locks.get((owner, parameter), True)

    # ── Parameter-fact factories ─────────────────────────────────────────────

    def _num(
        self, owner: str, param_name: str,
        fact_class: str, param_type: str, unit: str,
        value: float, sheet: str,
    ) -> IRParameterFact:
        return IRParameterFact(
            fact_id=f"{owner}_{param_type}Fact",
            parameter_fact_class=fact_class,      # type: ignore[arg-type]
            parameter_type=param_type,            # type: ignore[arg-type]
            numeric_value=float(value),
            unit=unit,
            is_locked=self._locked(owner, param_name),
            source_ref_id=sheet,
            attributes={"owner_id": owner, "source_sheet": sheet, "source_column": param_name},
        )

    def _bool_fact(
        self, owner: str, param_name: str,
        param_type: str, value: bool, sheet: str,
    ) -> IRParameterFact:
        return IRParameterFact(
            fact_id=f"{owner}_{param_type}Fact",
            parameter_fact_class="DemandParameterFact",
            parameter_type=param_type,            # type: ignore[arg-type]
            boolean_value=bool(value),
            unit="boolean",
            is_locked=self._locked(owner, param_name),
            source_ref_id=sheet,
            attributes={"owner_id": owner, "source_sheet": sheet, "source_column": param_name},
        )

    # ── FlowNodeType inference ───────────────────────────────────────────────

    def _infer_flow_node_type(self, oid: str, r: Dict[str, Any]) -> str:
        """Infer FlowNodeType from data columns + topology. Users never fill this.

        Priority:
        1. DemandNode  — oid appears in demand_policies.demand_node_id
        2. InventoryNode — has capacity_parts value
        3. ActivityNode  — has any of: speed_m_s, process_time_s, availability_pct, working_power_kw
        4. EntryNode     — no incoming edges (topology)
        5. ExitNode      — no outgoing edges (topology)
        """
        if oid in self._demand_node_ids:
            return "DemandNode"

        # ★ TransportProcess 节点可能同时有 capacity_parts，必须先判 stage_process_type
        # 否则会被错误分类为 InventoryNode
        if _text(r.get("stage_process_type")) in STAGE_PROCESS_TYPES:
            return "ActivityNode"

        if _float(r.get("capacity_parts")) is not None:
            return "InventoryNode"

        has_activity = any(
            _float(r.get(col)) is not None
            for col in ("speed_m_s", "process_time_s", "availability_pct", "working_power_kw")
        )
        if has_activity:
            return "ActivityNode"

        has_in  = oid in self._incoming
        has_out = oid in self._outgoing

        if has_out and not has_in:
            return "EntryNode"
        if has_in and not has_out:
            return "ExitNode"

        raise ValueError(
            f"{oid!r}: cannot infer FlowNodeType. "
            f"No data columns match and topology is ambiguous "
            f"(has_incoming={has_in}, has_outgoing={has_out})."
        )

    # ── Nodes and resources ──────────────────────────────────────────────────

    def _nodes_and_resources(self) -> List[Tuple[IRFlowNode, Optional[IRResource]]]:
        out: List[Tuple[IRFlowNode, Optional[IRResource]]] = []

        for r in self.resources:
            oid = _text(r.get("object_id"))
            if not oid:
                continue

            ftype = self._infer_flow_node_type(oid, r)
            spt   = _text(r.get("stage_process_type")) if ftype == "ActivityNode" else ""

            node = IRFlowNode(
                node_id=oid,
                flow_node_type=ftype,                               # type: ignore[arg-type]
                realized_by_resource_id=(
                    None if ftype in ("DemandNode", "EntryNode", "ExitNode") else oid
                ),
                attributes={"source_sheet": "resources"},
            )

            # EntryNode, ExitNode, DemandNode → no Resource
            if ftype in ("EntryNode", "ExitNode", "DemandNode"):
                out.append((node, None))
                continue

            # ActivityNode and InventoryNode → create Resource
            out.append((
                node,
                IRResource(
                    resource_id=oid,
                    flow_node_id=oid,
                    energy_model=(
                        self._energy_model(oid, r) if ftype == "ActivityNode" else None
                    ),
                    process_behavior_model=self._process_model(oid, r, ftype, spt),
                    transport_behavior_model=(
                        self._transport_model(oid, r) if spt == "TransportProcess" else None
                    ),
                    reliability_model=(
                        self._reliability_model(oid, r) if ftype == "ActivityNode" else None
                    ),
                    inventory_model=(
                        self._inventory_model(oid, r) if ftype == "InventoryNode" else None
                    ),
                    attributes={"source_sheet": "resources", "flow_node_type": ftype},
                ),
            ))

        return out

    # ── Model builders ───────────────────────────────────────────────────────

    def _energy_model(self, oid: str, r: Dict[str, Any]) -> IREnergyModel:
        """EnergyModel for ActivityNode resources. Selects type from available columns."""
        wp    = _float(r.get("working_power_kw"))
        wait  = _float(r.get("waiting_power_kw"))
        trans = _float(r.get("transition_energy_per_event"))

        facts: List[IRParameterFact] = []
        if wp    is not None:
            facts.append(self._num(oid, "working_power_kw",            "EnergyParameterFact", "WorkingPower",            "kW",       wp,    "resources"))
        if wait  is not None:
            facts.append(self._num(oid, "waiting_power_kw",            "EnergyParameterFact", "WaitingPower",            "kW",       wait,  "resources"))
        if trans is not None:
            facts.append(self._num(oid, "transition_energy_per_event", "EnergyParameterFact", "TransitionEnergyPerEvent","kJ/event", trans, "resources"))

        if   wp and wait and trans:  kind = "TransitionAugmentedStateBasedEnergyModel"
        elif wp and wait:            kind = "StateBasedEnergyModel"
        elif wp:                     kind = "ConstantPowerEnergyModel"
        elif wp is None and wait is None and trans is None:
                                     kind = "NegligibleEnergyModel"
        else:
            raise ValueError(f"{oid}: invalid energy parameter combination")

        return IREnergyModel(f"{oid}_EnergyModel", kind, facts)  # type: ignore[arg-type]

    def _process_model(
        self, oid: str, r: Dict[str, Any], ftype: str, spt: str,
    ) -> Optional[IRProcessBehaviorModel]:
        """ProcessBehaviorModel rules:

        - OperationProcess / AssemblyProcess / DisassemblyProcess ActivityNode:
            ALWAYS create. process_time_s defaults to 0.
            SetupTimeModel always included (default 0).
        - TransportProcess ActivityNode:
            NEVER create (time = length / speed at runtime).
        - InventoryNode:
            Create ONLY if process_time_s > 0 (delayed / conveyor buffer).
            No SetupTimeModel.
        - EntryNode / ExitNode / DemandNode:
            Never reached (no Resource created).
        """
        if ftype == "ActivityNode" and spt in OPERATION_TYPES:
            pt = _float(r.get("process_time_s")) or 0.0
            return IRProcessBehaviorModel(
                model_id=f"{oid}_ProcessBehaviorModel",
                processing_time_model=IRProcessingTimeModel(
                    model_id=f"{oid}_ProcessingTimeModel",
                    processing_time_model_type="ConstantProcessingTimeModel",
                    parameter_facts=[
                        self._num(oid, "process_time_s", "ProcessParameterFact", "ProcessingTime", "s", pt, "resources")
                    ],
                ),
                setup_time_model=self._setup_model(oid, r),
            )

        if ftype == "InventoryNode":
            pt = _float(r.get("process_time_s"))
            if pt is not None and pt > 0:
                return IRProcessBehaviorModel(
                    model_id=f"{oid}_ProcessBehaviorModel",
                    processing_time_model=IRProcessingTimeModel(
                        model_id=f"{oid}_ProcessingTimeModel",
                        processing_time_model_type="ConstantProcessingTimeModel",
                        parameter_facts=[
                            self._num(oid, "process_time_s", "ProcessParameterFact", "ProcessingTime", "s", pt, "resources")
                        ],
                    ),
                    # InventoryNode delayed buffer: no setup time
                )

        return None

    def _setup_model(self, oid: str, r: Dict[str, Any]) -> IRSetupTimeModel:
        """SetupTimeModel for OperationProcess / AssemblyProcess / DisassemblyProcess.

        Priority:
        1. setup_times_long sheet (sequence-dependent setup across variants)
        2. setup_time_s column in resources sheet
        3. Default: ConstantSetupTimeModel with value 0
        """
        # 1. sequence-dependent from setup_times_long sheet
        seq_rows = [row for row in self.setup_times if _text(row.get("owner_id")) == oid]
        if seq_rows:
            facts: List[IRParameterFact] = []
            for i, row in enumerate(seq_rows, 1):
                val = _float(row.get("setup_time_s"))
                if val is None:
                    continue
                facts.append(IRParameterFact(
                    fact_id=f"{oid}_SetupTimeFact_{i}",
                    parameter_fact_class="ProcessParameterFact",
                    parameter_type="SetupTime",
                    numeric_value=val,
                    unit="s",
                    is_locked=self._locked(oid, "setup_time_s"),
                    source_ref_id="setup_times_long",
                    from_product_variant_id=_text(row.get("from_product_variant_id")) or None,
                    to_product_variant_id=_text(row.get("to_product_variant_id")) or None,
                    attributes={"owner_id": oid, "source_sheet": "setup_times_long"},
                ))
            if facts:
                kind = (
                    "SequenceDependentSetupTimeModel"
                    if any(f.from_product_variant_id or f.to_product_variant_id for f in facts)
                    else "ConstantSetupTimeModel"
                )
                return IRSetupTimeModel(f"{oid}_SetupTimeModel", kind, facts)  # type: ignore[arg-type]

        # 2. setup_time_s column in resources sheet (default 0)
        st = _float(r.get("setup_time_s")) or 0.0
        return IRSetupTimeModel(
            model_id=f"{oid}_SetupTimeModel",
            setup_time_model_type="ConstantSetupTimeModel",
            parameter_facts=[
                self._num(oid, "setup_time_s", "ProcessParameterFact", "SetupTime", "s", st, "resources")
            ],
        )

    def _transport_model(self, oid: str, r: Dict[str, Any]) -> Optional[IRTransportBehaviorModel]:
        speed    = _float(r.get("speed_m_s"))
        length   = _float(r.get("length_m"))
        capacity = _int(r.get("capacity_parts"))
        if speed is None and length is None:
            return None
        if speed is None or length is None:
            raise ValueError(f"{oid}: speed_m_s and length_m must appear together")
        facts: List[IRParameterFact] = [
            self._num(oid, "speed_m_s", "TransportParameterFact", "TransportSpeed",  "m/s",   speed,  "resources"),
            self._num(oid, "length_m",  "TransportParameterFact", "TransportLength", "m",     length, "resources"),
        ]
        if capacity is not None:
            # ★ capacity_parts → StorageCapacity：传送带槽数，供 sparql_views 读取
            facts.append(self._num(oid, "capacity_parts", "TransportParameterFact", "StorageCapacity", "parts", float(capacity), "resources"))
        return IRTransportBehaviorModel(
            model_id=f"{oid}_TransportBehaviorModel",
            parameter_facts=facts,
        )

    def _reliability_model(self, oid: str, r: Dict[str, Any]) -> Optional[IRReliabilityModel]:
        """ReliabilityModel for ActivityNode. Returns None if no data (assumed perfect)."""
        av   = _float(r.get("availability_pct"))
        mttr = _float(r.get("mttr_s"))

        if av is None and mttr is None:
            return None  # no reliability data → assumed always available
        if av is None or mttr is None:
            raise ValueError(f"{oid}: availability_pct and mttr_s must appear together")
        if not (0.0 < av <= 100.0):
            raise ValueError(f"{oid}: availability_pct must be in (0, 100], got {av}")
        if mttr <= 0.0:
            raise ValueError(f"{oid}: mttr_s must be > 0, got {mttr}")

        return IRReliabilityModel(
            model_id=f"{oid}_ReliabilityModel",
            parameter_facts=[
                self._num(oid, "availability_pct", "ReliabilityParameterFact", "Availability",     "%", av,   "resources"),
                self._num(oid, "mttr_s",           "ReliabilityParameterFact", "MeanTimeToRepair", "s", mttr, "resources"),
            ],
        )

    def _inventory_model(self, oid: str, r: Dict[str, Any]) -> Optional[IRInventoryModel]:
        cap = _float(r.get("capacity_parts"))
        if cap is None:
            return None
        return IRInventoryModel(
            model_id=f"{oid}_InventoryModel",
            parameter_facts=[
                self._num(oid, "capacity_parts", "StorageParameterFact", "StorageCapacity", "parts", cap, "resources")
            ],
        )

    # ── Demand nodes (from demand_policies sheet) ────────────────────────────

    def _demand_nodes(self, ir: ScenarioIR) -> List[IRFlowNode]:
        """Add DemandNode flow nodes referenced in demand_policies but absent from resources."""
        existing = set(ir.flow_node_map())
        out: List[IRFlowNode] = []
        for r in self.demand_policies:
            nid = _text(r.get("demand_node_id"))
            if nid and nid not in existing:
                out.append(IRFlowNode(nid, "DemandNode", attributes={"source_sheet": "demand_policies"}))
                existing.add(nid)
        return out

    # ── Flow edges ───────────────────────────────────────────────────────────

    def _edges(self) -> List[IRFlowEdge]:
        out: List[IRFlowEdge] = []
        for r in self.flow_edges:
            raw = _text(r.get("relation_type"))
            rel = {"feedsInto": "feeds_into", "feeds_into": "feeds_into"}.get(raw)
            if rel != "feeds_into":
                raise ValueError(f"Unsupported flow relation: {raw!r}")
            out.append(IRFlowEdge(
                src_node_id=_text(r.get("source_node_id")),
                dst_node_id=_text(r.get("target_node_id")),
                relation="feeds_into",
                attributes={"edge_id": _text(r.get("edge_id")), "source_sheet": "flow_edges"},
            ))
        return out

    # ── Process stages ───────────────────────────────────────────────────────

    def _stages(self) -> List[IRProcessStage]:
        out: List[IRProcessStage] = []

        # 1. Parallel stages from parallel_groups sheet
        groups: Dict[str, Dict[str, Any]] = {}
        for r in self.parallel_groups:
            gid = _text(r.get("group_id"))
            mid = _text(r.get("member_id"))
            if not gid or not mid:
                continue

            # stage_process_type: prefer column in sheet, else look up resources
            ptype = _text(r.get("stage_process_type"))
            if not ptype or ptype not in STAGE_PROCESS_TYPES:
                ptype = self._resource_spt.get(mid, "")
            if not ptype or ptype not in STAGE_PROCESS_TYPES:
                raise ValueError(
                    f"Parallel group {gid!r}: cannot determine stage_process_type "
                    f"for member {mid!r}. Fill stage_process_type in parallel_groups "
                    f"or resources sheet."
                )

            g = groups.setdefault(gid, {"members": [], "ptype": ptype, "stage_id": _stage_id(gid)})
            if g["ptype"] != ptype:
                raise ValueError(f"Parallel group {gid!r}: inconsistent stage_process_type across members")
            g["members"].append(mid)

        for gid, g in sorted(groups.items()):
            out.append(IRProcessStage(
                stage_id=g["stage_id"],
                stage_structure_type="ParallelStage",
                stage_process_type=g["ptype"],                      # type: ignore[arg-type]
                member_resource_ids=sorted(set(g["members"])),
                attributes={"source_sheet": "parallel_groups", "group_id": gid},
            ))

        # 2. Atomic stages: ActivityNodes not already in a parallel group
        for r in self.resources:
            oid = _text(r.get("object_id"))
            if not oid or oid in self._parallel_member_ids:
                continue

            ftype = self._infer_flow_node_type(oid, r)
            if ftype != "ActivityNode":
                continue

            ptype = _text(r.get("stage_process_type"))
            if not ptype or ptype not in STAGE_PROCESS_TYPES:
                raise ValueError(
                    f"{oid!r}: stage_process_type is required for ActivityNode; got {ptype!r}. "
                    f"Fill in the resources sheet."
                )

            out.append(IRProcessStage(
                stage_id=_stage_id(oid),
                stage_structure_type="AtomicStage",
                stage_process_type=ptype,                           # type: ignore[arg-type]
                member_resource_ids=[oid],
                attributes={"source_sheet": "resources"},
            ))

        return out

    # ── Demand (v2: variant info inline in demand_policies) ─────────────────

    def _demand_groups(self) -> Dict[str, List[Dict[str, Any]]]:
        """Group demand_policies rows by demand_node_id (one group = one policy)."""
        groups: Dict[str, List[Dict[str, Any]]] = {}
        for r in self.demand_policies:
            dnid = _text(r.get("demand_node_id"))
            if dnid:
                groups.setdefault(dnid, []).append(r)
        return groups

    def _variants(self) -> List[IRProductVariant]:
        seen: Set[str] = set()
        out: List[IRProductVariant] = []
        for r in self.demand_policies:
            vid = _text(r.get("product_variant_id"))
            if vid and vid not in seen:
                out.append(IRProductVariant(vid, attributes={"source_sheet": "demand_policies"}))
                seen.add(vid)
        return sorted(out, key=lambda x: x.product_variant_id)

    def _fulfillment_states(self) -> List[IRFulfillmentState]:
        out: List[IRFulfillmentState] = []
        for dnid, rows in sorted(self._demand_groups().items()):
            state_id = f"FulfillmentState_{_safe(dnid)}"
            variants = sorted({_text(r.get("product_variant_id")) for r in rows
                               if _text(r.get("product_variant_id"))})
            out.append(IRFulfillmentState(
                state_id=state_id,
                variant_states=[
                    IRVariantFulfillmentState(f"{state_id}_{_safe(v)}", v) for v in variants
                ],
                attributes={"source_sheet": "demand_policies", "demand_node_id": dnid},
            ))
        return out

    def _demand_policy_objects(self) -> List[IRDemandPolicy]:
        out: List[IRDemandPolicy] = []

        for dnid, rows in sorted(self._demand_groups().items()):
            base      = rows[0]
            policy_id = f"DemandPolicy_{_safe(dnid)}"
            state_id  = f"FulfillmentState_{_safe(dnid)}"

            demand_interval_s = _float(base.get("demand_interval_s"))
            if not demand_interval_s or demand_interval_s <= 0:
                raise ValueError(f"{dnid}: demand_interval_s must be > 0")

            fulfilled_from = _text(base.get("fulfilled_from_object_id"))
            delivered_to   = _text(base.get("delivered_to_node_id"))

            facts: List[IRParameterFact] = [
                self._num(policy_id, "variation_min_factor", "DemandParameterFact",
                          "DemandVariationMinFactor", "ratio",
                          float(_float(base.get("variation_min_factor")) or 1.0), "demand_policies"),
                self._num(policy_id, "variation_max_factor", "DemandParameterFact",
                          "DemandVariationMaxFactor", "ratio",
                          float(_float(base.get("variation_max_factor")) or 1.0), "demand_policies"),
                self._bool_fact(policy_id, "backlog_allowed",        "BacklogAllowed",
                                _bool(base.get("backlog_allowed")),        "demand_policies"),
                self._bool_fact(policy_id, "must_eventually_fulfill", "MustEventuallyFulfill",
                                _bool(base.get("must_eventually_fulfill")), "demand_policies"),
            ]

            variant_ids: List[str] = []
            for r in rows:
                vid = _text(r.get("product_variant_id"))
                qty = _float(r.get("average_demand_quantity_per_interval"))
                if vid and qty is not None:
                    facts.append(IRParameterFact(
                        fact_id=f"{policy_id}_{_safe(vid)}_AverageDemandQuantityFact",
                        parameter_fact_class="DemandParameterFact",
                        parameter_type="AverageDemandQuantity",
                        numeric_value=float(qty),
                        unit=_text(r.get("unit"), "parts/interval"),
                        is_locked=self._locked(vid, "average_demand_quantity_per_interval"),
                        source_ref_id="demand_policies",
                        product_variant_id=vid,
                        attributes={"source_sheet": "demand_policies",
                                    "source_column": "average_demand_quantity_per_interval"},
                    ))
                    variant_ids.append(vid)

            out.append(IRDemandPolicy(
                policy_id=policy_id,
                demand_node_id=dnid,
                fulfilled_from_node_id=fulfilled_from,
                delivered_to_node_id=delivered_to,
                fulfillment_state_id=state_id,
                frequency=_text(base.get("frequency"), "periodic"),
                demand_interval_s=demand_interval_s,
                applies_to_product_variant_ids=sorted(set(variant_ids)),
                parameter_facts=facts,
                attributes={"source_sheet": "demand_policies"},
            ))

        return out

    # ── Defect policies ──────────────────────────────────────────────────────

    def _defect_policy_objects(self) -> List[IRDefectPolicy]:
        """DefectPolicy binds to ActivityNode resource (v2: object_id column)."""
        out: List[IRDefectPolicy] = []
        for r in self.defect_rules:
            pid  = _text(r.get("defect_policy_id"))
            oid  = _text(r.get("object_id"))          # ActivityNode resource_id
            rate = _float(r.get("defect_rate"))
            if rate is None:
                raise ValueError(f"{pid}: defect_rate is required")
            out.append(IRDefectPolicy(
                policy_id=pid,
                resource_id=oid,
                routes_defective_output_to_node_id=_text(r.get("routes_defective_output_to")),
                parameter_facts=[
                    self._num(pid, "defect_rate", "QualityParameterFact", "DefectRate", "ratio", rate, "defect_rules")
                ],
                attributes={"source_sheet": "defect_rules", "object_id": oid},
            ))
        return out

    # ── Production calendar policies ─────────────────────────────────────────

    def _calendar_policy_objects(self, ir: ScenarioIR) -> List[IRProductionCalendarPolicy]:
        """ProductionCalendarPolicy binds to ActivityNode stages.

        v2 column: applies_to_object_id  (also accepts legacy applies_to_stage_id)
        Value "ALL" → all ProcessStage IDs in the IR.
        """
        groups: Dict[str, List[Dict[str, Any]]] = {}
        for r in self.production_calendar:
            groups.setdefault(_text(r.get("calendar_id")), []).append(r)

        all_stage_ids = set(ir.process_stage_map())
        out: List[IRProductionCalendarPolicy] = []

        for cid, rows in sorted(groups.items()):
            entries: List[IRScheduleEntry] = []
            targets: Set[str] = set()

            for r in rows:
                day = _text(r.get("day_of_week"))
                if day not in DAYS:
                    raise ValueError(f"{cid}: invalid day_of_week={day!r}")
                entries.append(IRScheduleEntry(
                    day_of_week=day,
                    start_minute=int(_int(r.get("start_minute")) or 0),
                    end_minute=int(_int(r.get("end_minute")) or 0),
                    is_open_window=_bool(r.get("is_open_window"), True),
                ))

                # v2: applies_to_object_id; v1 fallback: applies_to_stage_id
                raw_target = (
                    _text(r.get("applies_to_object_id"))
                    or _text(r.get("applies_to_stage_id"))
                )
                if not raw_target or raw_target.upper() == "ALL":
                    targets.update(all_stage_ids)
                else:
                    for t in _split(raw_target):
                        sid = _stage_id(t)
                        targets.add(sid if sid in all_stage_ids else t)

            out.append(IRProductionCalendarPolicy(
                policy_id=cid,
                schedule_entries=entries,
                applies_to_stage_ids=sorted(targets),
                attributes={"source_sheet": "production_calendar"},
            ))

        return out

    # ── Attach policy IDs to stages and resources ────────────────────────────

    def _attach_policy_ids(self, ir: ScenarioIR) -> None:
        # Calendar: stage_id → policy_id
        cal_by_stage: Dict[str, str] = {
            sid: p.policy_id
            for p in ir.production_calendar_policies
            for sid in p.applies_to_stage_ids
        }

        # Defect v2: resource_id → policy_id (primary binding)
        defect_by_resource: Dict[str, str] = {
            p.resource_id: p.policy_id
            for p in ir.defect_policies
            if p.resource_id
        }
        # Defect v1 fallback: stage_id → policy_id
        defect_by_stage: Dict[str, str] = {
            p.stage_id: p.policy_id
            for p in ir.defect_policies
            if p.stage_id
        }

        for s in ir.process_stages:
            s.production_calendar_policy_id = cal_by_stage.get(s.stage_id)
            s.defect_policy_id = defect_by_stage.get(s.stage_id)

        for res in ir.resources:
            pid = defect_by_resource.get(res.resource_id)
            if pid:
                res.defect_policy_id = pid


# ── Public API ───────────────────────────────────────────────────────────────

def extract_parameter_ir(scenario: Dict[str, Any]) -> ScenarioIR:
    return ParameterIRExtractor(scenario).extract()
