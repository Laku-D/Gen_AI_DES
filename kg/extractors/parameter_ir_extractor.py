from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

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


REQUIRED_SHEETS = {
    "resources",
    "flow_edges",
    "parallel_groups",
    "demand_policies",
    "demand_variants",
    "production_calendar",
    "defect_rules",
    "parameter_locks",
}

SOURCE_SHEETS = REQUIRED_SHEETS | {"setup_times_long", "source_traceability", "schema_values"}

FLOW_NODE_TYPES = {"EntryNode", "ExitNode", "ActivityNode", "InventoryNode", "DemandNode"}
STAGE_PROCESS_TYPES = {"OperationProcess", "AssemblyProcess", "DisassemblyProcess", "TransportProcess"}
DAYS = {"Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"}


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


class ParameterIRExtractor:
    def __init__(self, scenario: Dict[str, Any]) -> None:
        self.scenario = scenario
        self.path = self._workbook_path(scenario)

        sheets = set(pd.ExcelFile(self.path).sheet_names)
        missing = REQUIRED_SHEETS - sheets
        if missing:
            raise ValueError(f"Missing required workbook sheets: {sorted(missing)}")

        self.resources = _read(self.path, "resources")
        self.flow_edges = _read(self.path, "flow_edges")
        self.parallel_groups = _read(self.path, "parallel_groups")
        self.demand_policies = _read(self.path, "demand_policies")
        self.demand_variants = _read(self.path, "demand_variants")
        self.production_calendar = _read(self.path, "production_calendar")
        self.defect_rules = _read(self.path, "defect_rules")
        self.parameter_locks = _read(self.path, "parameter_locks")
        self.setup_times = _read(self.path, "setup_times_long")

        self.locks = {
            (_text(r.get("owner_id")), _text(r.get("parameter_name"))): _bool(r.get("is_locked"), True)
            for r in self.parameter_locks
            if _text(r.get("owner_id")) and _text(r.get("parameter_name"))
        }

    def extract(self) -> ScenarioIR:
        ir = ScenarioIR(
            scenario_id=self.scenario["scenario_id"],
            simulation_control=self._simulation_control(),                              # 仿真控制参数只从 scenario JSON 注入 IR
            business_notes=list(self.scenario.get("builder_notes", [])),
            metadata={
                "input_mode": self.scenario.get("input_mode", "parameter"),
                "extractor": "ParameterIRExtractor",
                "ontology_schema": "production_system_ontology_v2",
                "parameter_workbook_path": self.path,
                "simulation_control_source": "scenario_json",
            },
        )

        for sheet in sorted(SOURCE_SHEETS):
            ir.add_source_ref(
                IRSourceRef(
                    source_id=sheet,
                    source_type="spreadsheet",
                    source_identifier=Path(self.path).name,
                    source_location=sheet,
                    source_path=self.path,
                    source_field=sheet,
                )
            )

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
            raise ValueError("scenario['simulation_control'] must be defined in the scenario JSON.")

        required = {"simulation_time_s", "warm_up_time_s", "replications"}
        missing = required - set(values)
        if missing:
            raise ValueError(f"scenario['simulation_control'] is missing required parameters: {sorted(missing)}")

        simulation_time_s = _float(values.get("simulation_time_s"))
        warm_up_time_s = _float(values.get("warm_up_time_s"))
        replications = _int(values.get("replications"))

        if simulation_time_s is None or simulation_time_s <= 0:
            raise ValueError("scenario['simulation_control'].simulation_time_s must be greater than 0")

        if warm_up_time_s is None or warm_up_time_s < 0:
            raise ValueError("scenario['simulation_control'].warm_up_time_s must be greater than or equal to 0")

        if warm_up_time_s >= simulation_time_s:
            raise ValueError("scenario['simulation_control'].warm_up_time_s must be smaller than simulation_time_s")

        if replications is None or replications <= 0:
            raise ValueError("scenario['simulation_control'].replications must be a positive integer")

        return IRSimulationControl(
            simulation_time_s=simulation_time_s,
            warm_up_time_s=warm_up_time_s,
            replications=replications,
            attributes={
                "source": "scenario_json",
                "parameter_keys": sorted(values),
            },
        )

    def _locked(self, owner: str, parameter: str) -> bool:
        return self.locks.get((owner, parameter), True)

    def _num(self, owner: str, param_name: str, fact_class: str, param_type: str, unit: str, value: float, sheet: str) -> IRParameterFact:
        return IRParameterFact(
            fact_id=f"{owner}_{param_type}Fact",
            parameter_fact_class=fact_class,  # type: ignore[arg-type]
            parameter_type=param_type,        # type: ignore[arg-type]
            numeric_value=float(value),
            unit=unit,
            is_locked=self._locked(owner, param_name),
            source_ref_id=sheet,
            attributes={"owner_id": owner, "source_sheet": sheet, "source_column": param_name},
        )

    def _bool_fact(self, owner: str, param_name: str, param_type: str, value: bool, sheet: str) -> IRParameterFact:
        return IRParameterFact(
            fact_id=f"{owner}_{param_type}Fact",
            parameter_fact_class="DemandParameterFact",
            parameter_type=param_type,  # type: ignore[arg-type]
            boolean_value=bool(value),
            unit="boolean",
            is_locked=self._locked(owner, param_name),
            source_ref_id=sheet,
            attributes={"owner_id": owner, "source_sheet": sheet, "source_column": param_name},
        )

    def _nodes_and_resources(self) -> List[tuple[IRFlowNode, Optional[IRResource]]]:
        out: List[tuple[IRFlowNode, Optional[IRResource]]] = []

        for r in self.resources:
            oid = _text(r.get("object_id"))
            ftype = _text(r.get("flow_node_type"))
            if not oid:
                continue
            if ftype not in FLOW_NODE_TYPES:
                raise ValueError(f"{oid}: invalid flow_node_type={ftype!r}")

            node = IRFlowNode(
                node_id=oid,
                flow_node_type=ftype,  # type: ignore[arg-type]
                realized_by_resource_id=None if ftype == "DemandNode" else oid,
                attributes={"source_sheet": "resources"},
            )

            if ftype == "DemandNode":
                out.append((node, None))
                continue

            out.append((
                node,
                IRResource(
                    resource_id=oid,
                    flow_node_id=oid,
                    energy_model=self._energy_model(oid, r),
                    process_behavior_model=self._process_model(oid, r),
                    transport_behavior_model=self._transport_model(oid, r),
                    reliability_model=self._reliability_model(oid, r),
                    inventory_model=self._inventory_model(oid, r),
                    attributes={"source_sheet": "resources"},
                ),
            ))

        return out

    def _energy_model(self, oid: str, r: Dict[str, Any]) -> IREnergyModel:
        wp = _float(r.get("working_power_kw"))
        wait = _float(r.get("waiting_power_kw"))
        trans = _float(r.get("transition_energy_per_event"))

        facts: List[IRParameterFact] = []
        if wp is not None:
            facts.append(self._num(oid, "working_power_kw", "EnergyParameterFact", "WorkingPower", "kW", wp, "resources"))
        if wait is not None:
            facts.append(self._num(oid, "waiting_power_kw", "EnergyParameterFact", "WaitingPower", "kW", wait, "resources"))
        if trans is not None:
            facts.append(self._num(oid, "transition_energy_per_event", "EnergyParameterFact", "TransitionEnergyPerEvent", "kJ/event", trans, "resources"))

        if wp is not None and wait is not None and trans is not None:
            kind = "TransitionAugmentedStateBasedEnergyModel"
        elif wp is not None and wait is not None:
            kind = "StateBasedEnergyModel"
        elif wp is not None and wait is None and trans is None:
            kind = "ConstantPowerEnergyModel"
        elif wp is None and wait is None and trans is None:
            kind = "NegligibleEnergyModel"
        else:
            raise ValueError(f"{oid}: invalid energy parameter combination")

        return IREnergyModel(f"{oid}_EnergyModel", kind, facts)  # type: ignore[arg-type]

    def _process_model(self, oid: str, r: Dict[str, Any]) -> Optional[IRProcessBehaviorModel]:
        pt = _float(r.get("process_time_s"))
        if pt is None:
            return None

        return IRProcessBehaviorModel(
            model_id=f"{oid}_ProcessBehaviorModel",
            processing_time_model=IRProcessingTimeModel(
                model_id=f"{oid}_ProcessingTimeModel",
                parameter_facts=[
                    self._num(oid, "process_time_s", "ProcessParameterFact", "ProcessingTime", "s", pt, "resources")
                ],
            ),
            setup_time_model=self._setup_model(oid),
        )

    def _setup_model(self, oid: str) -> Optional[IRSetupTimeModel]:
        rows = [r for r in self.setup_times if _text(r.get("owner_id")) == oid]
        facts: List[IRParameterFact] = []

        for i, r in enumerate(rows, start=1):
            val = _float(r.get("setup_time_s"))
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
                from_product_variant_id=_text(r.get("from_product_variant_id")) or None,
                to_product_variant_id=_text(r.get("to_product_variant_id")) or None,
                attributes={"owner_id": oid, "source_sheet": "setup_times_long"},
            ))

        if not facts:
            return None

        kind = "SequenceDependentSetupTimeModel" if any(f.from_product_variant_id or f.to_product_variant_id for f in facts) else "ConstantSetupTimeModel"
        return IRSetupTimeModel(f"{oid}_SetupTimeModel", kind, facts)  # type: ignore[arg-type]

    def _transport_model(self, oid: str, r: Dict[str, Any]) -> Optional[IRTransportBehaviorModel]:
        speed = _float(r.get("speed_m_s"))
        length = _float(r.get("length_m"))
        if speed is None and length is None:
            return None
        if speed is None or length is None:
            raise ValueError(f"{oid}: speed_m_s and length_m must appear together")

        return IRTransportBehaviorModel(
            model_id=f"{oid}_TransportBehaviorModel",
            parameter_facts=[
                self._num(oid, "speed_m_s", "TransportParameterFact", "TransportSpeed", "m/s", speed, "resources"),
                self._num(oid, "length_m", "TransportParameterFact", "TransportLength", "m", length, "resources"),
            ],
        )

    def _reliability_model(self, oid: str, r: Dict[str, Any]) -> Optional[IRReliabilityModel]:
        av = _float(r.get("availability_pct"))
        mttr = _float(r.get("mttr_s"))

        if av is None and mttr is None:
            return None

        if av is None or mttr is None:
            raise ValueError(f"{oid}: availability_pct and mttr_s must appear together")

        if not (0.0 < av <= 100.0):
            raise ValueError(f"{oid}: availability_pct must be in (0, 100], got {av}")

        if mttr <= 0.0:
            raise ValueError(f"{oid}: mttr_s must be greater than 0 seconds, got {mttr}")

        return IRReliabilityModel(
            model_id=f"{oid}_ReliabilityModel",
            parameter_facts=[
                self._num(oid, "availability_pct", "ReliabilityParameterFact", "Availability", "%", av, "resources"),
                self._num(oid, "mttr_s", "ReliabilityParameterFact", "MeanTimeToRepair", "s", mttr, "resources"),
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

    def _demand_nodes(self, ir: ScenarioIR) -> List[IRFlowNode]:
        existing = set(ir.flow_node_map())
        out: List[IRFlowNode] = []
        for r in self.demand_policies:
            nid = _text(r.get("demand_node_id"))
            if nid and nid not in existing:
                out.append(IRFlowNode(nid, "DemandNode", attributes={"source_sheet": "demand_policies"}))
                existing.add(nid)
        return out

    def _edges(self) -> List[IRFlowEdge]:
        out: List[IRFlowEdge] = []

        for r in self.flow_edges:
            raw_relation = _text(r.get("relation_type"))
            relation_map = {
                "feedsInto": "feeds_into",
                "feeds_into": "feeds_into",
            }

            rel = relation_map.get(raw_relation)
            if rel != "feeds_into":
                raise ValueError(f"Unsupported flow relation: {raw_relation!r}")

            out.append(
                IRFlowEdge(
                    src_node_id=_text(r.get("source_node_id")),
                    dst_node_id=_text(r.get("target_node_id")),
                    relation="feeds_into",
                    attributes={
                        "edge_id": _text(r.get("edge_id")),
                        "source_sheet": "flow_edges",
                    },
                )
            )

        return out

    def _parallel_members(self) -> set[str]:
        return {_text(r.get("member_id")) for r in self.parallel_groups if _text(r.get("member_id"))}

    def _stages(self) -> List[IRProcessStage]:
        out: List[IRProcessStage] = []
        groups: Dict[str, Dict[str, Any]] = {}

        for r in self.parallel_groups:
            gid = _text(r.get("group_id"))
            mid = _text(r.get("member_id"))
            ptype = _text(r.get("stage_process_type"))
            if not gid or not mid:
                continue
            if ptype not in STAGE_PROCESS_TYPES:
                raise ValueError(f"{gid}: invalid stage_process_type={ptype!r}")

            g = groups.setdefault(gid, {"members": [], "ptype": ptype, "stage_id": _stage_id(gid)})
            if g["ptype"] != ptype:
                raise ValueError(f"{gid}: inconsistent stage_process_type")
            g["members"].append(mid)

        for gid, g in sorted(groups.items()):
            out.append(IRProcessStage(
                stage_id=g["stage_id"],
                stage_structure_type="ParallelStage",
                stage_process_type=g["ptype"],  # type: ignore[arg-type]
                member_resource_ids=sorted(set(g["members"])),
                attributes={"source_sheet": "parallel_groups", "group_id": gid},
            ))

        parallel = self._parallel_members()
        for r in self.resources:
            oid = _text(r.get("object_id"))
            if not oid or oid in parallel or _text(r.get("flow_node_type")) != "ActivityNode":
                continue
            ptype = _text(r.get("stage_process_type"))
            if ptype not in STAGE_PROCESS_TYPES:
                raise ValueError(f"{oid}: invalid stage_process_type={ptype!r}")
            out.append(IRProcessStage(
                stage_id=_stage_id(oid),
                stage_structure_type="AtomicStage",
                stage_process_type=ptype,  # type: ignore[arg-type]
                member_resource_ids=[oid],
                attributes={"source_sheet": "resources"},
            ))

        return out

    def _single_policy_id(self) -> str:
        ids = sorted({_text(r.get("policy_id")) for r in self.demand_policies if _text(r.get("policy_id"))})
        if len(ids) != 1:
            raise ValueError("This extractor expects exactly one demand policy when demand_variants has no policy_id.")
        return ids[0]

    def _variants_by_policy(self) -> Dict[str, List[str]]:
        pid = self._single_policy_id()
        vals = sorted({_text(r.get("product_variant_id")) for r in self.demand_variants if _text(r.get("product_variant_id"))})
        return {pid: vals}

    def _variants(self) -> List[IRProductVariant]:
        return [
            IRProductVariant(v, attributes={"source_sheet": "demand_variants"})
            for v in self._variants_by_policy()[self._single_policy_id()]
        ]

    def _fulfillment_states(self) -> List[IRFulfillmentState]:
        by_policy = self._variants_by_policy()
        out: List[IRFulfillmentState] = []
        for r in self.demand_policies:
            pid = _text(r.get("policy_id"))
            sid = _text(r.get("fulfillment_state_id"))
            out.append(IRFulfillmentState(
                state_id=sid,
                variant_states=[
                    IRVariantFulfillmentState(f"{sid}_{_safe(v)}", v)
                    for v in by_policy.get(pid, [])
                ],
                attributes={"source_sheet": "demand_policies", "policy_id": pid},
            ))
        return out

    def _demand_policy_objects(self) -> List[IRDemandPolicy]:
        pid = self._single_policy_id()
        demand_facts: List[IRParameterFact] = []

        for r in self.demand_variants:
            variant_id = _text(r.get("product_variant_id"))
            if not variant_id:
                continue

            quantity = _float(r.get("average_demand_quantity_per_interval"))
            if quantity is None:
                raise ValueError(f"{variant_id}: average_demand_quantity_per_interval is required")

            demand_facts.append(
                IRParameterFact(
                    fact_id=f"{pid}_{_safe(variant_id)}_AverageDemandQuantityFact",
                    parameter_fact_class="DemandParameterFact",
                    parameter_type="AverageDemandQuantity",
                    numeric_value=float(quantity),
                    unit=_text(r.get("unit"), "parts/interval"),
                    is_locked=self._locked(variant_id, "average_demand_quantity_per_interval"),
                    source_ref_id="demand_variants",
                    product_variant_id=variant_id,
                    attributes={
                        "source_sheet": "demand_variants",
                        "source_column": "average_demand_quantity_per_interval",
                    },
                )
            )

        out: List[IRDemandPolicy] = []
        for r in self.demand_policies:
            policy_id = _text(r.get("policy_id"))

            demand_interval_s = _float(r.get("demand_interval_s"))
            if demand_interval_s is None or demand_interval_s <= 0:
                raise ValueError(f"{policy_id}: demand_interval_s must be greater than 0")

            facts = [
                self._num(policy_id, "variation_min_factor", "DemandParameterFact", "DemandVariationMinFactor", "ratio", float(_float(r.get("variation_min_factor")) or 1.0), "demand_policies"),
                self._num(policy_id, "variation_max_factor", "DemandParameterFact", "DemandVariationMaxFactor", "ratio", float(_float(r.get("variation_max_factor")) or 1.0), "demand_policies"),
                self._bool_fact(policy_id, "backlog_allowed", "BacklogAllowed", _bool(r.get("backlog_allowed")), "demand_policies"),
                self._bool_fact(policy_id, "must_eventually_fulfill", "MustEventuallyFulfill", _bool(r.get("must_eventually_fulfill")), "demand_policies"),
                *demand_facts,
            ]
            out.append(IRDemandPolicy(
                policy_id=policy_id,
                demand_node_id=_text(r.get("demand_node_id")),
                fulfilled_from_node_id=_text(r.get("fulfilled_from_node_id")),
                delivered_to_node_id=_text(r.get("delivered_to_node_id")),
                fulfillment_state_id=_text(r.get("fulfillment_state_id")),
                frequency=_text(r.get("frequency"), "periodic"),
                demand_interval_s=demand_interval_s,
                applies_to_product_variant_ids=self._variants_by_policy().get(policy_id, []),
                parameter_facts=facts,
                attributes={"source_sheet": "demand_policies"},
            ))
        return out

    def _defect_policy_objects(self) -> List[IRDefectPolicy]:
        out: List[IRDefectPolicy] = []
        for r in self.defect_rules:
            pid = _text(r.get("defect_policy_id"))
            rate = _float(r.get("defect_rate"))
            if rate is None:
                raise ValueError(f"{pid}: defect_rate is required")
            out.append(IRDefectPolicy(
                policy_id=pid,
                stage_id=_text(r.get("stage_id")),
                routes_defective_output_to_node_id=_text(r.get("routes_defective_output_to")),
                parameter_facts=[
                    self._num(pid, "defect_rate", "QualityParameterFact", "DefectRate", "ratio", rate, "defect_rules")
                ],
                attributes={"source_sheet": "defect_rules", "source_node_id": _text(r.get("source_node_id"))},
            ))
        return out

    def _calendar_policy_objects(self, ir: ScenarioIR) -> List[IRProductionCalendarPolicy]:
        groups: Dict[str, List[Dict[str, Any]]] = {}
        for r in self.production_calendar:
            groups.setdefault(_text(r.get("calendar_id")), []).append(r)

        stage_ids = set(ir.process_stage_map())
        out: List[IRProductionCalendarPolicy] = []
        for cid, rows in sorted(groups.items()):
            entries: List[IRScheduleEntry] = []
            targets: set[str] = set()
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
                target = _text(r.get("applies_to_stage_id"))
                if not target or target.upper() == "ALL":
                    targets.update(stage_ids)
                else:
                    targets.update(_split(target))
            out.append(IRProductionCalendarPolicy(
                policy_id=cid,
                schedule_entries=entries,
                applies_to_stage_ids=sorted(targets),
                attributes={"source_sheet": "production_calendar"},
            ))
        return out

    def _attach_policy_ids(self, ir: ScenarioIR) -> None:
        calendar_by_stage = {
            stage_id: p.policy_id
            for p in ir.production_calendar_policies
            for stage_id in p.applies_to_stage_ids
        }
        defect_by_stage = {
            p.stage_id: p.policy_id
            for p in ir.defect_policies
            if p.stage_id
        }
        for s in ir.process_stages:
            s.production_calendar_policy_id = calendar_by_stage.get(s.stage_id)
            s.defect_policy_id = defect_by_stage.get(s.stage_id)


def extract_parameter_ir(scenario: Dict[str, Any]) -> ScenarioIR:
    return ParameterIRExtractor(scenario).extract()