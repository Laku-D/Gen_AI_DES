from __future__ import annotations

import json
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

from rdflib import Graph


def _local(value: Any) -> str:
    if value is None:
        return ""

    text = str(value)

    if "#" in text:
        text = text.rsplit("#", 1)[-1]
    elif "/" in text:
        text = text.rsplit("/", 1)[-1]

    for prefix in (
        "Resource_",
        "Model_",
        "Fact_",
        "Policy_",
        "Variant_",
        "State_",
        "SOT_",
    ):
        if text.startswith(prefix):
            return text[len(prefix):]

    return text


def _literal(value: Any) -> Any:
    if value is None:
        return None

    py_value = value.toPython() if hasattr(value, "toPython") else value

    if isinstance(py_value, float):
        return py_value
    if isinstance(py_value, int):
        return py_value
    if isinstance(py_value, bool):
        return py_value

    return str(py_value)


def _build_flow_adjacency(
    flow_edges: list[dict[str, str]],
) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    predecessors: dict[str, list[str]] = {}
    successors: dict[str, list[str]] = {}

    for edge in flow_edges:
        src = str(edge.get("src", "")).strip()
        dst = str(edge.get("dst", "")).strip()

        if not src or not dst:
            continue

        successors.setdefault(src, [])
        predecessors.setdefault(dst, [])

        if dst not in successors[src]:
            successors[src].append(dst)

        if src not in predecessors[dst]:
            predecessors[dst].append(src)

    for node in successors:
        successors[node] = sorted(successors[node])

    for node in predecessors:
        predecessors[node] = sorted(predecessors[node])

    return predecessors, successors


def _resolve_process_stage_boundaries(
    process_stages: list[dict[str, Any]],
    flow_edges: list[dict[str, str]],
) -> list[dict[str, Any]]:
    """
    Fill missing input_nodes/output_nodes in process_stages deterministically.

    Boundary semantics:
    - Explicit stage boundaries are authoritative.
    - Passive upstream nodes are consumed directly.
    - If an upstream node is itself an executable stage member, the current stage
      consumes from its own member boundary store.
    - If a member is used as an explicit input/output boundary of another stage,
      preserve that boundary to support group-level stages such as parallel stages.
    """
    predecessors, successors = _build_flow_adjacency(flow_edges)

    executable_members: set[str] = {
        str(member)
        for stage in process_stages
        for member in (stage.get("members", []) or [])
    }

    explicit_input_boundaries: set[str] = set()
    explicit_output_boundaries: set[str] = set()

    for stage in process_stages:
        for node in stage.get("input_nodes", []) or []:
            explicit_input_boundaries.add(str(node))
        for node in stage.get("output_nodes", []) or []:
            explicit_output_boundaries.add(str(node))

    resolved_stages: list[dict[str, Any]] = []

    for stage in process_stages:
        resolved = dict(stage)

        original_input_nodes = list(resolved.get("input_nodes", []) or [])
        original_output_nodes = list(resolved.get("output_nodes", []) or [])
        input_nodes = list(original_input_nodes)
        output_nodes = list(original_output_nodes)

        members = list(resolved.get("members", []) or [])
        structure_type = resolved.get("stage_structure_type")

        can_infer = structure_type == "AtomicStage" and len(members) == 1

        if can_infer:
            member = str(members[0])
            raw_inputs = list(predecessors.get(member, []))
            raw_outputs = list(successors.get(member, []))

            if not input_nodes:
                if member in explicit_output_boundaries:
                    # Example: a parallel group outputs to this member boundary.
                    # The atomic stage should consume from that boundary store.
                    input_nodes = [member]
                elif any(src in executable_members for src in raw_inputs):
                    # If the upstream node is another executable stage member,
                    # that upstream stage outputs into this member boundary store.
                    input_nodes = [member]
                else:
                    # Passive/source/inventory upstream nodes are consumed directly.
                    input_nodes = raw_inputs

            if not output_nodes:
                if member in explicit_input_boundaries:
                    # Example: this member is the input boundary of a group stage.
                    # The atomic stage should output to that boundary store.
                    output_nodes = [member]
                else:
                    output_nodes = raw_outputs

        resolved["input_nodes"] = input_nodes
        resolved["output_nodes"] = output_nodes

        if original_input_nodes or original_output_nodes:
            if input_nodes == original_input_nodes and output_nodes == original_output_nodes:
                resolved["boundary_source"] = "explicit"
            else:
                resolved["boundary_source"] = "explicit_plus_inferred_from_flow_edges"
        elif input_nodes or output_nodes:
            resolved["boundary_source"] = "inferred_from_flow_edges"
        else:
            resolved["boundary_source"] = "unresolved"

        resolved_stages.append(resolved)

    return sorted(resolved_stages, key=lambda x: x["stage_id"])


class SPARQLViewCompiler:
    def __init__(self, data_graph_path: str | Path) -> None:
        self.data_graph_path = Path(data_graph_path).resolve()
        if not self.data_graph_path.exists():
            raise FileNotFoundError(f"RDF graph not found: {self.data_graph_path}")

        self.graph = Graph()
        self.graph.parse(str(self.data_graph_path), format="turtle")

    def compile_builder_input(self) -> dict[str, Any]:
        flow_edges = self.flow_edges()
        process_stages = self.process_stages()

        process_stages = _resolve_process_stage_boundaries(
            process_stages=process_stages,
            flow_edges=flow_edges,
        )

        resource_parameters = self.resource_parameters()
        demand_policies = self.demand_policies()
        defect_policies = self.defect_policies()
        production_calendar = self.production_calendar()

        # ── Annotate each resource with its FlowNodeType ─────────────────────
        # Builder uses this to decide: ActivityNode → worker process;
        # InventoryNode → simpy.Store (instant) or DelayedBuffer (process_time_s > 0).
        stage_members: set[str] = {
            member
            for stage in process_stages
            for member in (stage.get("members") or [])
        }
        for rid, item in resource_parameters.items():
            if rid in stage_members:
                item["flow_node_type"] = "ActivityNode"
            elif "StorageCapacity" in (item.get("parameters") or {}):
                item["flow_node_type"] = "InventoryNode"
            else:
                item["flow_node_type"] = "Unknown"

        return {
            "source_graph": str(self.data_graph_path),
            "ordered_topology": self.ordered_topology(flow_edges),
            "flow_edges": flow_edges,
            "process_stages": process_stages,
            "resource_parameters": resource_parameters,
            "inventory_nodes": self.inventory_nodes(resource_parameters),
            "parallel_groups": self.parallel_groups(process_stages),
            "demand_policies": demand_policies,
            "defect_policies": defect_policies,
            "production_calendar": production_calendar,
        }

    def flow_edges(self) -> list[dict[str, str]]:
        query = """
        PREFIX kg: <http://example.org/kg#>

        SELECT ?src ?dst
        WHERE {
            ?src kg:feedsInto ?dst .
        }
        """

        rows = []
        for row in self.graph.query(query):
            rows.append(
                {
                    "src": _local(row.src),
                    "dst": _local(row.dst),
                }
            )

        return sorted(rows, key=lambda x: (x["src"], x["dst"]))

    def ordered_topology(self, flow_edges: list[dict[str, str]]) -> list[str]:
        outgoing = defaultdict(list)
        incoming_count = defaultdict(int)
        nodes = set()

        for edge in flow_edges:
            src = edge["src"]
            dst = edge["dst"]
            outgoing[src].append(dst)
            incoming_count[dst] += 1
            nodes.add(src)
            nodes.add(dst)

        for node in nodes:
            incoming_count.setdefault(node, 0)

        queue = deque(sorted([node for node, count in incoming_count.items() if count == 0]))
        ordered = []

        while queue:
            node = queue.popleft()
            ordered.append(node)

            for dst in sorted(outgoing.get(node, [])):
                incoming_count[dst] -= 1
                if incoming_count[dst] == 0:
                    queue.append(dst)

        remaining = sorted(nodes - set(ordered))
        return ordered + remaining

    def process_stages(self) -> list[dict[str, Any]]:
        query = """
        PREFIX kg: <http://example.org/kg#>

        SELECT ?stage ?structureType ?processType ?member ?inputNode ?outputNode
        WHERE {
            ?stage a kg:ProcessStage .
            OPTIONAL { ?stage kg:hasStageStructureType ?structureType . }
            OPTIONAL { ?stage kg:hasStageProcessType ?processType . }
            OPTIONAL { ?stage kg:hasStageMember ?member . }
            OPTIONAL { ?stage kg:hasStageInputNode ?inputNode . }
            OPTIONAL { ?stage kg:hasStageOutputNode ?outputNode . }
        }
        """

        stages: dict[str, dict[str, Any]] = {}

        for row in self.graph.query(query):
            stage_id = _local(row.stage)

            item = stages.setdefault(
                stage_id,
                {
                    "stage_id": stage_id,
                    "stage_structure_type": _local(row.structureType),
                    "stage_process_type": _local(row.processType),
                    "members": set(),
                    "input_nodes": set(),
                    "output_nodes": set(),
                },
            )

            if row.member:
                item["members"].add(_local(row.member))
            if row.inputNode:
                item["input_nodes"].add(_local(row.inputNode))
            if row.outputNode:
                item["output_nodes"].add(_local(row.outputNode))

        result = []
        for item in stages.values():
            item["members"] = sorted(item["members"])
            item["input_nodes"] = sorted(item["input_nodes"])
            item["output_nodes"] = sorted(item["output_nodes"])
            result.append(item)

        return sorted(result, key=lambda x: x["stage_id"])

    def resource_parameters(self) -> dict[str, dict[str, Any]]:
        query = """
        PREFIX kg: <http://example.org/kg#>

        SELECT ?resource ?flowNode ?energyModelType ?param ?paramType ?num ?bool ?str ?unit ?locked
        WHERE {
            ?resource a kg:Resource .
            ?resource kg:realizesFlowNode ?flowNode .

            OPTIONAL {
                ?resource kg:hasEnergyModel ?energyModel .
                ?energyModel a ?energyModelType .
                FILTER(?energyModelType IN (
                    kg:NegligibleEnergyModel,
                    kg:ConstantPowerEnergyModel,
                    kg:StateBasedEnergyModel,
                    kg:TransitionAugmentedStateBasedEnergyModel
                ))
            }

            ?resource ?modelPredicate ?model .
            VALUES ?modelPredicate {
                kg:hasEnergyModel
                kg:hasProcessBehaviorModel
                kg:hasTransportBehaviorModel
                kg:hasReliabilityModel
                kg:hasInventoryModel
            }

            {
                ?model kg:hasParameterFact ?param .
            }
            UNION
            {
                ?model kg:hasProcessingTimeModel ?submodel .
                ?submodel kg:hasParameterFact ?param .
            }
            UNION
            {
                ?model kg:hasSetupTimeModel ?submodel .
                ?submodel kg:hasParameterFact ?param .
            }

            ?param kg:hasParameterType ?paramType .
            OPTIONAL { ?param kg:hasNumericValue ?num . }
            OPTIONAL { ?param kg:hasBooleanValue ?bool . }
            OPTIONAL { ?param kg:hasStringValue ?str . }
            OPTIONAL { ?param kg:hasParameterUnit ?unit . }
            OPTIONAL { ?param kg:isLocked ?locked . }
        }
        """

        resources: dict[str, dict[str, Any]] = {}

        for row in self.graph.query(query):
            resource_id = _local(row.resource)

            item = resources.setdefault(
                resource_id,
                {
                    "resource_id": resource_id,
                    "flow_node": _local(row.flowNode),
                    "energy_model_type": "",   # filled from KG, not re-derived
                    "parameters": {},
                },
            )

            # energy_model_type comes directly from the KG triple
            if not item["energy_model_type"] and row.energyModelType is not None:
                item["energy_model_type"] = _local(row.energyModelType)

            param_type = _local(row.paramType)

            value = None
            if row.num is not None:
                value = _literal(row.num)
            elif row.bool is not None:
                value = _literal(row.bool)
            elif row.str is not None:
                value = _literal(row.str)

            item["parameters"][param_type] = {
                "value": value,
                "unit": _literal(row.unit),
                "is_locked": _literal(row.locked),
                "fact_id": _local(row.param),
            }

        # Default to NegligibleEnergyModel for any resource whose energy model
        # had no ParameterFacts (e.g. pure NegligibleEnergyModel resources that
        # only appear in the query via other model predicates).
        for item in resources.values():
            if not item["energy_model_type"]:
                item["energy_model_type"] = "NegligibleEnergyModel"

        return dict(sorted(resources.items()))

    def inventory_nodes(self, resource_parameters: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
        """Return InventoryNode resources (those with StorageCapacity parameter).

        Each entry includes:
        - capacity_parts   : simpy.Store capacity limit
        - process_time_s   : throughput delay in seconds (0 = instant buffer,
                             >0 = delayed/conveyor buffer → Builder uses DelayedBuffer pattern)
        """
        inventories = []

        for resource_id, item in resource_parameters.items():
            params = item.get("parameters", {})
            if "StorageCapacity" not in params:
                continue

            process_time_s = (params.get("ProcessingTime") or {}).get("value") or 0

            inventories.append(
                {
                    "resource_id": resource_id,
                    "flow_node": item["flow_node"],
                    "capacity_parts": params["StorageCapacity"]["value"],
                    "process_time_s": process_time_s,   # 0 → simpy.Store; >0 → DelayedBuffer
                }
            )

        return sorted(inventories, key=lambda x: x["resource_id"])

    def parallel_groups(self, process_stages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [
            stage
            for stage in process_stages
            if stage.get("stage_structure_type") == "ParallelStage"
        ]

    def demand_policies(self) -> list[dict[str, Any]]:
        query = """
        PREFIX kg: <http://example.org/kg#>

        SELECT ?demandNode ?policy ?fulfilledFrom ?deliveredTo ?state ?frequency ?interval ?variant ?param ?paramType ?num ?bool ?str ?unit
        WHERE {
            ?demandNode kg:hasDemandPolicy ?policy .
            OPTIONAL { ?demandNode kg:fulfilledFrom ?fulfilledFrom . }
            OPTIONAL { ?demandNode kg:deliveredTo ?deliveredTo . }
            OPTIONAL { ?demandNode kg:updatesFulfillmentState ?state . }
            OPTIONAL { ?policy kg:demandFrequency ?frequency . }
            OPTIONAL { ?policy kg:demandIntervalS ?interval . }
            OPTIONAL { ?policy kg:appliesToProductVariant ?variant . }

            OPTIONAL {
                ?policy kg:hasParameterFact ?param .
                ?param kg:hasParameterType ?paramType .
                OPTIONAL { ?param kg:hasNumericValue ?num . }
                OPTIONAL { ?param kg:hasBooleanValue ?bool . }
                OPTIONAL { ?param kg:hasStringValue ?str . }
                OPTIONAL { ?param kg:hasParameterUnit ?unit . }
            }
        }
        """

        policies: dict[str, dict[str, Any]] = {}

        for row in self.graph.query(query):
            policy_id = _local(row.policy)

            item = policies.setdefault(
                policy_id,
                {
                    "policy_id": policy_id,
                    "demand_node": _local(row.demandNode),
                    "fulfilled_from": _local(row.fulfilledFrom),
                    "delivered_to": _local(row.deliveredTo),
                    "fulfillment_state": _local(row.state),
                    "frequency": _literal(row.frequency),
                    "demand_interval_s": _literal(row.interval),
                    "variants": set(),
                    "parameters": {},
                },
            )

            if row.variant:
                item["variants"].add(_local(row.variant))

            if row.paramType:
                param_type = _local(row.paramType)

                value = None
                if row.num is not None:
                    value = _literal(row.num)
                elif row.bool is not None:
                    value = _literal(row.bool)
                elif row.str is not None:
                    value = _literal(row.str)

                item["parameters"][param_type] = {
                    "value": value,
                    "unit": _literal(row.unit),
                    "fact_id": _local(row.param),
                }

        result = []
        for item in policies.values():
            item["variants"] = sorted(item["variants"])
            result.append(item)

        return sorted(result, key=lambda x: x["policy_id"])

    def defect_policies(self) -> list[dict[str, Any]]:
        query = """
        PREFIX kg: <http://example.org/kg#>

        SELECT ?owner ?policy ?sink ?param ?paramType ?num ?bool ?str ?unit
        WHERE {
            ?owner kg:hasDefectPolicy ?policy .
            ?policy a kg:DefectPolicy .
            ?policy kg:routesDefectiveOutputTo ?sink .

            OPTIONAL {
                ?policy kg:hasParameterFact ?param .
                ?param kg:hasParameterType ?paramType .
                OPTIONAL { ?param kg:hasNumericValue ?num . }
                OPTIONAL { ?param kg:hasBooleanValue ?bool . }
                OPTIONAL { ?param kg:hasStringValue ?str . }
                OPTIONAL { ?param kg:hasParameterUnit ?unit . }
            }
        }
        """

        policies: dict[str, dict[str, Any]] = {}

        for row in self.graph.query(query):
            policy_id = _local(row.policy)

            item = policies.setdefault(
                policy_id,
                {
                    "policy_id": policy_id,
                    "owner": _local(row.owner),
                    "defective_output_to": _local(row.sink),
                    "parameters": {},
                },
            )

            if row.paramType:
                param_type = _local(row.paramType)

                value = None
                if row.num is not None:
                    value = _literal(row.num)
                elif row.bool is not None:
                    value = _literal(row.bool)
                elif row.str is not None:
                    value = _literal(row.str)

                item["parameters"][param_type] = {
                    "value": value,
                    "unit": _literal(row.unit),
                    "fact_id": _local(row.param),
                }

        return sorted(policies.values(), key=lambda x: x["policy_id"])

    def production_calendar(self) -> list[dict[str, Any]]:
        query = """
        PREFIX kg: <http://example.org/kg#>

        SELECT ?policy ?entry ?day ?start ?end ?open
        WHERE {
            ?policy a kg:ProductionCalendarPolicy .
            ?policy kg:hasScheduleEntry ?entry .
            ?entry kg:dayOfWeek ?day .
            ?entry kg:startMinute ?start .
            ?entry kg:endMinute ?end .
            ?entry kg:isOpenWindow ?open .
        }
        """

        rows = []

        for row in self.graph.query(query):
            rows.append(
                {
                    "policy_id": _local(row.policy),
                    "day_of_week": _literal(row.day),
                    "start_minute": _literal(row.start),
                    "end_minute": _literal(row.end),
                    "is_open_window": _literal(row.open),
                }
            )

        return sorted(rows, key=lambda x: (x["policy_id"], x["day_of_week"], x["start_minute"]))


def compile_builder_input_from_graph(data_graph_path: str | Path) -> dict[str, Any]:
    return SPARQLViewCompiler(data_graph_path).compile_builder_input()


def compile_intermediate_repr_from_graph(
    data_graph_path: str | Path,
    sim_settings: dict[str, Any],
) -> str:
    """
    Entry point：从 KG 图文件生成 Markdown 中间表示。

    sim_settings = {
        "simulation_time_s": 1814400,
        "warm_up_time_s":      86400,
        "replications":            1,
    }
    """
    return SPARQLViewCompiler(data_graph_path).compile_intermediate_repr(sim_settings)


def save_builder_input_json(data_graph_path: str | Path, output_path: str | Path) -> str:
    payload = compile_builder_input_from_graph(data_graph_path)

    output_path = Path(output_path).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    return str(output_path)


# ── New method injected into SPARQLViewCompiler ───────────────────────────────
# (defined here as a monkey-patch to avoid touching the class body above)

def _compile_intermediate_repr(
    self,
    sim_settings: dict[str, Any],
) -> str:
    """
    Build the six-section Markdown IR from the KG.

    Sections: Simulation Settings / Stores / Sources / Stages / Demand / WIP Stores

    sim_settings = {
        "simulation_time_s": 1814400,
        "warm_up_time_s":      86400,
        "replications":            1,
    }
    """
    bi = self.compile_builder_input()

    process_stages      = bi["process_stages"]
    resource_parameters = bi["resource_parameters"]
    flow_edges          = bi["flow_edges"]
    demand_policies     = bi["demand_policies"]
    defect_policies     = bi["defect_policies"]

    stores     = _ir_derive_stores(process_stages, resource_parameters)
    sources    = _ir_derive_sources(process_stages, resource_parameters, flow_edges)
    stage_rows = _ir_derive_stage_rows(process_stages, resource_parameters, defect_policies)

    fgi_ids = {
        pol.get("fulfilled_from")
        for pol in demand_policies
        if pol.get("fulfilled_from")
    }

    return _render_ir_markdown(
        sim_settings    = sim_settings,
        stores          = stores,
        sources         = sources,
        stage_rows      = stage_rows,
        demand_policies = demand_policies,
        fgi_ids         = fgi_ids,
    )


SPARQLViewCompiler.compile_intermediate_repr = _compile_intermediate_repr

# ══════════════════════════════════════════════════════════════════════════════
# 中间表示（Intermediate Representation）
# SPARQL 已在 compile_builder_input() 里提取了所有事实；
# 以下函数在 Python 层应用拓扑规则，输出 LLM 直接使用的 Markdown 表格。
# ══════════════════════════════════════════════════════════════════════════════

_IR_CLASS_MAP: dict[str, str] = {
    "OperationProcess":    "Operation",
    "TransportProcess":    "Transport",
    "AssemblyProcess":     "Assembly",
    "DisassemblyProcess":  "Disassembly",
}


def _ir_resolve_energy(
    energy_model_type: str,
    parameters: dict[str, Any],
) -> tuple[float, float, float]:
    """
    KG energy_model_type + 功率参数 → (working_kw, waiting_kw, transition_kj)
    LLM 只看到三个数值，不需要知道能量模型类型。
    """
    def _v(key: str) -> float:
        return float((parameters.get(key) or {}).get("value") or 0)

    wp = _v("WorkingPower")
    ip = _v("WaitingPower")
    tc = _v("TransitionEnergyPerEvent")
    em = energy_model_type or "NegligibleEnergyModel"

    if em == "NegligibleEnergyModel":
        return 0.0, 0.0, 0.0
    if em == "ConstantPowerEnergyModel":
        return wp, wp, 0.0          # working = waiting = P（覆盖所有时间）
    if em == "StateBasedEnergyModel":
        return wp, ip, 0.0
    if em == "TransitionAugmentedStateBasedEnergyModel":
        return wp, ip, tc
    return 0.0, 0.0, 0.0


def _ir_derive_stores(
    process_stages: list[dict[str, Any]],
    resource_parameters: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    """
    从 KG 拓扑派生所有需要在仿真里创建的 Python store 变量。

    规则 1  InventoryNode stores          → 来自 resource_parameters
    规则 2  AtomicStage Convention B      → output→ActivityNode（非 Transport）：member + "_out"
            ★ output→Transport 时跳过：Transport 自己创建有界 in_store，无需 handoff store
    规则 3  ParallelStage 共享输出 store  → stage_short + "_out"（同样跳过 Transport 下游）
    规则 4  EntryNode→ActivityNode source → "src_" + member，capacity=1
    """
    rp     = resource_parameters
    rp_ids = set(rp.keys())
    stores: dict[str, dict[str, Any]] = {}

    # Transport 成员集合：这些节点自己创建有界 in_store，上游不需要 handoff store
    transport_members: set[str] = {
        member
        for stage in process_stages
        if stage.get("stage_process_type") == "TransportProcess"
        for member in stage.get("members", [])
    }

    # 规则 1：InventoryNode stores
    for rid, node in rp.items():
        if node.get("flow_node_type") == "InventoryNode":
            p     = node.get("parameters", {})
            cap   = float((p.get("StorageCapacity") or {}).get("value") or float("inf"))
            delay = float((p.get("ProcessTime")     or {}).get("value") or 0)
            stores[rid] = {
                "var":      rid,
                "type":     "DelayedBuffer" if delay > 0 else "Store",
                "capacity": cap,
                "delay":    delay,
                "role":     "inventory",
            }

    # 规则 2：AtomicStage Convention B handoff stores
    # ★ 跳过下游是 TransportProcess 成员的情况（Transport 自建 in_store）
    for stage in process_stages:
        if stage["stage_structure_type"] == "ParallelStage":
            continue
        out = (stage.get("output_nodes") or [None])[0]
        if out and out in rp_ids and rp[out].get("flow_node_type") == "ActivityNode":
            if out in transport_members:
                continue                     # ★ Transport 下游：跳过
            for m in stage["members"]:
                var = m + "_out"
                stores.setdefault(var, {
                    "var": var, "type": "Store",
                    "capacity": float("inf"), "role": "handoff",
                })

    # 规则 3：ParallelStage 共享输出 store
    # ★ 同样跳过 Transport 下游
    for stage in process_stages:
        if stage["stage_structure_type"] != "ParallelStage":
            continue
        out = (stage.get("output_nodes") or [None])[0]
        if out and out in rp_ids and rp[out].get("flow_node_type") == "ActivityNode":
            if out in transport_members:
                continue                     # ★ Transport 下游：跳过
            short = stage["stage_id"].replace("Stage_", "")
            var   = short + "_out"
            stores.setdefault(var, {
                "var": var, "type": "Store",
                "capacity": float("inf"), "role": "parallel_output",
            })

    # 规则 4：EntryNode→ActivityNode source stores（capacity=1，提供背压）
    for stage in process_stages:
        for in_node in (stage.get("input_nodes") or []):
            if in_node not in rp_ids:                   # EntryNode
                for m in stage["members"]:
                    if rp.get(m, {}).get("flow_node_type") == "ActivityNode":
                        var = "src_" + m
                        stores.setdefault(var, {
                            "var": var, "type": "Store",
                            "capacity": 1, "role": "source",
                        })

    return stores


def _ir_derive_sources(
    process_stages:      list[dict[str, Any]],
    resource_parameters: dict[str, Any],
    flow_edges:          list[dict[str, str]],
) -> list[dict[str, Any]]:
    """
    从 flow_edges 枚举所有 EntryNode 源，区分两种接法：
      EntryNode→InventoryNode : part_source 直接 put 进 buffer（无中间 store）
      EntryNode→ActivityNode  : part_source → capacity=1 source store → stage
    """
    rp_ids = set(resource_parameters.keys())
    seen:   set[str] = set()
    result: list[dict[str, Any]] = []

    for edge in flow_edges:
        src = edge["src"]
        dst = edge["dst"]
        if src in rp_ids or src in seen:
            continue
        seen.add(src)
        if dst not in rp_ids:
            continue

        ft = resource_parameters[dst].get("flow_node_type", "")

        if ft == "InventoryNode":
            result.append({
                "source_name": src,
                "pattern":     "EntryNode→InventoryNode",
                "src_var":     None,    # 无中间 store
                "out_store":   dst,
                "interval_s":  1.0,
            })

        elif ft == "ActivityNode":
            # 找到哪个 stage 的 member 是 dst
            for stage in process_stages:
                if dst in stage["members"]:
                    m = stage["members"][0]
                    src_var = "src_" + m
                    result.append({
                        "source_name": src,
                        "pattern":     "EntryNode→ActivityNode",
                        "src_var":     src_var,
                        "out_store":   src_var,
                        "interval_s":  1.0,
                    })
                    break

    return sorted(result, key=lambda x: x["source_name"])


def _ir_get_in_store(
    stage:               dict[str, Any],
    member:              str,
    rp:                  dict[str, Any],
    pg_member_to_pg_out: dict[str, str],
) -> Any:
    """
    推断 stage member 的 in_store Python 变量名。

    情形 A  post-parallel（OP80 型）：all input_nodes 是 PG 成员
    情形 B  Assembly：多个 InventoryNode 输入 → 列表
    情形 C  单输入：EntryNode / InventoryNode / ActivityNode
    """
    in_nodes = stage.get("input_nodes") or []
    rp_ids   = set(rp.keys())

    # 情形 A
    if len(in_nodes) > 1 and all(n in pg_member_to_pg_out for n in in_nodes):
        return pg_member_to_pg_out[in_nodes[0]]

    # 情形 B
    if len(in_nodes) > 1:
        return list(in_nodes)

    # 情形 C
    in_node = in_nodes[0] if in_nodes else None
    if in_node is None:
        return None
    if in_node not in rp_ids:                               # EntryNode
        return "src_" + member
    ft = rp[in_node].get("flow_node_type", "")
    if ft == "InventoryNode":
        return in_node
    if ft == "ActivityNode":
        return in_node + "_out"
    return in_node


def _ir_get_out_store(
    stage:             dict[str, Any],
    member:            str,
    rp:                dict[str, Any],
    transport_members: set[str] | None = None,
) -> Any:
    """
    推断 stage member 的 out_store Python 变量名。

    Disassembly  → 列表
    InventoryNode 输出 → 直接用节点名
    ActivityNode 输出：
      ★ TransportProcess 成员 → "{transport}.in_store"（Transport 自建有界入口）
      AtomicStage   → member + "_out"  （Convention B）
      ParallelStage → stage_short + "_out"（共享输出）
    ExitNode → SinkParts
    """
    out_nodes = stage.get("output_nodes") or []
    rp_ids    = set(rp.keys())

    if stage.get("stage_process_type") == "DisassemblyProcess":
        return [n for n in out_nodes if n in rp_ids]

    out = out_nodes[0] if out_nodes else None
    if out is None or out not in rp_ids:
        return "SinkParts"                                  # ExitNode → universal sink

    ft = rp[out].get("flow_node_type", "")
    if ft == "InventoryNode":
        return out
    if ft == "ActivityNode":
        # ★ 下游是 Transport：引用其自建的有界 in_store
        if transport_members and out in transport_members:
            return f"{out}.in_store"
        if stage["stage_structure_type"] == "ParallelStage":
            return stage["stage_id"].replace("Stage_", "") + "_out"
        return member + "_out"                              # Convention B

    return out


def _ir_derive_stage_rows(
    process_stages:      list[dict[str, Any]],
    resource_parameters: dict[str, Any],
    defect_policies:     list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """
    为每个 stage member 生成 IR 表格里的一行。
    所有值已预解析，LLM 不需要做任何推断。

    Transport 行的特殊处理：
      - in_store = None（Transport 内部自建有界 in_store，无需外部传入）
      - capacity  = capacity_parts（来自 KG StorageCapacity，控制传送带并发槽数）
      - proc_time_s → transit_s（语义更清晰）
      - 排在表格前面（LLM 必须先实例化 Transport，上游才能引用 transport.in_store）
    """
    rp = resource_parameters

    # Transport 成员集合
    transport_members: set[str] = {
        member
        for stage in process_stages
        if stage.get("stage_process_type") == "TransportProcess"
        for member in stage.get("members", [])
    }

    # PG member → 共享输出 store
    pg_member_to_pg_out: dict[str, str] = {}
    for stage in process_stages:
        if stage["stage_structure_type"] == "ParallelStage":
            short  = stage["stage_id"].replace("Stage_", "")
            pg_out = short + "_out"
            for m in stage["members"]:
                pg_member_to_pg_out[m] = pg_out

    # 缺陷率 lookup
    defect_map: dict[str, float] = {}
    for pol in defect_policies:
        owner = pol.get("owner", "")
        rate  = float((pol.get("parameters", {}).get("DefectRate") or {}).get("value") or 0)
        if rate > 0:
            defect_map[owner] = rate

    rows: list[dict[str, Any]] = []

    for stage in process_stages:
        proc_type   = stage["stage_process_type"]
        struct_type = stage["stage_structure_type"]

        for member in stage["members"]:
            node   = rp.get(member, {})
            params = node.get("parameters", {})
            em     = node.get("energy_model_type", "NegligibleEnergyModel")

            cls = "Operation" if struct_type == "ParallelStage" else _IR_CLASS_MAP.get(proc_type, "Operation")
            wk, ik, tj = _ir_resolve_energy(em, params)

            avail = float((params.get("Availability")     or {}).get("value") or 100.0)
            mttr  = float((params.get("MeanTimeToRepair") or {}).get("value") or 0.0)

            if proc_type == "TransportProcess":
                # ── Transport 行 ──────────────────────────────────────────────
                length    = float((params.get("TransportLength") or {}).get("value") or 0)
                speed     = float((params.get("TransportSpeed")  or {}).get("value") or 1)
                transit_s = round(length / max(speed, 1e-9), 2)
                capacity  = int(float((params.get("StorageCapacity") or {}).get("value") or 1))

                # 上游是 InventoryNode（如 B7）→ 直接用该 store（填名称，LLM 传 in_store=B7）
                # 上游是 ActivityNode（工站/传送带）→ 自建（填 None，LLM 不传 in_store）
                in_nodes = stage.get("input_nodes") or []
                inventory_upstream = [
                    n for n in in_nodes
                    if rp.get(n, {}).get("flow_node_type") == "InventoryNode"
                ]
                in_store_val = inventory_upstream[0] if inventory_upstream else None

                rows.append({
                    "var":              member,
                    "class":            cls,
                    "is_transport":     True,
                    "in_store":         in_store_val,
                    "out_store":        _ir_get_out_store(stage, member, rp, transport_members),
                    "proc_time_s":      None,
                    "transit_s":        transit_s,
                    "capacity":         capacity,
                    "availability_pct": avail,
                    "mttr_s":           mttr,
                    "working_kw":       wk,
                    "waiting_kw":       ik,
                    "transition_kj":    tj,
                    "defect_rate":      defect_map.get(member),
                })
            else:
                # ── 非 Transport 行 ──────────────────────────────────────────
                proc_time = float((params.get("ProcessingTime") or {}).get("value") or 0)
                rows.append({
                    "var":              member,
                    "class":            cls,
                    "is_transport":     False,
                    "in_store":         _ir_get_in_store(stage, member, rp, pg_member_to_pg_out),
                    "out_store":        _ir_get_out_store(stage, member, rp, transport_members),
                    "proc_time_s":      proc_time,
                    "transit_s":        None,
                    "capacity":         None,
                    "availability_pct": avail,
                    "mttr_s":           mttr,
                    "working_kw":       wk,
                    "waiting_kw":       ik,
                    "transition_kj":    tj,
                    "defect_rate":      defect_map.get(member),
                })

    # ── Transport 行拓扑排序：依赖 transport.in_store 的排在被依赖者之后 ─────
    # 构建依赖图：若 A.out_store = "B.in_store"，则 B 必须在 A 之前实例化
    transport_var_set = {r["var"] for r in rows if r["is_transport"]}
    transport_var_to_row = {r["var"]: r for r in rows if r["is_transport"]}

    successors: dict[str, list[str]] = {v: [] for v in transport_var_set}
    in_degree:  dict[str, int]       = {v: 0  for v in transport_var_set}

    for row in rows:
        if not row["is_transport"]:
            continue
        out = str(row.get("out_store", ""))
        if out.endswith(".in_store"):
            dep_var = out[: -len(".in_store")]
            if dep_var in transport_var_set:
                # dep_var 必须先于 row["var"]：dep_var → row["var"]
                successors[dep_var].append(row["var"])
                in_degree[row["var"]] += 1

    from collections import deque as _deque
    queue = _deque(sorted(v for v, d in in_degree.items() if d == 0))
    sorted_transport_vars: list[str] = []
    while queue:
        v = queue.popleft()
        sorted_transport_vars.append(v)
        for succ in sorted(successors[v]):
            in_degree[succ] -= 1
            if in_degree[succ] == 0:
                queue.append(succ)
    # 处理环（理论上不存在，保险兜底）
    for v in transport_var_set:
        if v not in sorted_transport_vars:
            sorted_transport_vars.append(v)

    transport_rows = [transport_var_to_row[v] for v in sorted_transport_vars]
    other_rows     = [r for r in rows if not r["is_transport"]]

    return transport_rows + other_rows


def _render_ir_markdown(
    sim_settings:    dict[str, Any],
    stores:          dict[str, dict[str, Any]],
    sources:         list[dict[str, Any]],
    stage_rows:      list[dict[str, Any]],
    demand_policies: list[dict[str, Any]],
    fgi_ids:         set[str],
) -> str:
    """Assemble the six-section Markdown IR string."""

    def _cap(v: float) -> str:
        return "∞" if v == float("inf") else (str(int(v)) if v == int(v) else str(v))

    lines: list[str] = []

    # ── Simulation Settings ───────────────────────────────────────────────────
    lines += [
        "# Simulation Settings",
        f"SIM_TIME = {sim_settings['simulation_time_s']}  "
        f"WARM_UP = {sim_settings['warm_up_time_s']}  "
        f"RUNS = {sim_settings['replications']}",
        "",
    ]

    # ── Stores ────────────────────────────────────────────────────────────────
    lines += [
        "# Stores",
        "| var | type | capacity | delay_s | role |",
        "|-----|------|----------|---------|------|",
    ]
    for var in sorted(stores):
        s   = stores[var]
        dly = "—" if s.get("delay", 0) == 0 else str(s["delay"])
        lines.append(f"| {var} | {s['type']} | {_cap(s['capacity'])} | {dly} | {s.get('role','')} |")
    lines.append("")

    # ── Sources ───────────────────────────────────────────────────────────────
    lines += [
        "# Sources",
        "| source_name | pattern | src_var | out_store | interval_s |",
        "|-------------|---------|---------|-----------|------------|",
    ]
    for src in sources:
        sv = src["src_var"] or "—"
        lines.append(
            f"| {src['source_name']} | {src['pattern']} | {sv} | {src['out_store']} | {src['interval_s']} |"
        )
    lines.append("")

    # ── Stages ────────────────────────────────────────────────────────────────
    lines += [
        "# Stages",
        "**Transport 行必须先于其上游工站实例化（LLM 按本表从上到下实例化）。**",
        "**Transport 行：in_store = 内部自建（无需传入）；capacity = 传送带槽数；transit_s = 过境秒数。**",
        "| var | class | in_store | out_store | proc_time_s | transit_s | capacity | availability_pct | mttr_s | working_kw | waiting_kw | transition_kj | defect_rate |",
        "|-----|-------|----------|-----------|-------------|-----------|----------|-----------------|--------|------------|------------|---------------|-------------|",
    ]
    for row in stage_rows:
        in_s   = str(row["in_store"])   if row["in_store"]   is not None else "—"
        out_s  = str(row["out_store"])  if row["out_store"]  is not None else "—"
        dr     = str(row["defect_rate"]) if row["defect_rate"] is not None else "—"
        ptime  = str(row["proc_time_s"])  if row["proc_time_s"]  is not None else "—"
        ttime  = str(row["transit_s"])    if row["transit_s"]    is not None else "—"
        cap    = str(row["capacity"])     if row["capacity"]     is not None else "—"
        lines.append(
            f"| {row['var']} | {row['class']} | {in_s} | {out_s} | "
            f"{ptime} | {ttime} | {cap} | "
            f"{row['availability_pct']} | {row['mttr_s']} | "
            f"{row['working_kw']} | {row['waiting_kw']} | {row['transition_kj']} | {dr} |"
        )
    lines.append("")

    # ── Demand ────────────────────────────────────────────────────────────────
    lines.append("# Demand")
    for pol in demand_policies:
        interval = pol.get("demand_interval_s") or 0
        qty      = float((pol.get("parameters", {}).get("AverageDemandQuantity") or {}).get("value") or 0)
        fgi      = pol.get("fulfilled_from", "")
        fgi_part = f"   fgi_store = {fgi}" if fgi else ""
        lines.append(f"interval_s = {interval}   quantity = {qty}{fgi_part}")
    lines.append("")

    # ── WIP Stores ────────────────────────────────────────────────────────────
    wip = sorted(
        var for var, s in stores.items()
        if s.get("role") == "inventory" and var not in fgi_ids
    )
    lines += [
        "# WIP Stores  (pass as inventory_stores to sample_wip_process)",
        ", ".join(wip),
    ]

    return "\n".join(lines)


