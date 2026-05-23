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

        SELECT ?resource ?flowNode ?param ?paramType ?num ?bool ?str ?unit ?locked
        WHERE {
            ?resource a kg:Resource .
            ?resource kg:realizesFlowNode ?flowNode .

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
                    "parameters": {},
                },
            )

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

        return dict(sorted(resources.items()))

    def inventory_nodes(self, resource_parameters: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
        inventories = []

        for resource_id, item in resource_parameters.items():
            params = item.get("parameters", {})
            if "StorageCapacity" in params:
                inventories.append(
                    {
                        "resource_id": resource_id,
                        "flow_node": item["flow_node"],
                        "capacity_parts": params["StorageCapacity"]["value"],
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
            ?demandNode kg:fulfilledFrom ?fulfilledFrom .
            ?demandNode kg:deliveredTo ?deliveredTo .
            ?demandNode kg:updatesFulfillmentState ?state .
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


def save_builder_input_json(data_graph_path: str | Path, output_path: str | Path) -> str:
    payload = compile_builder_input_from_graph(data_graph_path)

    output_path = Path(output_path).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    return str(output_path)