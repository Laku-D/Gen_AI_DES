from __future__ import annotations

from pathlib import Path
from typing import Optional

from rdflib import Graph, Literal, Namespace
from rdflib.namespace import RDF, RDFS, XSD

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


KG = Namespace("http://example.org/kg#")
SCN = Namespace("http://example.org/cfs#")  # 先保持现有 URI 基底不变，后续再统一重命名


class RDFGraphBuilder:
    """
    Clean IR -> RDF compiler.

    Responsibilities:
    - consume canonical ScenarioIR
    - emit one clean semantic RDF graph
    - avoid scenario-specific extraction logic
    - avoid legacy-compatible duplicate triples
    """

    def __init__(self, output_path: Optional[str | Path] = None) -> None:
        self.project_root = Path(__file__).resolve().parents[2]
        self.output_path = (
            Path(output_path)
            if output_path is not None
            else self.project_root / "kg" / "models" / "scenario_graph.ttl"
        )

        self.graph = Graph()
        self.graph.bind("kg", KG)
        self.graph.bind("scn", SCN)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def build_from_ir(self, ir: ScenarioIR) -> Graph:
        ir.validate()

        self.graph = Graph()
        self.graph.bind("kg", KG)
        self.graph.bind("scn", SCN)

        # --------------------------------------------------------------
        # Source refs
        # --------------------------------------------------------------
        for source_ref in ir.source_refs:
            self._emit_source_ref(source_ref)

        # --------------------------------------------------------------
        # Nodes
        # --------------------------------------------------------------
        for node in ir.nodes:
            self._emit_node(node)

        # --------------------------------------------------------------
        # Parallel groups
        # --------------------------------------------------------------
        for group in ir.parallel_groups:
            self._emit_parallel_group(group)

        # --------------------------------------------------------------
        # Timetables
        # --------------------------------------------------------------
        for timetable in ir.timetables:
            self._emit_timetable(timetable)

        # --------------------------------------------------------------
        # Demand policies
        # --------------------------------------------------------------
        for policy in ir.demand_policies:
            self._emit_demand_policy(policy)

        # --------------------------------------------------------------
        # Edges
        # --------------------------------------------------------------
        for edge in ir.edges:
            self._emit_edge(ir, edge)

        return self.graph

    def save(self, output_path: Optional[str | Path] = None) -> Path:
        target = Path(output_path) if output_path is not None else self.output_path
        target.parent.mkdir(parents=True, exist_ok=True)
        self.graph.serialize(destination=str(target), format="turtle")
        return target

    # ------------------------------------------------------------------
    # Emitters
    # ------------------------------------------------------------------
    def _emit_source_ref(self, source_ref: IRSourceRef) -> None:
        uri = SCN[f"SOT_{source_ref.source_id}"]

        self._add(uri, RDF.type, KG.SourceOfTruth)
        self._add(uri, KG.objectName, Literal(f"SOT_{source_ref.source_id}"))
        self._add(uri, KG.sourceType, Literal(source_ref.source_type))

        if source_ref.source_path:
            self._add(uri, KG.sourcePath, Literal(source_ref.source_path))

        if source_ref.source_field:
            self._add(uri, KG.sourceField, Literal(source_ref.source_field))

        if source_ref.note:
            self._add(uri, RDFS.comment, Literal(source_ref.note))

    def _emit_node(self, node: IRNode) -> None:
        uri = SCN[node.node_id]

        self._add(uri, RDF.type, KG[node.semantic_type])
        self._add(uri, KG.objectName, Literal(node.node_id))

        if node.is_machine_like is not None:
            self._add(
                uri,
                KG.isMachineLike,
                Literal(bool(node.is_machine_like), datatype=XSD.boolean),
            )

        if node.capability_profile:
            self._add(uri, KG.hasCapabilityProfile, KG[node.capability_profile])

        if node.energy_model:
            self._add(uri, KG.hasEnergyModel, KG[node.energy_model])

        for label in node.labels:
            if label:
                self._add(uri, RDFS.label, Literal(label))

        for key, value in node.attributes.items():
            if value is None:
                continue
            # 不把任意 attributes 全部发射成 RDF property，避免 schema 污染
            # 这里只把一个通用注释保留给调试用途
            if key == "description":
                self._add(uri, RDFS.comment, Literal(str(value)))

        for fact in node.parameter_facts:
            self._emit_parameter_fact(node.node_id, fact)

    def _emit_parameter_fact(self, owner_node_id: str, fact: IRParameterFact) -> None:
        fact_uri = SCN[f"{owner_node_id}__{fact.name}"]

        self._add(fact_uri, RDF.type, KG.ParameterFact)
        self._add(fact_uri, KG.parameterName, Literal(fact.name))
        self._add(
            fact_uri,
            KG.parameterValue,
            Literal(float(fact.value), datatype=XSD.double),
        )

        if fact.unit:
            self._add(fact_uri, KG.parameterUnit, Literal(fact.unit))

        self._add(
            fact_uri,
            KG.isLocked,
            Literal(bool(fact.locked), datatype=XSD.boolean),
        )

        if fact.source_ref is not None:
            if fact.source_ref.source_field:
                self._add(
                    fact_uri,
                    KG.sourceField,
                    Literal(fact.source_ref.source_field),
                )
            self._add(
                fact_uri,
                KG.hasSourceOfTruth,
                SCN[f"SOT_{fact.source_ref.source_id}"],
            )

        self._add(SCN[owner_node_id], KG.hasParameterFact, fact_uri)

    def _emit_parallel_group(self, group: IRParallelGroup) -> None:
        group_uri = SCN[group.group_id]

        # group node 本身通常也已在 IR.nodes 中，但重复发射 rdf:type 无副作用
        self._add(group_uri, RDF.type, KG.ParallelGroup)
        self._add(group_uri, KG.objectName, Literal(group.group_id))

        if group.capability_profile:
            self._add(group_uri, KG.hasCapabilityProfile, KG[group.capability_profile])

        for member in group.members:
            self._add(group_uri, KG.hasMember, SCN[member])

    def _emit_timetable(self, timetable: IRTimetable) -> None:
        tt_uri = SCN[timetable.timetable_id]

        self._add(tt_uri, RDF.type, KG.Timetable)
        self._add(tt_uri, KG.objectName, Literal(timetable.timetable_id))

        if timetable.calendar_name:
            self._add(tt_uri, KG.calendarName, Literal(timetable.calendar_name))

        for entry in timetable.entries:
            self._emit_timetable_entry(timetable.timetable_id, entry)

        for node_id in timetable.applies_to:
            self._add(SCN[node_id], KG.hasTimetable, tt_uri)

    def _emit_timetable_entry(self, timetable_id: str, entry: IRTimetableEntry) -> None:
        entry_name = f"{timetable_id}__{entry.day_of_week}_{entry.start_minute}_{entry.end_minute}"
        entry_uri = SCN[entry_name]

        self._add(entry_uri, RDF.type, KG.ScheduleEntry)
        self._add(entry_uri, KG.objectName, Literal(entry_name))
        self._add(entry_uri, KG.dayOfWeek, Literal(entry.day_of_week))
        self._add(
            entry_uri,
            KG.startMinute,
            Literal(int(entry.start_minute), datatype=XSD.integer),
        )
        self._add(
            entry_uri,
            KG.endMinute,
            Literal(int(entry.end_minute), datatype=XSD.integer),
        )
        self._add(
            entry_uri,
            KG.isOpenWindow,
            Literal(bool(entry.is_open_window), datatype=XSD.boolean),
        )

        self._add(SCN[timetable_id], KG.hasScheduleEntry, entry_uri)

    def _emit_demand_policy(self, policy: IRDemandPolicy) -> None:
        policy_uri = SCN[policy.policy_id]
        demand_uri = SCN[policy.demand_node_id]
        fgi_uri = SCN[policy.fulfilled_from_node_id]

        self._add(policy_uri, RDF.type, KG.DemandPolicy)
        if policy.frequency.lower() == "weekly":
            self._add(policy_uri, RDF.type, KG.WeeklyDemandPolicy)

        self._add(policy_uri, KG.objectName, Literal(policy.policy_id))
        self._add(policy_uri, KG.demandFrequency, Literal(policy.frequency))
        self._add(
            policy_uri,
            KG.demandVariationMinFactor,
            Literal(float(policy.variation_min_factor), datatype=XSD.double),
        )
        self._add(
            policy_uri,
            KG.demandVariationMaxFactor,
            Literal(float(policy.variation_max_factor), datatype=XSD.double),
        )
        self._add(
            policy_uri,
            KG.backlogAllowed,
            Literal(bool(policy.backlog_allowed), datatype=XSD.boolean),
        )
        self._add(
            policy_uri,
            KG.mustEventuallyFulfill,
            Literal(bool(policy.must_eventually_fulfill), datatype=XSD.boolean),
        )

        self._add(demand_uri, KG.hasDemandPolicy, policy_uri)
        self._add(demand_uri, KG.fulfillsDemandFrom, fgi_uri)

    def _emit_edge(self, ir: ScenarioIR, edge: IREdge) -> None:
        src = SCN[edge.src]
        dst = SCN[edge.dst]

        if edge.relation == "feeds_into":
            self._add(src, KG.feedsInto, dst)

            # optional semantic convenience edges
            if self._node_is_machine_like(ir, edge.src):
                self._add(src, KG.producesTo, dst)
            if self._node_is_machine_like(ir, edge.dst):
                self._add(dst, KG.consumesFrom, src)

        elif edge.relation == "side_input":
            self._add(dst, KG.consumesFrom, src)

        elif edge.relation == "fulfilled_from":
            self._add(src, KG.fulfillsDemandFrom, dst)

        elif edge.relation == "applies_timetable_to":
            self._add(src, KG.hasTimetable, dst)

        elif edge.relation == "member_of_parallel_group":
            self._add(SCN[edge.dst], KG.hasMember, SCN[edge.src])

        elif edge.relation == "controls_demand_for":
            self._add(src, KG.controlsDemandFor, dst)

        elif edge.relation == "custom":
            kind = edge.attributes.get("kind", "")
            if kind == "defect_scrap":
                self._add(src, KG.scrapsTo, dst)
            else:
                raise ValueError(
                    f"Unsupported custom edge kind '{kind}' for edge {edge.src} -> {edge.dst}"
                )

        else:
            raise ValueError(
                f"Unsupported IR edge relation '{edge.relation}' for edge {edge.src} -> {edge.dst}"
            )

    # ------------------------------------------------------------------
    # Utility
    # ------------------------------------------------------------------
    def _node_is_machine_like(self, ir: ScenarioIR, node_id: str) -> bool:
        node = ir.get_node(node_id)
        return bool(node and node.is_machine_like)

    def _add(self, s, p, o) -> None:
        self.graph.add((s, p, o))