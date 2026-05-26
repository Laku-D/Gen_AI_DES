from __future__ import annotations

import re
from decimal import Decimal
from pathlib import Path
from typing import Optional

from rdflib import Graph, Literal, Namespace, URIRef
from rdflib.namespace import RDF, RDFS, XSD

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
    IRSourceRef,
    IRTransportBehaviorModel,
    IRVariantFulfillmentState,
    ScenarioIR,
)


KG = Namespace("http://example.org/kg#")
DEFAULT_SCN = Namespace("http://example.org/scenario#")


FACT_LINKS = {
    "EnergyParameterFact": KG.hasEnergyParameterFact,
    "PowerParameterFact": KG.hasEnergyParameterFact,
    "EventEnergyParameterFact": KG.hasEnergyParameterFact,
    "ProcessParameterFact": KG.hasProcessParameterFact,
    "ReliabilityParameterFact": KG.hasReliabilityParameterFact,
    "TransportParameterFact": KG.hasTransportParameterFact,
    "StorageParameterFact": KG.hasStorageParameterFact,
    "DemandParameterFact": KG.hasDemandParameterFact,
    "QualityParameterFact": KG.hasQualityParameterFact,
}


class RDFGraphBuilder:
    """Compile current ScenarioIR into production_system_ontology_v2 RDF."""

    def __init__(
        self,
        output_path: Optional[str | Path] = None,
        instance_namespace: Optional[str] = None,
    ) -> None:
        self.project_root = Path(__file__).resolve().parents[2]
        self.output_path = (
            Path(output_path)
            if output_path
            else self.project_root / "kg" / "models" / "scenario_graph.ttl"
        )
        self.instance_namespace = Namespace(instance_namespace or str(DEFAULT_SCN))
        self.graph = Graph()
        self._bind()

    def build_from_ir(self, ir: ScenarioIR) -> Graph:
        self.graph = Graph()                                      # 重建 RDF graph，避免复用旧 triples
        self._bind()                                              # 绑定 kg/scn namespace
        self._prepare_indexes(ir)                                  # 仅建立查询索引；不做额外验证

        for x in ir.source_refs:
            self._source_ref(x)
        for x in ir.product_variants:
            self._product_variant(x)
        for x in ir.flow_nodes:
            self._flow_node(x)
        for x in ir.resources:
            self._resource(x)
        for x in ir.flow_edges:
            self._flow_edge(x)
        for x in ir.process_stages:
            self._process_stage(x)
        for x in ir.fulfillment_states:
            self._fulfillment_state(x)
        for x in ir.demand_policies:
            self._demand_policy(x)
        for x in ir.defect_policies:
            self._defect_policy(x)
        for x in ir.production_calendar_policies:
            self._calendar_policy(x)

        return self.graph

    def save(self, output_path: Optional[str | Path] = None) -> Path:
        target = Path(output_path) if output_path else self.output_path
        target.parent.mkdir(parents=True, exist_ok=True)
        self.graph.serialize(destination=str(target), format="turtle")
        return target

    def _prepare_indexes(self, ir: ScenarioIR) -> None:
        """Build lookup indexes for stage-boundary triple emission.

        Prepares resource-to-node and topology maps so _stage_boundaries()
        can emit kg:hasStageInputNode / kg:hasStageOutputNode for every stage.
        Does not validate graph correctness.
        """
        self._resource_to_node = {
            resource.resource_id: resource.flow_node_id
            for resource in ir.resources
        }
        self._incoming_by_node: dict[str, list[str]] = {}
        self._outgoing_by_node: dict[str, list[str]] = {}

        for edge in ir.flow_edges:
            if edge.relation != "feeds_into":
                continue
            self._outgoing_by_node.setdefault(edge.src_node_id, []).append(edge.dst_node_id)
            self._incoming_by_node.setdefault(edge.dst_node_id, []).append(edge.src_node_id)

        # Pre-compute parallel group member node sets.
        # Used in _stage_boundaries() to detect fan-out into a parallel group:
        # when ALL outgoing nodes of a stage member belong to the same parallel group,
        # the upstream stage should output to a self-named shared handoff store
        # (e.g. stores["OP60"]) rather than to separate per-member stores.
        self._parallel_member_node_sets: list[frozenset[str]] = [
            frozenset(
                self._resource_to_node[mid]
                for mid in stage.member_resource_ids
                if mid in self._resource_to_node
            )
            for stage in ir.process_stages
            if stage.stage_structure_type == "ParallelStage"
        ]

    def _source_ref(self, x: IRSourceRef) -> None:
        u = self._sot(x.source_id)
        self._type(u, KG.SourceOfTruth)
        self._lit(u, KG.sourceType, x.source_type)
        self._lit(u, KG.sourceIdentifier, x.source_identifier)
        self._lit(u, KG.sourceLocation, x.source_location)
        if x.note:
            self._add(u, RDFS.comment, Literal(x.note))

    def _product_variant(self, x: IRProductVariant) -> None:
        u = self._variant(x.product_variant_id)
        self._type(u, KG.ProductVariant)
        self._labels(u, x.labels)

    def _flow_node(self, x: IRFlowNode) -> None:
        u = self._node(x.node_id)
        self._type(u, KG.FlowNode)
        self._type(u, KG[x.flow_node_type])
        self._labels(u, x.labels)

        if x.realized_by_resource_id:
            r = self._resource_uri(x.realized_by_resource_id)
            self._add(u, KG.isRealizedBy, r)
            self._add(r, KG.realizesFlowNode, u)

    def _resource(self, x: IRResource) -> None:
        u = self._resource_uri(x.resource_id)
        n = self._node(x.flow_node_id)

        self._type(u, KG.Resource)
        self._labels(u, x.labels)
        self._add(u, KG.realizesFlowNode, n)
        self._add(n, KG.isRealizedBy, u)

        if x.energy_model:                                            # ActivityNode 有 EnergyModel；InventoryNode 无
            self._energy_model(u, x.energy_model)

        if x.process_behavior_model:
            self._process_behavior_model(u, x.process_behavior_model)
        if x.transport_behavior_model:
            self._transport_behavior_model(u, x.transport_behavior_model)
        if x.reliability_model:
            self._reliability_model(u, x.reliability_model)
        if x.inventory_model:
            self._inventory_model(u, x.inventory_model)
        if x.production_calendar_policy_id:
            self._add(u, KG.hasProductionCalendarPolicy, self._policy(x.production_calendar_policy_id))
        if x.defect_policy_id:
            self._add(u, KG.hasDefectPolicy, self._policy(x.defect_policy_id))

    def _flow_edge(self, x: IRFlowEdge) -> None:
        if x.relation != "feeds_into":
            raise ValueError(f"Unsupported flow edge relation: {x.relation!r}")

        src = self._node(x.src_node_id)
        dst = self._node(x.dst_node_id)

        self._add(src, KG.feedsInto, dst)
        self._add(dst, KG.fedBy, src)

    def _process_stage(self, x: IRProcessStage) -> None:
        u = self._stage(x.stage_id)

        self._type(u, KG.ProcessStage)
        self._labels(u, x.labels)
        self._add(u, KG.hasStageStructureType, KG[x.stage_structure_type])
        self._add(u, KG.hasStageProcessType, KG[x.stage_process_type])

        for rid in x.member_resource_ids:
            r = self._resource_uri(rid)
            self._add(u, KG.hasStageMember, r)
            self._add(r, KG.participatesInStage, u)

        self._stage_boundaries(x)                                  # 为所有 stage 写入显式 input/output 边界三元组

        if x.production_calendar_policy_id:
            self._add(u, KG.hasProductionCalendarPolicy, self._policy(x.production_calendar_policy_id))
        if x.defect_policy_id:
            self._add(u, KG.hasDefectPolicy, self._policy(x.defect_policy_id))

    def _stage_boundaries(self, x: IRProcessStage) -> None:
        """Emit explicit kg:hasStageInputNode / kg:hasStageOutputNode for every stage.

        Applies to ALL stages (AtomicStage and ParallelStage alike).
        These triples are the authoritative boundary hints consumed by
        SPARQLViewCompiler → builder_input. Without them, sparql_views
        must guess boundaries from raw flow edges, which is fragile for
        direct ActivityNode-to-ActivityNode connections and parallel fan-out.

        Logic: for each member node, collect non-member upstream nodes as
        inputs and non-member downstream nodes as outputs.
        """
        stage_uri = self._stage(x.stage_id)
        member_node_ids = [
            self._resource_to_node[rid]
            for rid in x.member_resource_ids
            if rid in self._resource_to_node
        ]
        member_node_set = set(member_node_ids)

        input_node_ids: list[str] = []
        output_node_ids: list[str] = []

        for node_id in member_node_ids:
            for upstream_id in self._incoming_by_node.get(node_id, []):
                if upstream_id not in member_node_set and upstream_id not in input_node_ids:
                    input_node_ids.append(upstream_id)

            raw_outputs = [
                d for d in self._outgoing_by_node.get(node_id, [])
                if d not in member_node_set
            ]

            # Fan-out detection: if ALL outgoing nodes belong to the same parallel group,
            # the correct convention is a self-named shared handoff store (e.g. stores["OP60"])
            # rather than separate per-member stores (stores["OP70_1"], stores["OP70_2"], ...).
            # This ensures PG70 members can all compete on a single shared input store.
            if raw_outputs and any(
                all(d in pg for d in raw_outputs)
                for pg in self._parallel_member_node_sets
            ):
                # Self-named output: upstream stage outputs to stores[node_id]
                if node_id not in output_node_ids:
                    output_node_ids.append(node_id)
            else:
                for downstream_id in raw_outputs:
                    if downstream_id not in output_node_ids:
                        output_node_ids.append(downstream_id)

        for node_id in input_node_ids:
            self._add(stage_uri, KG.hasStageInputNode, self._node(node_id))
        for node_id in output_node_ids:
            self._add(stage_uri, KG.hasStageOutputNode, self._node(node_id))

    def _energy_model(self, owner: URIRef, x: IREnergyModel) -> None:
        u = self._model(x.model_id)
        self._type(u, KG.EnergyModel)
        self._type(u, KG[x.energy_model_type])
        self._add(owner, KG.hasEnergyModel, u)
        self._facts(u, x.parameter_facts)

    def _process_behavior_model(self, owner: URIRef, x: IRProcessBehaviorModel) -> None:
        u = self._model(x.model_id)
        self._type(u, KG.ProcessBehaviorModel)
        self._add(owner, KG.hasProcessBehaviorModel, u)

        self._processing_time_model(u, x.processing_time_model)

        if x.setup_time_model:
            self._setup_time_model(u, x.setup_time_model)

    def _processing_time_model(self, owner: URIRef, x: IRProcessingTimeModel) -> None:
        u = self._model(x.model_id)
        self._type(u, KG.ProcessingTimeModel)
        self._type(u, KG[x.processing_time_model_type])
        self._add(owner, KG.hasProcessingTimeModel, u)
        self._facts(u, x.parameter_facts)

    def _setup_time_model(self, owner: URIRef, x: IRSetupTimeModel) -> None:
        u = self._model(x.model_id)
        self._type(u, KG.SetupTimeModel)
        self._type(u, KG[x.setup_time_model_type])
        self._add(owner, KG.hasSetupTimeModel, u)
        self._facts(u, x.parameter_facts)

    def _transport_behavior_model(self, owner: URIRef, x: IRTransportBehaviorModel) -> None:
        u = self._model(x.model_id)
        self._type(u, KG.TransportBehaviorModel)
        self._type(u, KG[x.transport_behavior_model_type])
        self._add(owner, KG.hasTransportBehaviorModel, u)
        self._facts(u, x.parameter_facts)

    def _reliability_model(self, owner: URIRef, x: IRReliabilityModel) -> None:
        u = self._model(x.model_id)
        self._type(u, KG.ReliabilityModel)
        self._add(owner, KG.hasReliabilityModel, u)
        self._facts(u, x.parameter_facts)

    def _inventory_model(self, owner: URIRef, x: IRInventoryModel) -> None:
        u = self._model(x.model_id)
        self._type(u, KG.InventoryModel)
        self._add(owner, KG.hasInventoryModel, u)
        self._facts(u, x.parameter_facts)

    def _fulfillment_state(self, x: IRFulfillmentState) -> None:
        u = self._state(x.state_id)
        self._type(u, KG.FulfillmentState)

        for y in x.variant_states:
            self._variant_state(u, y)

    def _variant_state(self, owner: URIRef, x: IRVariantFulfillmentState) -> None:
        u = self._state(x.state_id)
        self._type(u, KG.VariantFulfillmentState)
        self._add(owner, KG.hasVariantFulfillmentState, u)
        self._add(u, KG.forProductVariant, self._variant(x.product_variant_id))

        for obs in x.tracked_observables:
            self._add(u, KG.tracksFulfillmentObservable, KG[obs])

    def _demand_policy(self, x: IRDemandPolicy) -> None:
        d = self._node(x.demand_node_id)
        p = self._policy(x.policy_id)

        self._type(p, KG.DemandPolicy)

        self._add(d, KG.hasDemandPolicy, p)
        self._add(d, KG.fulfilledFrom, self._node(x.fulfilled_from_node_id))
        self._add(d, KG.deliveredTo, self._node(x.delivered_to_node_id))
        self._add(d, KG.updatesFulfillmentState, self._state(x.fulfillment_state_id))
        self._lit(p, KG.demandFrequency, x.frequency)
        self._lit(p, KG.demandIntervalS, Decimal(str(x.demand_interval_s)), XSD.decimal)

        for vid in x.applies_to_product_variant_ids:
            self._add(p, KG.appliesToProductVariant, self._variant(vid))

        self._facts(p, x.parameter_facts)

    def _defect_policy(self, x: IRDefectPolicy) -> None:
        p = self._policy(x.policy_id)

        self._type(p, KG.DefectPolicy)
        self._add(p, KG.routesDefectiveOutputTo, self._node(x.routes_defective_output_to_node_id))

        if x.stage_id:
            self._add(self._stage(x.stage_id), KG.hasDefectPolicy, p)
        if x.resource_id:
            self._add(self._resource_uri(x.resource_id), KG.hasDefectPolicy, p)

        self._facts(p, x.parameter_facts)

    def _calendar_policy(self, x: IRProductionCalendarPolicy) -> None:
        p = self._policy(x.policy_id)

        self._type(p, KG.ProductionCalendarPolicy)

        for i, entry in enumerate(x.schedule_entries, start=1):
            self._schedule_entry(p, x.policy_id, i, entry)

        for sid in x.applies_to_stage_ids:
            self._add(self._stage(sid), KG.hasProductionCalendarPolicy, p)
        for rid in x.applies_to_resource_ids:
            self._add(self._resource_uri(rid), KG.hasProductionCalendarPolicy, p)

    def _schedule_entry(self, owner: URIRef, policy_id: str, i: int, x: IRScheduleEntry) -> None:
        u = self._entry(policy_id, i)

        self._type(u, KG.ScheduleEntry)
        self._lit(u, KG.dayOfWeek, x.day_of_week)
        self._lit(u, KG.startMinute, x.start_minute, XSD.integer)
        self._lit(u, KG.endMinute, x.end_minute, XSD.integer)
        self._lit(u, KG.isOpenWindow, x.is_open_window, XSD.boolean)

        self._add(owner, KG.hasScheduleEntry, u)

    def _facts(self, owner: URIRef, facts: list[IRParameterFact]) -> None:
        for fact in facts:
            self._fact(owner, fact)

    def _fact(self, owner: URIRef, x: IRParameterFact) -> None:
        if x.parameter_fact_class not in FACT_LINKS:
            raise ValueError(f"Unsupported parameter_fact_class: {x.parameter_fact_class!r}")

        value_count = sum(
            v is not None
            for v in (x.numeric_value, x.boolean_value, x.string_value)
        )
        if value_count != 1:
            raise ValueError(f"{x.fact_id}: ParameterFact must have exactly one value")

        u = self._fact_uri(x.fact_id)

        self._type(u, KG.ParameterFact)
        self._type(u, KG[x.parameter_fact_class])
        self._specialized_parameter_fact_type(u, x)                 # 根据属性类型补充更细的 ParameterFact 实体类型
        self._add(u, KG.hasParameterType, KG[x.parameter_type])

        self._add(owner, KG.hasParameterFact, u)
        self._add(owner, FACT_LINKS[x.parameter_fact_class], u)

        self._lit(u, KG.isLocked, x.is_locked, XSD.boolean)

        if x.numeric_value is not None:
            self._lit(u, KG.hasNumericValue, Decimal(str(x.numeric_value)), XSD.decimal)
        if x.boolean_value is not None:
            self._lit(u, KG.hasBooleanValue, x.boolean_value, XSD.boolean)
        if x.string_value is not None:
            self._lit(u, KG.hasStringValue, x.string_value)
        if x.unit:
            self._lit(u, KG.hasParameterUnit, x.unit)
        if x.source_ref_id:
            self._add(u, KG.hasSourceOfTruth, self._sot(x.source_ref_id))
        if x.from_product_variant_id:
            self._add(u, KG.fromProductVariant, self._variant(x.from_product_variant_id))
        if x.to_product_variant_id:
            self._add(u, KG.toProductVariant, self._variant(x.to_product_variant_id))
        if x.product_variant_id:
            if x.parameter_fact_class != "DemandParameterFact":
                raise ValueError(
                    f"{x.fact_id}: product_variant_id is only valid for DemandParameterFact"
                )
            self._add(u, KG.forDemandProductVariant, self._variant(x.product_variant_id))

    def _specialized_parameter_fact_type(self, fact_uri: URIRef, x: IRParameterFact) -> None:
        """Add subclass typing for energy parameter facts without changing ownership links.

        WorkingPower / WaitingPower are represented as PowerParameterFact.
        TransitionEnergyPerEvent is represented as EventEnergyParameterFact.
        This is a construction step only; it does not validate input.
        """
        if x.parameter_fact_class == "PowerParameterFact":
            self._type(fact_uri, KG.EnergyParameterFact)
            return
        if x.parameter_fact_class == "EventEnergyParameterFact":
            self._type(fact_uri, KG.EnergyParameterFact)
            return
        if x.parameter_fact_class != "EnergyParameterFact":
            return

        if x.parameter_type in {"WorkingPower", "WaitingPower"}:
            self._type(fact_uri, KG.PowerParameterFact)
        elif x.parameter_type == "TransitionEnergyPerEvent":
            self._type(fact_uri, KG.EventEnergyParameterFact)

    def _node(self, x: str) -> URIRef:
        return self.instance_namespace[self._safe(x)]

    def _resource_uri(self, x: str) -> URIRef:
        return self.instance_namespace[self._safe(f"Resource_{x}")]

    def _stage(self, x: str) -> URIRef:
        return self.instance_namespace[self._safe(x)]

    def _model(self, x: str) -> URIRef:
        return self.instance_namespace[self._safe(f"Model_{x}")]

    def _policy(self, x: str) -> URIRef:
        return self.instance_namespace[self._safe(f"Policy_{x}")]

    def _fact_uri(self, x: str) -> URIRef:
        return self.instance_namespace[self._safe(f"Fact_{x}")]

    def _variant(self, x: str) -> URIRef:
        return self.instance_namespace[self._safe(f"Variant_{x}")]

    def _state(self, x: str) -> URIRef:
        return self.instance_namespace[self._safe(f"State_{x}")]

    def _sot(self, x: str) -> URIRef:
        return self.instance_namespace[self._safe(f"SOT_{x}")]

    def _entry(self, policy_id: str, i: int) -> URIRef:
        return self.instance_namespace[self._safe(f"ScheduleEntry_{policy_id}_{i}")]

    def _bind(self) -> None:
        self.graph.bind("kg", KG)
        self.graph.bind("scn", self.instance_namespace)

    def _type(self, s: URIRef, cls: URIRef) -> None:
        self._add(s, RDF.type, cls)

    def _lit(self, s: URIRef, p: URIRef, value, datatype=None) -> None:
        if value is None or value == "":
            return
        self._add(s, p, Literal(value, datatype=datatype) if datatype else Literal(value))

    def _labels(self, s: URIRef, labels: list[str]) -> None:
        for label in labels:
            self._lit(s, RDFS.label, label)

    def _add(self, s: URIRef, p: URIRef, o) -> None:
        self.graph.add((s, p, o))

    def _safe(self, x: str) -> str:
        return re.sub(r"[^A-Za-z0-9_\-]", "_", str(x).strip())