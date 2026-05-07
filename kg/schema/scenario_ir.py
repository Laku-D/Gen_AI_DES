from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional, Sequence


FlowNodeType = Literal["EntryNode", "ExitNode", "ActivityNode", "InventoryNode", "DemandNode"]
StageStructureType = Literal["AtomicStage", "ParallelStage"]
StageProcessType = Literal["OperationProcess", "AssemblyProcess", "DisassemblyProcess", "TransportProcess"]
EnergyModelType = Literal[
    "StateBasedEnergyModel",
    "TransitionAugmentedStateBasedEnergyModel",
    "ConstantPowerEnergyModel",
    "NegligibleEnergyModel",
]
ProcessingTimeModelType = Literal["ConstantProcessingTimeModel", "DistributionProcessingTimeModel"]
SetupTimeModelType = Literal["ConstantSetupTimeModel", "SequenceDependentSetupTimeModel"]
TransportBehaviorModelType = Literal["SpeedLengthTransportModel"]
ParameterFactClass = Literal[
    "EnergyParameterFact",
    "ProcessParameterFact",
    "ReliabilityParameterFact",
    "TransportParameterFact",
    "StorageParameterFact",
    "DemandParameterFact",
    "QualityParameterFact",
]
ParameterType = Literal[
    "WorkingPower",
    "WaitingPower",
    "TransitionEnergyPerEvent",
    "ProcessingTime",
    "SetupTime",
    "Availability",
    "MeanTimeToRepair",
    "TransportSpeed",
    "TransportLength",
    "StorageCapacity",
    "AverageDemandQuantity",
    "DemandVariationMinFactor",
    "DemandVariationMaxFactor",
    "BacklogAllowed",
    "MustEventuallyFulfill",
    "DefectRate",
]
FulfillmentObservableType = Literal[
    "FGILevel",
    "BacklogLevel",
    "DeliveredQuantity",
    "TotalDemandQuantity",
    "LostSalesQuantity",
]


@dataclass(slots=True)
class IRSourceRef:
    source_id: str
    source_type: str
    source_identifier: str = ""
    source_location: str = ""
    source_path: str = ""
    source_field: str = ""
    note: str = ""


@dataclass(slots=True)
class IRParameterFact:
    fact_id: str
    parameter_fact_class: ParameterFactClass
    parameter_type: ParameterType
    numeric_value: Optional[float] = None
    boolean_value: Optional[bool] = None
    string_value: Optional[str] = None
    unit: str = ""
    is_locked: bool = True
    source_ref_id: Optional[str] = None
    from_product_variant_id: Optional[str] = None
    to_product_variant_id: Optional[str] = None
    product_variant_id: Optional[str] = None
    attributes: Dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class IRFlowNode:
    node_id: str
    flow_node_type: FlowNodeType
    realized_by_resource_id: Optional[str] = None
    labels: List[str] = field(default_factory=list)
    attributes: Dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class IRFlowEdge:
    src_node_id: str
    dst_node_id: str
    relation: Literal["feeds_into"] = "feeds_into"
    attributes: Dict[str, Any] = field(default_factory=dict)

    @property
    def src(self) -> str:
        return self.src_node_id

    @property
    def dst(self) -> str:
        return self.dst_node_id


@dataclass(slots=True)
class IREnergyModel:
    model_id: str
    energy_model_type: EnergyModelType
    parameter_facts: List[IRParameterFact] = field(default_factory=list)
    attributes: Dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class IRProcessingTimeModel:
    model_id: str
    processing_time_model_type: ProcessingTimeModelType = "ConstantProcessingTimeModel"
    parameter_facts: List[IRParameterFact] = field(default_factory=list)
    attributes: Dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class IRSetupTimeModel:
    model_id: str
    setup_time_model_type: SetupTimeModelType
    parameter_facts: List[IRParameterFact] = field(default_factory=list)
    attributes: Dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class IRProcessBehaviorModel:
    model_id: str
    processing_time_model: IRProcessingTimeModel
    setup_time_model: Optional[IRSetupTimeModel] = None
    attributes: Dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class IRTransportBehaviorModel:
    model_id: str
    transport_behavior_model_type: TransportBehaviorModelType = "SpeedLengthTransportModel"
    parameter_facts: List[IRParameterFact] = field(default_factory=list)
    attributes: Dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class IRReliabilityModel:
    model_id: str
    parameter_facts: List[IRParameterFact] = field(default_factory=list)
    attributes: Dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class IRInventoryModel:
    model_id: str
    parameter_facts: List[IRParameterFact] = field(default_factory=list)
    attributes: Dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class IRResource:
    resource_id: str
    flow_node_id: str
    energy_model: IREnergyModel
    process_behavior_model: Optional[IRProcessBehaviorModel] = None
    transport_behavior_model: Optional[IRTransportBehaviorModel] = None
    reliability_model: Optional[IRReliabilityModel] = None
    inventory_model: Optional[IRInventoryModel] = None
    production_calendar_policy_id: Optional[str] = None
    defect_policy_id: Optional[str] = None
    labels: List[str] = field(default_factory=list)
    attributes: Dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class IRProcessStage:
    stage_id: str
    stage_structure_type: StageStructureType
    stage_process_type: StageProcessType
    member_resource_ids: List[str]
    production_calendar_policy_id: Optional[str] = None
    defect_policy_id: Optional[str] = None
    labels: List[str] = field(default_factory=list)
    attributes: Dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class IRScheduleEntry:
    day_of_week: str
    start_minute: int
    end_minute: int
    is_open_window: bool = True


@dataclass(slots=True)
class IRProductionCalendarPolicy:
    policy_id: str
    schedule_entries: List[IRScheduleEntry]
    applies_to_stage_ids: List[str] = field(default_factory=list)
    applies_to_resource_ids: List[str] = field(default_factory=list)
    calendar_name: str = ""
    attributes: Dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class IRDemandPolicy:
    policy_id: str
    demand_node_id: str
    fulfilled_from_node_id: str
    delivered_to_node_id: str
    fulfillment_state_id: str
    frequency: str = "weekly"
    applies_to_product_variant_ids: List[str] = field(default_factory=list)
    parameter_facts: List[IRParameterFact] = field(default_factory=list)
    attributes: Dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class IRDefectPolicy:
    policy_id: str
    routes_defective_output_to_node_id: str
    stage_id: Optional[str] = None
    resource_id: Optional[str] = None
    parameter_facts: List[IRParameterFact] = field(default_factory=list)
    attributes: Dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class IRProductVariant:
    product_variant_id: str
    labels: List[str] = field(default_factory=list)
    attributes: Dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class IRVariantFulfillmentState:
    state_id: str
    product_variant_id: str
    tracked_observables: List[FulfillmentObservableType] = field(
        default_factory=lambda: [
            "FGILevel",
            "BacklogLevel",
            "DeliveredQuantity",
            "TotalDemandQuantity",
            "LostSalesQuantity",
        ]
    )
    attributes: Dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class IRFulfillmentState:
    state_id: str
    variant_states: List[IRVariantFulfillmentState] = field(default_factory=list)
    attributes: Dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class ScenarioIR:
    scenario_id: str

    flow_nodes: List[IRFlowNode] = field(default_factory=list)
    resources: List[IRResource] = field(default_factory=list)
    flow_edges: List[IRFlowEdge] = field(default_factory=list)
    process_stages: List[IRProcessStage] = field(default_factory=list)

    product_variants: List[IRProductVariant] = field(default_factory=list)
    fulfillment_states: List[IRFulfillmentState] = field(default_factory=list)

    demand_policies: List[IRDemandPolicy] = field(default_factory=list)
    defect_policies: List[IRDefectPolicy] = field(default_factory=list)
    production_calendar_policies: List[IRProductionCalendarPolicy] = field(default_factory=list)

    source_refs: List[IRSourceRef] = field(default_factory=list)
    business_notes: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def nodes(self) -> List[IRFlowNode]:
        return self.flow_nodes

    @property
    def edges(self) -> List[IRFlowEdge]:
        return self.flow_edges

    def flow_node_map(self) -> Dict[str, IRFlowNode]:
        return {x.node_id: x for x in self.flow_nodes}

    def resource_map(self) -> Dict[str, IRResource]:
        return {x.resource_id: x for x in self.resources}

    def process_stage_map(self) -> Dict[str, IRProcessStage]:
        return {x.stage_id: x for x in self.process_stages}

    def product_variant_map(self) -> Dict[str, IRProductVariant]:
        return {x.product_variant_id: x for x in self.product_variants}

    def fulfillment_state_map(self) -> Dict[str, IRFulfillmentState]:
        return {x.state_id: x for x in self.fulfillment_states}

    def demand_policy_map(self) -> Dict[str, IRDemandPolicy]:
        return {x.policy_id: x for x in self.demand_policies}

    def defect_policy_map(self) -> Dict[str, IRDefectPolicy]:
        return {x.policy_id: x for x in self.defect_policies}

    def production_calendar_policy_map(self) -> Dict[str, IRProductionCalendarPolicy]:
        return {x.policy_id: x for x in self.production_calendar_policies}

    def source_ref_map(self) -> Dict[str, IRSourceRef]:
        return {x.source_id: x for x in self.source_refs}

    def node_map(self) -> Dict[str, IRFlowNode]:
        return self.flow_node_map()

    def get_flow_node(self, node_id: str) -> Optional[IRFlowNode]:
        return self.flow_node_map().get(node_id)

    def get_resource(self, resource_id: str) -> Optional[IRResource]:
        return self.resource_map().get(resource_id)

    def get_process_stage(self, stage_id: str) -> Optional[IRProcessStage]:
        return self.process_stage_map().get(stage_id)

    def get_node(self, node_id: str) -> Optional[IRFlowNode]:
        return self.get_flow_node(node_id)

    def add_flow_node(self, node: IRFlowNode) -> None:
        self.flow_nodes.append(node)

    def add_resource(self, resource: IRResource) -> None:
        self.resources.append(resource)

    def add_flow_edge(self, edge: IRFlowEdge) -> None:
        self.flow_edges.append(edge)

    def add_process_stage(self, stage: IRProcessStage) -> None:
        self.process_stages.append(stage)

    def add_product_variant(self, variant: IRProductVariant) -> None:
        self.product_variants.append(variant)

    def add_fulfillment_state(self, state: IRFulfillmentState) -> None:
        self.fulfillment_states.append(state)

    def add_demand_policy(self, policy: IRDemandPolicy) -> None:
        self.demand_policies.append(policy)

    def add_defect_policy(self, policy: IRDefectPolicy) -> None:
        self.defect_policies.append(policy)

    def add_production_calendar_policy(self, policy: IRProductionCalendarPolicy) -> None:
        self.production_calendar_policies.append(policy)

    def add_source_ref(self, source_ref: IRSourceRef) -> None:
        self.source_refs.append(source_ref)

    def add_node(self, node: IRFlowNode) -> None:
        self.add_flow_node(node)

    def add_edge(self, edge: IRFlowEdge) -> None:
        self.add_flow_edge(edge)

    def summary(self) -> Dict[str, Any]:
        return {
            "scenario_id": self.scenario_id,
            "flow_node_count": len(self.flow_nodes),
            "resource_count": len(self.resources),
            "flow_edge_count": len(self.flow_edges),
            "process_stage_count": len(self.process_stages),
            "product_variant_count": len(self.product_variants),
            "fulfillment_state_count": len(self.fulfillment_states),
            "demand_policy_count": len(self.demand_policies),
            "defect_policy_count": len(self.defect_policies),
            "production_calendar_policy_count": len(self.production_calendar_policies),
            "source_ref_count": len(self.source_refs),
            "flow_node_type_counts": _count_by(self.flow_nodes, lambda x: x.flow_node_type),
            "stage_structure_type_counts": _count_by(self.process_stages, lambda x: x.stage_structure_type),
            "stage_process_type_counts": _count_by(self.process_stages, lambda x: x.stage_process_type),
            "energy_model_type_counts": _count_by(self.resources, lambda x: x.energy_model.energy_model_type),
        }


IRNode = IRFlowNode
IREdge = IRFlowEdge
IRTimetableEntry = IRScheduleEntry
IRTimetable = IRProductionCalendarPolicy
IRParallelGroup = IRProcessStage


def build_source_ref_map(*refs: IRSourceRef) -> Dict[str, IRSourceRef]:
    return {x.source_id: x for x in refs}


def _count_by(items: Sequence[Any], key) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for item in items:
        k = key(item)
        out[str(k)] = out.get(str(k), 0) + 1
    return dict(sorted(out.items(), key=lambda kv: kv[0]))