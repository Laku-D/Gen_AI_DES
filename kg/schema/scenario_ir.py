from __future__ import annotations                                                                 # 延迟解析类型注解，避免类定义顺序导致的前向引用问题

from dataclasses import dataclass, field                                                           # dataclass 用于定义 IR 数据结构，field 用于默认列表/字典
from typing import Any, Dict, List, Literal, Optional, Sequence                                     # 导入通用类型注解


FlowNodeType = Literal["EntryNode", "ExitNode", "ActivityNode", "InventoryNode", "DemandNode"]     # flow node 的合法类型集合
StageStructureType = Literal["AtomicStage", "ParallelStage"]                                       # process stage 的结构类型集合
StageProcessType = Literal["OperationProcess", "AssemblyProcess", "DisassemblyProcess", "TransportProcess"]  # process stage 的工艺类型集合

EnergyModelType = Literal[                                                                         # energy model 的合法类型集合
    "StateBasedEnergyModel",                                                                       # 状态功率模型
    "TransitionAugmentedStateBasedEnergyModel",                                                    # 状态功率 + 状态转移能耗模型
    "ConstantPowerEnergyModel",                                                                    # 固定功率模型
    "NegligibleEnergyModel",                                                                       # 可忽略能耗模型
]

ProcessingTimeModelType = Literal["ConstantProcessingTimeModel", "DistributionProcessingTimeModel"] # 加工时间模型类型集合
SetupTimeModelType = Literal["ConstantSetupTimeModel", "SequenceDependentSetupTimeModel"]           # setup time 模型类型集合
TransportBehaviorModelType = Literal["SpeedLengthTransportModel"]                                   # 输送行为模型类型集合

ParameterFactClass = Literal[                                                                       # 参数事实类别集合
    "EnergyParameterFact",                                                                         # 能源参数事实
    "ProcessParameterFact",                                                                        # 工艺参数事实
    "ReliabilityParameterFact",                                                                    # 可靠性参数事实
    "TransportParameterFact",                                                                      # 输送参数事实
    "StorageParameterFact",                                                                        # 存储参数事实
    "DemandParameterFact",                                                                         # 需求参数事实
    "QualityParameterFact",                                                                        # 质量参数事实
]

ParameterType = Literal[                                                                            # 参数类型集合
    "WorkingPower",                                                                                # 工作功率
    "WaitingPower",                                                                                # 等待功率
    "TransitionEnergyPerEvent",                                                                    # 单次状态转移能耗
    "ProcessingTime",                                                                              # 加工时间
    "SetupTime",                                                                                   # setup 时间
    "Availability",                                                                                # 可用率
    "MeanTimeToRepair",                                                                            # 平均修复时间
    "TransportSpeed",                                                                              # 输送速度
    "TransportLength",                                                                             # 输送长度
    "StorageCapacity",                                                                             # 存储容量
    "AverageDemandQuantity",                                                                       # 平均需求量
    "DemandVariationMinFactor",                                                                    # 需求波动下界系数
    "DemandVariationMaxFactor",                                                                    # 需求波动上界系数
    "BacklogAllowed",                                                                              # 是否允许 backlog
    "MustEventuallyFulfill",                                                                       # 是否必须最终履约
    "DefectRate",                                                                                  # 缺陷率
]

FulfillmentObservableType = Literal[                                                                # 履约状态中可观测指标类型集合
    "FGILevel",                                                                                    # 成品库存水平
    "BacklogLevel",                                                                                # backlog 水平
    "DeliveredQuantity",                                                                           # 已交付数量
    "TotalDemandQuantity",                                                                         # 总需求数量
    "LostSalesQuantity",                                                                           # 丢失销售数量
]


@dataclass(slots=True)                                                                              # 定义 source reference IR，并使用 slots 减少对象开销
class IRSourceRef:                                                                                  # 表示某个 IR fact 的原始来源
    source_id: str                                                                                  # source reference 的唯一 ID
    source_type: str                                                                                # source 类型，例如 excel、txt、xml、manual
    source_identifier: str = ""                                                                     # 源内标识，例如 sheet 名、表名、段落名
    source_location: str = ""                                                                       # 源内位置，例如行号、列名或范围
    source_path: str = ""                                                                           # 源文件路径
    source_field: str = ""                                                                          # 源字段名
    note: str = ""                                                                                  # 补充说明


@dataclass(slots=True)                                                                              # 定义参数事实 IR
class IRParameterFact:                                                                              # 表示一个可追溯的参数事实
    fact_id: str                                                                                    # 参数事实唯一 ID
    parameter_fact_class: ParameterFactClass                                                        # 参数事实类别
    parameter_type: ParameterType                                                                   # 参数类型
    numeric_value: Optional[float] = None                                                           # 数值型参数值
    boolean_value: Optional[bool] = None                                                            # 布尔型参数值
    string_value: Optional[str] = None                                                              # 字符串型参数值
    unit: str = ""                                                                                  # 参数单位
    is_locked: bool = True                                                                          # 是否锁定，锁定参数通常不允许 optimizer 修改
    source_ref_id: Optional[str] = None                                                             # 对应 source reference ID
    from_product_variant_id: Optional[str] = None                                                    # sequence-dependent setup 的来源产品变体
    to_product_variant_id: Optional[str] = None                                                      # sequence-dependent setup 的目标产品变体
    product_variant_id: Optional[str] = None                                                         # 参数所属产品变体
    attributes: Dict[str, Any] = field(default_factory=dict)                                         # 扩展属性


@dataclass(slots=True)                                                                              # 定义 flow node IR
class IRFlowNode:                                                                                   # 表示产线中的 entry、activity、inventory、exit、demand 等节点
    node_id: str                                                                                    # 节点唯一 ID
    flow_node_type: FlowNodeType                                                                    # 节点类型
    realized_by_resource_id: Optional[str] = None                                                    # 实现该节点的 resource ID
    labels: List[str] = field(default_factory=list)                                                  # 标签列表
    attributes: Dict[str, Any] = field(default_factory=dict)                                         # 扩展属性


@dataclass(slots=True)                                                                              # 定义 flow edge IR
class IRFlowEdge:                                                                                   # 表示两个 flow node 之间的直接流向
    src_node_id: str                                                                                # 起点 node ID
    dst_node_id: str                                                                                # 终点 node ID
    relation: Literal["feeds_into"] = "feeds_into"                                                   # 关系类型，目前固定为 feeds_into
    attributes: Dict[str, Any] = field(default_factory=dict)                                         # 扩展属性


@dataclass(slots=True)                                                                              # 定义 energy model IR
class IREnergyModel:                                                                                # 表示资源的能耗模型
    model_id: str                                                                                   # energy model ID
    energy_model_type: EnergyModelType                                                              # energy model 类型
    parameter_facts: List[IRParameterFact] = field(default_factory=list)                             # 能耗相关参数事实
    attributes: Dict[str, Any] = field(default_factory=dict)                                         # 扩展属性


@dataclass(slots=True)                                                                              # 定义 processing time model IR
class IRProcessingTimeModel:                                                                        # 表示加工时间模型
    model_id: str                                                                                   # processing time model ID
    processing_time_model_type: ProcessingTimeModelType = "ConstantProcessingTimeModel"              # 加工时间模型类型
    parameter_facts: List[IRParameterFact] = field(default_factory=list)                             # 加工时间相关参数事实
    attributes: Dict[str, Any] = field(default_factory=dict)                                         # 扩展属性


@dataclass(slots=True)                                                                              # 定义 setup time model IR
class IRSetupTimeModel:                                                                             # 表示 setup time 模型
    model_id: str                                                                                   # setup time model ID
    setup_time_model_type: SetupTimeModelType                                                       # setup time 模型类型
    parameter_facts: List[IRParameterFact] = field(default_factory=list)                             # setup time 相关参数事实
    attributes: Dict[str, Any] = field(default_factory=dict)                                         # 扩展属性


@dataclass(slots=True)                                                                              # 定义 process behavior model IR
class IRProcessBehaviorModel:                                                                       # 表示资源的加工行为模型
    model_id: str                                                                                   # process behavior model ID
    processing_time_model: IRProcessingTimeModel                                                    # 加工时间模型
    setup_time_model: Optional[IRSetupTimeModel] = None                                              # setup time 模型
    attributes: Dict[str, Any] = field(default_factory=dict)                                         # 扩展属性


@dataclass(slots=True)                                                                              # 定义 transport behavior model IR
class IRTransportBehaviorModel:                                                                     # 表示资源的输送行为模型
    model_id: str                                                                                   # transport behavior model ID
    transport_behavior_model_type: TransportBehaviorModelType = "SpeedLengthTransportModel"          # 输送行为模型类型
    parameter_facts: List[IRParameterFact] = field(default_factory=list)                             # 输送相关参数事实
    attributes: Dict[str, Any] = field(default_factory=dict)                                         # 扩展属性


@dataclass(slots=True)                                                                              # 定义 reliability model IR
class IRReliabilityModel:                                                                           # 表示资源的可靠性模型
    model_id: str                                                                                   # reliability model ID
    parameter_facts: List[IRParameterFact] = field(default_factory=list)                             # 可靠性相关参数事实
    attributes: Dict[str, Any] = field(default_factory=dict)                                         # 扩展属性


@dataclass(slots=True)                                                                              # 定义 inventory model IR
class IRInventoryModel:                                                                             # 表示库存或 buffer 模型
    model_id: str                                                                                   # inventory model ID
    parameter_facts: List[IRParameterFact] = field(default_factory=list)                             # 库存相关参数事实
    attributes: Dict[str, Any] = field(default_factory=dict)                                         # 扩展属性


@dataclass(slots=True)                                                                              # 定义 resource IR
class IRResource:                                                                                   # 表示产线资源，例如 operation、conveyor、buffer
    resource_id: str                                                                                # resource ID
    flow_node_id: str                                                                               # 对应的 flow node ID
    energy_model: Optional[IREnergyModel] = None                                                    # 能耗模型（ActivityNode 必须有；InventoryNode 无）
    process_behavior_model: Optional[IRProcessBehaviorModel] = None                                  # 加工行为模型
    transport_behavior_model: Optional[IRTransportBehaviorModel] = None                              # 输送行为模型
    reliability_model: Optional[IRReliabilityModel] = None                                           # 可靠性模型
    inventory_model: Optional[IRInventoryModel] = None                                               # 库存模型
    production_calendar_policy_id: Optional[str] = None                                              # 生产日历策略 ID
    defect_policy_id: Optional[str] = None                                                           # 缺陷策略 ID
    labels: List[str] = field(default_factory=list)                                                  # 标签列表
    attributes: Dict[str, Any] = field(default_factory=dict)                                         # 扩展属性


@dataclass(slots=True)                                                                              # 定义 process stage IR
class IRProcessStage:                                                                               # 表示一个工艺阶段，可为单资源或并行资源组
    stage_id: str                                                                                   # stage ID
    stage_structure_type: StageStructureType                                                        # stage 结构类型
    stage_process_type: StageProcessType                                                            # stage 工艺类型
    member_resource_ids: List[str]                                                                  # stage 包含的 resource ID 列表
    production_calendar_policy_id: Optional[str] = None                                              # 生产日历策略 ID
    defect_policy_id: Optional[str] = None                                                           # 缺陷策略 ID
    labels: List[str] = field(default_factory=list)                                                  # 标签列表
    attributes: Dict[str, Any] = field(default_factory=dict)                                         # 扩展属性


@dataclass(slots=True)                                                                              # 定义 schedule entry IR
class IRScheduleEntry:                                                                              # 表示生产日历中的一个时间窗口
    day_of_week: str                                                                                # 星期几
    start_minute: int                                                                               # 当天开始分钟
    end_minute: int                                                                                 # 当天结束分钟
    is_open_window: bool = True                                                                      # 是否为开放生产窗口


@dataclass(slots=True)                                                                              # 定义 production calendar policy IR
class IRProductionCalendarPolicy:                                                                   # 表示生产日历策略
    policy_id: str                                                                                  # 生产日历策略 ID
    schedule_entries: List[IRScheduleEntry]                                                         # 时间窗口列表
    applies_to_stage_ids: List[str] = field(default_factory=list)                                    # 适用的 stage ID 列表
    applies_to_resource_ids: List[str] = field(default_factory=list)                                 # 适用的 resource ID 列表
    calendar_name: str = ""                                                                         # 日历名称
    attributes: Dict[str, Any] = field(default_factory=dict)                                         # 扩展属性


@dataclass(slots=True)                                                                              # 定义 demand policy IR
class IRDemandPolicy:                                                                               # 表示需求与履约策略
    policy_id: str                                                                                  # demand policy ID
    demand_node_id: str                                                                             # demand node ID
    fulfilled_from_node_id: str                                                                     # 从哪个库存节点满足需求
    delivered_to_node_id: str                                                                       # 交付到哪个出口节点
    fulfillment_state_id: str                                                                       # 对应 fulfillment state ID
    demand_interval_s: float
    frequency: str = "periodic"                                                                       # 需求频率
    applies_to_product_variant_ids: List[str] = field(default_factory=list)                          # 适用产品变体列表
    parameter_facts: List[IRParameterFact] = field(default_factory=list)                             # 需求相关参数事实
    attributes: Dict[str, Any] = field(default_factory=dict)                                         # 扩展属性


@dataclass(slots=True)                                                                              # 定义 defect policy IR
class IRDefectPolicy:                                                                               # 表示缺陷品路由策略
    policy_id: str                                                                                  # defect policy ID
    routes_defective_output_to_node_id: str                                                          # 缺陷品流向节点 ID
    stage_id: Optional[str] = None                                                                   # 绑定的 stage ID
    resource_id: Optional[str] = None                                                                # 绑定的 resource ID
    parameter_facts: List[IRParameterFact] = field(default_factory=list)                             # 缺陷率等参数事实
    attributes: Dict[str, Any] = field(default_factory=dict)                                         # 扩展属性


@dataclass(slots=True)                                                                              # 定义 product variant IR
class IRProductVariant:                                                                             # 表示产品变体
    product_variant_id: str                                                                         # 产品变体 ID
    labels: List[str] = field(default_factory=list)                                                  # 标签列表
    attributes: Dict[str, Any] = field(default_factory=dict)                                         # 扩展属性


@dataclass(slots=True)                                                                              # 定义 variant-level fulfillment state IR
class IRVariantFulfillmentState:                                                                    # 表示某个产品变体的履约状态
    state_id: str                                                                                   # 状态 ID
    product_variant_id: str                                                                         # 产品变体 ID
    tracked_observables: List[FulfillmentObservableType] = field(                                   # 该状态跟踪的指标列表
        default_factory=lambda: [                                                                   # 默认跟踪核心履约指标
            "FGILevel",                                                                            # 成品库存水平
            "BacklogLevel",                                                                        # backlog 水平
            "DeliveredQuantity",                                                                   # 已交付数量
            "TotalDemandQuantity",                                                                 # 总需求数量
            "LostSalesQuantity",                                                                   # 丢失销售数量
        ]
    )
    attributes: Dict[str, Any] = field(default_factory=dict)                                         # 扩展属性


@dataclass(slots=True)                                                                              # 定义 fulfillment state IR
class IRFulfillmentState:                                                                           # 表示多个产品变体的履约状态集合
    state_id: str                                                                                   # fulfillment state ID
    variant_states: List[IRVariantFulfillmentState] = field(default_factory=list)                    # 产品变体级状态列表
    attributes: Dict[str, Any] = field(default_factory=dict)                                         # 扩展属性


@dataclass(slots=True)                                                                              # 定义 simulation control IR
class IRSimulationControl:                                                                          # 表示 scenario 级仿真运行控制参数
    simulation_time_s: float = 24 * 3600                                                            # 仿真总时长，单位秒
    warm_up_time_s: float = 0                                                                        # warm-up 时长，单位秒
    replications: int = 3                                                                            # replication 次数
    attributes: Dict[str, Any] = field(default_factory=dict)                                         # 扩展属性


@dataclass(slots=True)                                                                              # 定义完整 scenario IR
class ScenarioIR:                                                                                   # 表示一个 scenario 的完整中间表示
    scenario_id: str                                                                                # scenario ID

    simulation_control: IRSimulationControl = field(default_factory=IRSimulationControl)             # scenario 级仿真控制参数

    flow_nodes: List[IRFlowNode] = field(default_factory=list)                                       # flow node 列表
    resources: List[IRResource] = field(default_factory=list)                                        # resource 列表
    flow_edges: List[IRFlowEdge] = field(default_factory=list)                                       # flow edge 列表
    process_stages: List[IRProcessStage] = field(default_factory=list)                               # process stage 列表

    product_variants: List[IRProductVariant] = field(default_factory=list)                           # 产品变体列表
    fulfillment_states: List[IRFulfillmentState] = field(default_factory=list)                       # fulfillment state 列表

    demand_policies: List[IRDemandPolicy] = field(default_factory=list)                              # demand policy 列表
    defect_policies: List[IRDefectPolicy] = field(default_factory=list)                              # defect policy 列表
    production_calendar_policies: List[IRProductionCalendarPolicy] = field(default_factory=list)      # 生产日历策略列表

    source_refs: List[IRSourceRef] = field(default_factory=list)                                     # source reference 列表
    business_notes: List[str] = field(default_factory=list)                                          # 业务备注列表
    metadata: Dict[str, Any] = field(default_factory=dict)                                           # scenario 级元数据

    def flow_node_map(self) -> Dict[str, IRFlowNode]:                                                # 构造 flow node 查询字典
        return {x.node_id: x for x in self.flow_nodes}                                               # 返回 node_id 到 IRFlowNode 的映射

    def resource_map(self) -> Dict[str, IRResource]:                                                 # 构造 resource 查询字典
        return {x.resource_id: x for x in self.resources}                                            # 返回 resource_id 到 IRResource 的映射

    def process_stage_map(self) -> Dict[str, IRProcessStage]:                                        # 构造 process stage 查询字典
        return {x.stage_id: x for x in self.process_stages}                                          # 返回 stage_id 到 IRProcessStage 的映射

    def product_variant_map(self) -> Dict[str, IRProductVariant]:                                    # 构造 product variant 查询字典
        return {x.product_variant_id: x for x in self.product_variants}                              # 返回 product_variant_id 到 IRProductVariant 的映射

    def fulfillment_state_map(self) -> Dict[str, IRFulfillmentState]:                                # 构造 fulfillment state 查询字典
        return {x.state_id: x for x in self.fulfillment_states}                                      # 返回 state_id 到 IRFulfillmentState 的映射

    def demand_policy_map(self) -> Dict[str, IRDemandPolicy]:                                        # 构造 demand policy 查询字典
        return {x.policy_id: x for x in self.demand_policies}                                        # 返回 policy_id 到 IRDemandPolicy 的映射

    def defect_policy_map(self) -> Dict[str, IRDefectPolicy]:                                        # 构造 defect policy 查询字典
        return {x.policy_id: x for x in self.defect_policies}                                        # 返回 policy_id 到 IRDefectPolicy 的映射

    def production_calendar_policy_map(self) -> Dict[str, IRProductionCalendarPolicy]:                # 构造 production calendar policy 查询字典
        return {x.policy_id: x for x in self.production_calendar_policies}                           # 返回 policy_id 到 IRProductionCalendarPolicy 的映射

    def source_ref_map(self) -> Dict[str, IRSourceRef]:                                              # 构造 source reference 查询字典
        return {x.source_id: x for x in self.source_refs}                                            # 返回 source_id 到 IRSourceRef 的映射

    def get_flow_node(self, node_id: str) -> Optional[IRFlowNode]:                                   # 根据 node_id 获取 flow node
        return self.flow_node_map().get(node_id)                                                     # 返回匹配节点，找不到则返回 None

    def get_resource(self, resource_id: str) -> Optional[IRResource]:                                # 根据 resource_id 获取 resource
        return self.resource_map().get(resource_id)                                                  # 返回匹配资源，找不到则返回 None

    def get_process_stage(self, stage_id: str) -> Optional[IRProcessStage]:                          # 根据 stage_id 获取 process stage
        return self.process_stage_map().get(stage_id)                                                # 返回匹配 stage，找不到则返回 None

    def add_flow_node(self, node: IRFlowNode) -> None:                                               # 添加 flow node
        self.flow_nodes.append(node)                                                                 # 将节点追加到 flow_nodes

    def add_resource(self, resource: IRResource) -> None:                                            # 添加 resource
        self.resources.append(resource)                                                              # 将资源追加到 resources

    def add_flow_edge(self, edge: IRFlowEdge) -> None:                                               # 添加 flow edge
        self.flow_edges.append(edge)                                                                 # 将边追加到 flow_edges

    def add_process_stage(self, stage: IRProcessStage) -> None:                                      # 添加 process stage
        self.process_stages.append(stage)                                                            # 将 stage 追加到 process_stages

    def add_product_variant(self, variant: IRProductVariant) -> None:                                # 添加 product variant
        self.product_variants.append(variant)                                                        # 将产品变体追加到 product_variants

    def add_fulfillment_state(self, state: IRFulfillmentState) -> None:                              # 添加 fulfillment state
        self.fulfillment_states.append(state)                                                        # 将履约状态追加到 fulfillment_states

    def add_demand_policy(self, policy: IRDemandPolicy) -> None:                                     # 添加 demand policy
        self.demand_policies.append(policy)                                                          # 将需求策略追加到 demand_policies

    def add_defect_policy(self, policy: IRDefectPolicy) -> None:                                     # 添加 defect policy
        self.defect_policies.append(policy)                                                          # 将缺陷策略追加到 defect_policies

    def add_production_calendar_policy(self, policy: IRProductionCalendarPolicy) -> None:             # 添加 production calendar policy
        self.production_calendar_policies.append(policy)                                             # 将生产日历策略追加到 production_calendar_policies

    def add_source_ref(self, source_ref: IRSourceRef) -> None:                                       # 添加 source reference
        self.source_refs.append(source_ref)                                                          # 将 source reference 追加到 source_refs

    def summary(self) -> Dict[str, Any]:                                                             # 生成 scenario IR 摘要
        return {                                                                                     # 返回 summary 字典
            "scenario_id": self.scenario_id,                                                        # scenario ID
            "simulation_control": {                                                                 # 仿真控制参数摘要
                "simulation_time_s": self.simulation_control.simulation_time_s,                      # 仿真总时长
                "warm_up_time_s": self.simulation_control.warm_up_time_s,                            # warm-up 时长
                "replications": self.simulation_control.replications,                                # replication 次数
            },
            "flow_node_count": len(self.flow_nodes),                                                # flow node 数量
            "resource_count": len(self.resources),                                                  # resource 数量
            "flow_edge_count": len(self.flow_edges),                                                # flow edge 数量
            "process_stage_count": len(self.process_stages),                                        # process stage 数量
            "product_variant_count": len(self.product_variants),                                    # product variant 数量
            "fulfillment_state_count": len(self.fulfillment_states),                                # fulfillment state 数量
            "demand_policy_count": len(self.demand_policies),                                       # demand policy 数量
            "defect_policy_count": len(self.defect_policies),                                       # defect policy 数量
            "production_calendar_policy_count": len(self.production_calendar_policies),              # production calendar policy 数量
            "source_ref_count": len(self.source_refs),                                              # source reference 数量
            "flow_node_type_counts": _count_by(self.flow_nodes, lambda x: x.flow_node_type),         # 按 flow node 类型计数
            "stage_structure_type_counts": _count_by(self.process_stages, lambda x: x.stage_structure_type),  # 按 stage 结构类型计数
            "stage_process_type_counts": _count_by(self.process_stages, lambda x: x.stage_process_type),      # 按 stage 工艺类型计数
            "energy_model_type_counts": _count_by(                                                    # 按 energy model 类型计数（跳过无能耗模型的资源）
                [r for r in self.resources if r.energy_model is not None],
                lambda x: x.energy_model.energy_model_type,
            ),
        }


def build_source_ref_map(*refs: IRSourceRef) -> Dict[str, IRSourceRef]:                              # 根据多个 source reference 构造查询字典
    return {x.source_id: x for x in refs}                                                            # 返回 source_id 到 IRSourceRef 的映射


def _count_by(items: Sequence[Any], key) -> Dict[str, int]:                                          # 通用分组计数函数
    out: Dict[str, int] = {}                                                                         # 初始化输出字典
    for item in items:                                                                               # 遍历输入对象
        k = key(item)                                                                                # 计算分组 key
        out[str(k)] = out.get(str(k), 0) + 1                                                         # 当前 key 的计数加一
    return dict(sorted(out.items(), key=lambda kv: kv[0]))                                           # 按 key 排序后返回结果