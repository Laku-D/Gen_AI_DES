from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple


RelationType = Literal[
    "feeds_into",
    "side_input",
    "fulfilled_from",
    "applies_timetable_to",
    "member_of_parallel_group",
    "controls_demand_for",
    "custom",
]

SemanticType = Literal[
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
]


@dataclass(slots=True)
class IRSourceRef:
    source_id: str                                           # 统一的源引用 ID，例如 "line_data" / "press_eventlog"
    source_type: str                                         # spreadsheet / eventlog / text / manual / derived
    source_path: str = ""                                    # 原始文件路径，允许为空（例如派生事实）
    source_field: str = ""                                   # 字段、sheet、列名、段落名等
    note: str = ""                                           # 额外说明


@dataclass(slots=True)
class IRParameterFact:
    name: str                                                # 参数名，例如 process_time / speed / capacity
    value: float                                             # 参数值
    unit: str = ""                                           # 参数单位，例如 s / m/s / parts
    locked: bool = False                                     # 是否被 source-of-truth 锁定
    source_ref: Optional[IRSourceRef] = None                 # 来源引用
    extra: Dict[str, Any] = field(default_factory=dict)      # 预留扩展字段，例如 distribution info


@dataclass(slots=True)
class IRNode:
    node_id: str                                             # 统一对象 ID，例如 OP20 / B1 / StoreFGI
    semantic_type: SemanticType                              # 语义类型
    capability_profile: Optional[str] = None                 # 例如 WasherConveyorProfile
    energy_model: Optional[str] = None                       # 例如 ConveyorAEnergyModel
    is_machine_like: Optional[bool] = None                   # 是否进入 machine KPI 语义
    labels: List[str] = field(default_factory=list)          # 附加标签，不参与主语义判定
    parameter_facts: List[IRParameterFact] = field(default_factory=list)
    attributes: Dict[str, Any] = field(default_factory=dict) # 轻量属性，例如 {"node_category": "Conveyor"}


@dataclass(slots=True)
class IREdge:
    src: str                                                 # 源 node_id
    dst: str                                                 # 目标 node_id
    relation: RelationType                                   # 关系类型
    attributes: Dict[str, Any] = field(default_factory=dict) # 预留扩展，例如 side_input role


@dataclass(slots=True)
class IRParallelGroup:
    group_id: str                                            # 例如 PG70
    members: List[str]                                       # 例如 ["OP70_1", "OP70_2", "OP70_3"]
    stage_scope: str = "whole_stage"                         # 预留给动作编译器使用
    capability_profile: Optional[str] = None                 # 例如 ParallelStageProfile
    attributes: Dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class IRTimetableEntry:
    day_of_week: str                                         # Mon / Tue / Wed / Thu / Fri / Sat / Sun
    start_minute: int                                        # 分钟制，0..1440
    end_minute: int                                          # 分钟制，0..1440
    is_open_window: bool = True                              # 是否为开放生产窗口


@dataclass(slots=True)
class IRTimetable:
    timetable_id: str                                        # 例如 Timetable1 / TT_CFS_Default
    entries: List[IRTimetableEntry]                          # 多个 weekday entry
    applies_to: List[str]                                    # 受该 timetable 约束的 node_id
    calendar_name: str = ""                                  # 展示名
    attributes: Dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class IRDemandPolicy:
    policy_id: str                                           # 例如 DemandPolicy1
    demand_node_id: str                                      # 对应 DemandNode
    fulfilled_from_node_id: str                              # 通常是 StoreFGI
    frequency: str                                           # weekly / daily / shift_based ...
    variation_min_factor: float = 1.0                        # 例如 0.95
    variation_max_factor: float = 1.0                        # 例如 1.05
    backlog_allowed: bool = False                            # 是否允许 backlog
    must_eventually_fulfill: bool = False                    # 是否要求最终履约
    attributes: Dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class ScenarioIR:
    scenario_id: str
    nodes: List[IRNode] = field(default_factory=list)
    edges: List[IREdge] = field(default_factory=list)
    parallel_groups: List[IRParallelGroup] = field(default_factory=list)
    timetables: List[IRTimetable] = field(default_factory=list)
    demand_policies: List[IRDemandPolicy] = field(default_factory=list)
    source_refs: List[IRSourceRef] = field(default_factory=list)
    business_notes: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def node_map(self) -> Dict[str, IRNode]:
        return {node.node_id: node for node in self.nodes}

    def source_ref_map(self) -> Dict[str, IRSourceRef]:
        return {ref.source_id: ref for ref in self.source_refs}

    def get_node(self, node_id: str) -> Optional[IRNode]:
        return self.node_map().get(node_id)

    def add_node(self, node: IRNode) -> None:
        if self.get_node(node.node_id) is not None:
            raise ValueError(f"Duplicate node_id detected: {node.node_id}")
        self.nodes.append(node)

    def add_edge(self, edge: IREdge) -> None:
        self.edges.append(edge)

    def add_parallel_group(self, group: IRParallelGroup) -> None:
        if any(g.group_id == group.group_id for g in self.parallel_groups):
            raise ValueError(f"Duplicate parallel group detected: {group.group_id}")
        self.parallel_groups.append(group)

    def add_timetable(self, timetable: IRTimetable) -> None:
        if any(t.timetable_id == timetable.timetable_id for t in self.timetables):
            raise ValueError(f"Duplicate timetable detected: {timetable.timetable_id}")
        self.timetables.append(timetable)

    def add_demand_policy(self, policy: IRDemandPolicy) -> None:
        if any(p.policy_id == policy.policy_id for p in self.demand_policies):
            raise ValueError(f"Duplicate demand policy detected: {policy.policy_id}")
        self.demand_policies.append(policy)

    def add_source_ref(self, source_ref: IRSourceRef) -> None:
        if any(r.source_id == source_ref.source_id for r in self.source_refs):
            raise ValueError(f"Duplicate source_ref detected: {source_ref.source_id}")
        self.source_refs.append(source_ref)

    def validate(self) -> None:
        self._validate_unique_nodes()                         # 节点唯一性
        self._validate_edges_reference_existing_nodes()       # edge 引用必须存在
        self._validate_parallel_groups()                      # 并行组成员合法
        self._validate_timetables()                           # timetable 合法
        self._validate_demand_policies()                      # demand policy 合法
        self._validate_parameter_source_refs()                # parameter fact 引用的 source 必须存在
        self._validate_finished_goods_links()                 # fulfilled_from 指向应合理
        self._validate_machine_like_semantics()               # machine-like 语义基本一致性

    def _validate_unique_nodes(self) -> None:
        ids = [node.node_id for node in self.nodes]
        if len(ids) != len(set(ids)):
            dupes = _find_duplicates(ids)
            raise ValueError(f"Duplicate node ids found: {dupes}")

    def _validate_edges_reference_existing_nodes(self) -> None:
        node_ids = set(self.node_map().keys())
        missing: List[str] = []

        for edge in self.edges:
            if edge.src not in node_ids:
                missing.append(f"edge.src:{edge.src}")
            if edge.dst not in node_ids:
                missing.append(f"edge.dst:{edge.dst}")

        if missing:
            raise ValueError(f"Edges reference missing nodes: {missing}")

    def _validate_parallel_groups(self) -> None:
        node_ids = set(self.node_map().keys())

        for group in self.parallel_groups:
            if group.group_id in node_ids:
                pass                                           # group 也可以同时是一个 node，例如 PG70
            if not group.members:
                raise ValueError(f"Parallel group has no members: {group.group_id}")

            for member in group.members:
                if member not in node_ids:
                    raise ValueError(
                        f"Parallel group '{group.group_id}' references missing member '{member}'"
                    )

    def _validate_timetables(self) -> None:
        node_ids = set(self.node_map().keys())

        for timetable in self.timetables:
            if not timetable.entries:
                raise ValueError(f"Timetable '{timetable.timetable_id}' has no entries")

            for entry in timetable.entries:
                if entry.day_of_week not in {"Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"}:
                    raise ValueError(
                        f"Timetable '{timetable.timetable_id}' has invalid day_of_week '{entry.day_of_week}'"
                    )

                if not (0 <= entry.start_minute <= 1440 and 0 <= entry.end_minute <= 1440):
                    raise ValueError(
                        f"Timetable '{timetable.timetable_id}' has out-of-range minutes: "
                        f"{entry.start_minute}-{entry.end_minute}"
                    )

                if entry.start_minute > entry.end_minute:
                    raise ValueError(
                        f"Timetable '{timetable.timetable_id}' has start_minute > end_minute: "
                        f"{entry.start_minute}-{entry.end_minute}"
                    )

            for node_id in timetable.applies_to:
                if node_id not in node_ids:
                    raise ValueError(
                        f"Timetable '{timetable.timetable_id}' applies_to missing node '{node_id}'"
                    )

    def _validate_demand_policies(self) -> None:
        node_map = self.node_map()

        for policy in self.demand_policies:
            demand_node = node_map.get(policy.demand_node_id)
            fgi_node = node_map.get(policy.fulfilled_from_node_id)

            if demand_node is None:
                raise ValueError(
                    f"Demand policy '{policy.policy_id}' references missing demand node '{policy.demand_node_id}'"
                )

            if fgi_node is None:
                raise ValueError(
                    f"Demand policy '{policy.policy_id}' references missing fulfilled_from node "
                    f"'{policy.fulfilled_from_node_id}'"
                )

            if demand_node.semantic_type != "DemandNode":
                raise ValueError(
                    f"Demand policy '{policy.policy_id}' expects demand_node_id='{policy.demand_node_id}' "
                    f"to have semantic_type 'DemandNode', got '{demand_node.semantic_type}'"
                )

            if fgi_node.semantic_type not in {"FinishedGoodsInventory", "Store"}:
                raise ValueError(
                    f"Demand policy '{policy.policy_id}' expects fulfilled_from_node_id='{policy.fulfilled_from_node_id}' "
                    f"to be Store/FinishedGoodsInventory, got '{fgi_node.semantic_type}'"
                )

            if policy.variation_min_factor > policy.variation_max_factor:
                raise ValueError(
                    f"Demand policy '{policy.policy_id}' has variation_min_factor > variation_max_factor"
                )

    def _validate_parameter_source_refs(self) -> None:
        source_ids = set(self.source_ref_map().keys())

        for node in self.nodes:
            for fact in node.parameter_facts:
                if fact.source_ref is not None and fact.source_ref.source_id not in source_ids:
                    raise ValueError(
                        f"Node '{node.node_id}' parameter '{fact.name}' references unknown source_id "
                        f"'{fact.source_ref.source_id}'"
                    )

    def _validate_finished_goods_links(self) -> None:
        fgi_ids = {node.node_id for node in self.nodes if node.semantic_type == "FinishedGoodsInventory"}

        for policy in self.demand_policies:
            if policy.fulfilled_from_node_id not in fgi_ids:
                target = self.get_node(policy.fulfilled_from_node_id)
                if target is None or target.semantic_type != "Store":
                    raise ValueError(
                        f"Demand policy '{policy.policy_id}' fulfilled_from_node_id should point to "
                        f"FinishedGoodsInventory or Store"
                    )

    def _validate_machine_like_semantics(self) -> None:
        for node in self.nodes:
            if node.is_machine_like is True and node.semantic_type in {"Buffer", "Store", "FinishedGoodsInventory"}:
                raise ValueError(
                    f"Node '{node.node_id}' is storage-like but marked is_machine_like=True"
                )

    def summary(self) -> Dict[str, Any]:
        return {
            "scenario_id": self.scenario_id,
            "node_count": len(self.nodes),
            "edge_count": len(self.edges),
            "parallel_group_count": len(self.parallel_groups),
            "timetable_count": len(self.timetables),
            "demand_policy_count": len(self.demand_policies),
            "source_ref_count": len(self.source_refs),
            "semantic_type_counts": _count_by(self.nodes, key=lambda x: x.semantic_type),
            "capability_profile_counts": _count_by(
                [n for n in self.nodes if n.capability_profile],
                key=lambda x: x.capability_profile,
            ),
        }


def _count_by(items: Sequence[Any], key) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for item in items:
        k = key(item)
        if k is None:
            continue
        out[str(k)] = out.get(str(k), 0) + 1
    return dict(sorted(out.items(), key=lambda kv: kv[0]))


def _find_duplicates(items: Sequence[str]) -> List[str]:
    seen = set()
    dupes = set()
    for item in items:
        if item in seen:
            dupes.add(item)
        seen.add(item)
    return sorted(dupes)


def build_source_ref_map(*refs: IRSourceRef) -> Dict[str, IRSourceRef]:
    out: Dict[str, IRSourceRef] = {}
    for ref in refs:
        if ref.source_id in out:
            raise ValueError(f"Duplicate source_id in build_source_ref_map: {ref.source_id}")
        out[ref.source_id] = ref
    return out