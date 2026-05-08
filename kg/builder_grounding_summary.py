from __future__ import annotations                                                        # 允许类型标注延迟解析，例如 Graph、URIRef 等类型在运行时不必立即求值

from collections import Counter, defaultdict                                               # Counter 用于统计类型数量；defaultdict(list) 用于收集 flow 的上下游边
from pathlib import Path                                                                    # 用于统一处理文件路径
from typing import Any                                                                      # Any 表示任意类型，主要用于通用 RDF 值处理

from rdflib import Graph, Literal, Namespace, URIRef                                        # Graph 读取 RDF 图；Literal 表示字面量；Namespace 表示命名空间；URIRef 表示 RDF URI
from rdflib.namespace import RDF                                                            # RDF.type 用于查询 rdf:type


KG = Namespace("http://example.org/kg#")                                                    # 定义 ontology 命名空间，后面 KG.ProcessStage 等价于 kg:ProcessStage

STATION_COLUMNS = (                                                                         # Builder stations_md 表格的列顺序
    "object_id",                                                                            # 对象 ID，例如 OP40、B3、StoreFGI
    "flow_node_type",                                                                       # FlowNode 类型，例如 ActivityNode、InventoryNode、EntryNode
    "stage_process_type",                                                                   # 工序语义类型，例如 OperationProcess、AssemblyProcess、TransportProcess
    "process_time_s",                                                                       # 处理时间，单位秒
    "availability_pct",                                                                     # 可用率，单位百分比
    "mttr_s",                                                                               # 平均维修时间，单位秒
    "speed_m_s",                                                                            # 输送速度，单位 m/s
    "length_m",                                                                             # 输送长度，单位 m
    "capacity_parts",                                                                       # buffer / store 容量，单位 parts
    "working_power_kw",                                                                     # 工作功率，单位 kW
    "waiting_power_kw",                                                                     # 等待功率，单位 kW
    "transition_energy_per_event",                                                          # 每次 transition 的能耗
)

PARAM_TO_COLUMN = {                                                                         # RDF ParameterType 到 stations_md 表格列名的映射
    "ProcessingTime": "process_time_s",                                                     # ProcessingTime 参数写入 process_time_s 列
    "Availability": "availability_pct",                                                     # Availability 参数写入 availability_pct 列
    "MeanTimeToRepair": "mttr_s",                                                           # MeanTimeToRepair 参数写入 mttr_s 列
    "TransportSpeed": "speed_m_s",                                                          # TransportSpeed 参数写入 speed_m_s 列
    "TransportLength": "length_m",                                                          # TransportLength 参数写入 length_m 列
    "StorageCapacity": "capacity_parts",                                                    # StorageCapacity 参数写入 capacity_parts 列
    "WorkingPower": "working_power_kw",                                                     # WorkingPower 参数写入 working_power_kw 列
    "WaitingPower": "waiting_power_kw",                                                     # WaitingPower 参数写入 waiting_power_kw 列
    "TransitionEnergyPerEvent": "transition_energy_per_event",                              # TransitionEnergyPerEvent 参数写入 transition_energy_per_event 列
}

MODEL_EDGES = (                                                                             # Resource 到各种行为模型的 RDF 关系
    KG.hasEnergyModel,                                                                      # Resource -> EnergyModel
    KG.hasProcessBehaviorModel,                                                             # Resource -> ProcessBehaviorModel
    KG.hasTransportBehaviorModel,                                                           # Resource -> TransportBehaviorModel
    KG.hasReliabilityModel,                                                                 # Resource -> ReliabilityModel
    KG.hasInventoryModel,                                                                   # Resource -> InventoryModel
)

CHILD_MODEL_EDGES = (                                                                       # Model 内部可能嵌套的子模型关系
    KG.hasProcessingTimeModel,                                                              # ProcessBehaviorModel -> ProcessingTimeModel
    KG.hasSetupTimeModel,                                                                   # ProcessBehaviorModel -> SetupTimeModel
)


def _id(value: Any) -> str:                                                                 # 把 URIRef / Literal / 任意值转换成短 ID
    if value is None:                                                                       # 如果输入是 None
        return ""                                                                           # 返回空字符串

    text = str(value)                                                                       # 把 RDF 值转换成字符串

    if "#" in text:                                                                         # 如果是带 # 的 URI，例如 http://example.org/kg#AssemblyProcess
        text = text.rsplit("#", 1)[-1]                                                      # 取 # 后面的本地名
    elif "/" in text:                                                                       # 如果是路径式 URI
        text = text.rsplit("/", 1)[-1]                                                      # 取最后一个 / 后面的本地名

    for prefix in ("Resource_", "Stage_", "Policy_", "Model_", "Fact_", "Variant_", "State_", "SOT_"):  # 这些是 RDF 内部命名前缀
        if text.startswith(prefix):                                                         # 如果本地名以这些前缀开头
            return text[len(prefix):]                                                       # 去掉前缀，例如 Stage_OP40 -> OP40

    return text                                                                             # 如果没有内部前缀，直接返回本地名


def _uri(g: Graph, subject: URIRef, predicate: URIRef) -> URIRef | None:                     # 查询第一个 URIRef 类型 object
    for obj in g.objects(subject, predicate):                                               # 遍历 subject-predicate 对应的所有 object
        if isinstance(obj, URIRef):                                                         # 只接受 URIRef，不接受 Literal
            return obj                                                                      # 返回第一个 URIRef
    return None                                                                             # 没找到则返回 None


def _lit(g: Graph, subject: URIRef, predicate: URIRef) -> str:                               # 查询第一个 Literal 类型 object
    for obj in g.objects(subject, predicate):                                               # 遍历 subject-predicate 对应的所有 object
        if isinstance(obj, Literal):                                                        # 只接受 Literal
            return str(obj)                                                                 # 转成字符串返回
    return ""                                                                               # 没找到则返回空字符串


def _value(g: Graph, fact: URIRef) -> str:                                                   # 从 ParameterFact 中读取值
    for predicate in (KG.hasNumericValue, KG.hasBooleanValue, KG.hasStringValue):            # 参数值可能是数值、布尔值或字符串
        value = _lit(g, fact, predicate)                                                     # 尝试读取当前类型的值
        if value:                                                                           # 如果读到了非空值
            return value                                                                    # 直接返回该值
    return ""                                                                               # 三种值都没有则返回空字符串


def _fmt(value: str) -> str:                                                                 # 格式化参数值，主要用于去掉无意义小数
    if value == "":                                                                         # 如果值为空
        return ""                                                                           # 直接返回空字符串

    try:                                                                                    # 尝试把值转为 float
        number = float(value)                                                               # 转成浮点数
    except Exception:                                                                       # 如果不是数字
        return value                                                                        # 原样返回，例如 true / false / 字符串

    if number.is_integer():                                                                 # 如果是 12.0 这种整数型浮点数
        return str(int(number))                                                             # 输出成 12

    return f"{number:.6f}".rstrip("0").rstrip(".")                                          # 最多保留 6 位小数，并去掉末尾 0 和小数点


def _flow_node_type(g: Graph, node: URIRef) -> str:                                         # 读取某个节点的 FlowNode 类型
    types = {_id(t) for t in g.objects(node, RDF.type) if isinstance(t, URIRef)}             # 收集该节点所有 rdf:type 的本地名

    for name in ("ActivityNode", "InventoryNode", "EntryNode", "ExitNode", "DemandNode"):   # 按固定优先级识别 FlowNode 类型
        if name in types:                                                                   # 如果节点具有该类型
            return name                                                                     # 返回该类型

    return ""                                                                               # 如果不是已知 FlowNode 类型，返回空字符串


def _param_facts(g: Graph, owner: URIRef) -> dict[str, str]:                                 # 从某个 owner 直接读取 ParameterFact
    params = {}                                                                             # 存放参数名到参数值的映射

    for fact in g.objects(owner, KG.hasParameterFact):                                      # 遍历 owner 拥有的所有 ParameterFact
        if not isinstance(fact, URIRef):                                                    # 如果 fact 不是 URI
            continue                                                                        # 跳过

        name = _id(_uri(g, fact, KG.hasParameterType))                                      # 读取 ParameterType，例如 ProcessingTime
        value = _fmt(_value(g, fact))                                                       # 读取并格式化参数值

        if name and value:                                                                  # 如果参数名和值都存在
            params[name] = value                                                            # 写入结果字典

    return params                                                                           # 返回 owner 的直接参数事实


def _model_params(g: Graph, model: URIRef) -> dict[str, str]:                                # 读取一个 model 上的参数，包括子模型参数
    params = _param_facts(g, model)                                                         # 先读取 model 自己直接挂的 ParameterFact

    for edge in CHILD_MODEL_EDGES:                                                          # 遍历子模型关系
        for child in g.objects(model, edge):                                                # 找到 model 的子模型
            if isinstance(child, URIRef):                                                   # 如果 child 是 URIRef
                params.update(_model_params(g, child))                                      # 递归读取子模型参数并合并

    return params                                                                           # 返回 model 及其子模型的全部参数


def _resource_params(g: Graph, resource: URIRef | None) -> dict[str, str]:                   # 从 Resource 出发读取所有模型参数
    if resource is None:                                                                    # 如果这个 FlowNode 没有对应 Resource
        return {}                                                                           # 返回空参数

    params = {}                                                                             # 存放 Resource 的所有参数

    for edge in MODEL_EDGES:                                                                # 遍历 Resource 到各种模型的关系
        for model in g.objects(resource, edge):                                             # 找到 Resource 的模型
            if isinstance(model, URIRef):                                                   # 如果 model 是 URIRef
                params.update(_model_params(g, model))                                      # 读取该模型参数并合并

    return params                                                                           # 返回 Resource 的全部参数


def _resources_by_node(g: Graph) -> dict[str, URIRef]:                                      # 建立 FlowNode ID -> Resource URI 的索引
    result = {}                                                                             # 存储索引结果

    for resource in g.subjects(RDF.type, KG.Resource):                                      # 遍历所有 Resource
        if not isinstance(resource, URIRef):                                                # 如果不是 URIRef
            continue                                                                        # 跳过

        node = _uri(g, resource, KG.realizesFlowNode)                                       # 查询 Resource 实现了哪个 FlowNode
        if node is not None:                                                                # 如果存在对应 FlowNode
            result[_id(node)] = resource                                                    # 用 FlowNode ID 索引 Resource

    return result                                                                           # 返回 FlowNode -> Resource 映射


def _stages(g: Graph) -> list[dict[str, Any]]:                                              # 读取所有 ProcessStage
    rows = []                                                                               # 存放 stage 信息

    for stage in g.subjects(RDF.type, KG.ProcessStage):                                     # 遍历所有 ProcessStage
        if not isinstance(stage, URIRef):                                                   # 如果不是 URIRef
            continue                                                                        # 跳过

        rows.append(                                                                        # 添加一个 stage 记录
            {
                "id": _id(stage),                                                           # stage ID，例如 OP40 或 PG70
                "uri": stage,                                                               # 原始 stage URI，后续查询 policy 需要
                "structure": _id(_uri(g, stage, KG.hasStageStructureType)),                 # stage 结构类型，例如 AtomicStage / ParallelStage
                "process": _id(_uri(g, stage, KG.hasStageProcessType)),                     # 工序过程类型，例如 OperationProcess / AssemblyProcess
                "members": sorted(                                                         # stage 下属的 Resource member
                    _id(member)                                                             # Resource_OP70_1 -> OP70_1
                    for member in g.objects(stage, KG.hasStageMember)                       # 查询 hasStageMember
                    if isinstance(member, URIRef)                                           # 只处理 URIRef
                ),
            }
        )

    return sorted(rows, key=lambda row: row["id"])                                         # 按 stage ID 排序，保证输出稳定


def _stage_by_member(g: Graph) -> dict[str, dict[str, Any]]:                                # 建立 Resource member ID -> Stage 信息的索引
    result = {}                                                                             # 存储 member 到 stage 的映射

    for stage in _stages(g):                                                                # 遍历所有 stage
        for member in stage["members"]:                                                     # 遍历 stage 的所有 member
            result[member] = stage                                                          # 记录该 member 所属 stage

    return result                                                                           # 返回 member -> stage 映射


def _flow(g: Graph) -> tuple[dict[str, list[str]], dict[str, list[str]]]:                    # 读取 kg:feedsInto 主流程边
    outgoing = defaultdict(list)                                                            # source -> targets
    incoming = defaultdict(list)                                                            # target -> sources

    for src, _, dst in g.triples((None, KG.feedsInto, None)):                               # 遍历所有 ?src kg:feedsInto ?dst
        if isinstance(src, URIRef) and isinstance(dst, URIRef):                              # 确保两端都是 URIRef
            src_id = _id(src)                                                               # source URI 转短 ID
            dst_id = _id(dst)                                                               # target URI 转短 ID
            outgoing[src_id].append(dst_id)                                                 # 记录下游
            incoming[dst_id].append(src_id)                                                 # 记录上游

    return (                                                                                # 返回两个方向的 flow 索引
        {key: sorted(set(values)) for key, values in outgoing.items()},                     # outgoing 去重并排序
        {key: sorted(set(values)) for key, values in incoming.items()},                     # incoming 去重并排序
    )


def _station_rows(g: Graph) -> list[dict[str, str]]:                                       # 生成 stations_md 表格所需的行数据
    resources = _resources_by_node(g)                                                       # FlowNode ID -> Resource URI
    stages = _stage_by_member(g)                                                            # Resource member ID -> Stage 信息
    rows = []                                                                               # 存放表格行

    nodes = []                                                                              # 存放所有 FlowNode URI

    for node in g.subjects(RDF.type, None):                                                 # 遍历所有带 rdf:type 的节点
        if isinstance(node, URIRef) and _flow_node_type(g, node):                            # 如果它是已知 FlowNode 类型
            nodes.append(node)                                                              # 加入 FlowNode 列表

    for node in sorted(set(nodes), key=_id):                                                # 按 ID 排序遍历去重后的 FlowNode
        object_id = _id(node)                                                               # FlowNode ID，例如 OP40
        node_type = _flow_node_type(g, node)                                                # FlowNode 类型，例如 ActivityNode
        stage = stages.get(object_id, {})                                                   # 查该对象属于哪个 ProcessStage
        params = _resource_params(g, resources.get(object_id))                               # 查该对象 Resource 的参数

        row = {column: "" for column in STATION_COLUMNS}                                    # 初始化一行，所有列为空
        row["object_id"] = object_id                                                        # 填 object_id
        row["flow_node_type"] = node_type                                                   # 填 flow_node_type
        row["stage_process_type"] = stage.get("process", "")                                # 填 stage_process_type

        for param_name, column in PARAM_TO_COLUMN.items():                                  # 遍历参数名到表格列名的映射
            row[column] = params.get(param_name, "")                                        # 如果 RDF 有该参数，就写入对应列

        rows.append(row)                                                                    # 加入表格行列表

    return rows                                                                             # 返回所有 stations 行


def _stations_md(g: Graph) -> str:                                                          # 把 RDF 编译成 Builder 需要的 stations_md 文本
    rows = _station_rows(g)                                                                 # 先生成结构化表格行

    if not rows:                                                                            # 如果没有任何行
        return "No RDF-derived stations were found."                                        # 返回提示文本

    widths = {                                                                              # 计算每一列的显示宽度
        column: max(len(column), *(len(row[column]) for row in rows))                       # 宽度取列名长度和该列所有值长度的最大值
        for column in STATION_COLUMNS                                                       # 对每个列名计算宽度
    }

    header = " ".join(column.rjust(widths[column]) for column in STATION_COLUMNS)           # 生成右对齐表头
    body = [                                                                                # 生成每一行表格内容
        " ".join(row[column].rjust(widths[column]) for column in STATION_COLUMNS)           # 每个单元格按列宽右对齐
        for row in rows                                                                     # 遍历所有表格行
    ]

    return "\n".join([header] + body)                                                       # 拼接表头和表体，返回 stations_md


def _sequence_text(g: Graph) -> str:                                                        # 从 RDF 生成 Builder 需要的 sequence_text
    outgoing, _ = _flow(g)                                                                  # 读取 flow 的 outgoing 边
    stages = _stages(g)                                                                     # 读取所有 ProcessStage

    lines = ["Directly-follows relationships:"]                                             # sequence_text 第一部分标题

    for src in sorted(outgoing):                                                            # 按 source ID 排序
        for dst in outgoing[src]:                                                           # 遍历 source 的每个下游
            lines.append(f"{src} -> {dst}")                                                 # 输出一条 directly-follows 关系

    parallel_stages = [stage for stage in stages if stage["structure"] == "ParallelStage"]  # 找出所有 ParallelStage

    if parallel_stages:                                                                     # 如果存在并行 stage
        lines.append("")                                                                    # 加空行
        lines.append("Parallel relationships:")                                             # 并行关系标题

        for stage in parallel_stages:                                                       # 遍历所有并行 stage
            lines.append(f"{stage['id']}: {', '.join(stage['members'])}")                   # 输出 PG70: OP70_1, OP70_2, OP70_3

    return "\n".join(lines)                                                                 # 返回完整 sequence_text


def _simulation_control(g: Graph) -> dict[str, Any]:
    controls = [x for x in g.subjects(RDF.type, KG.SimulationControl) if isinstance(x, URIRef)]

    if len(controls) != 1:
        raise ValueError(f"Expected exactly one SimulationControl node, found {len(controls)}.")

    control = controls[0]

    simulation_time_s = _lit(g, control, KG.simulationTimeS)
    warm_up_time_s = _lit(g, control, KG.warmUpTimeS)
    replications = _lit(g, control, KG.replications)

    if not simulation_time_s:
        raise ValueError("SimulationControl is missing kg:simulationTimeS.")
    if not warm_up_time_s:
        raise ValueError("SimulationControl is missing kg:warmUpTimeS.")
    if not replications:
        raise ValueError("SimulationControl is missing kg:replications.")

    return {
        "simulation_time_s": float(simulation_time_s),
        "warm_up_time_s": float(warm_up_time_s),
        "replications": int(replications),
    }


def _simulation_control_rules(g: Graph) -> list[str]:
    control = _simulation_control(g)

    return [
        "Simulation control:",
        f"- SIM_TIME must be {_fmt(str(control['simulation_time_s']))} seconds.",
        f"- WARM_UP must be {_fmt(str(control['warm_up_time_s']))} seconds.",
        f"- RUNS must be {control['replications']}.",
        "- The generated model must define SIM_TIME, WARM_UP, and RUNS from these values.",
        "- The main execution loop must use RUNS; do not invent another replication count.",
    ]

def _source_summary(g: Graph, data_graph_path: str | Path) -> dict[str, Any]:                # 生成 RDF 图来源和规模摘要
    node_type_counts = Counter()                                                            # 用于统计各类 FlowNode 数量

    for node in g.subjects(RDF.type, None):                                                 # 遍历所有 typed 节点
        if isinstance(node, URIRef):                                                        # 只处理 URIRef
            node_type = _flow_node_type(g, node)                                            # 获取 FlowNode 类型
            if node_type:                                                                   # 如果是 FlowNode
                node_type_counts[node_type] += 1                                            # 对该类型计数

    stages = _stages(g)                                                                     # 读取所有 ProcessStage

    return {                                                                                # 返回给 main.py 打印的 source summary
        "input_mode": "rdf_graph",                                                          # 说明现在 Builder 输入来自 RDF graph
        "mode_name": "rdf graph mode",                                                      # 友好显示名
        "data_graph_path": str(Path(data_graph_path).resolve()),                            # 当前 run-local RDF 图路径
        "simulation_control": _simulation_control(g),
        "flow_node_count": sum(node_type_counts.values()),                                  # FlowNode 总数
        "resource_count": len(list(g.subjects(RDF.type, KG.Resource))),                     # Resource 总数
        "flow_edge_count": len(list(g.triples((None, KG.feedsInto, None)))),                # feedsInto 边数量
        "process_stage_count": len(stages),                                                  # ProcessStage 数量
        "parallel_stage_count": sum(1 for stage in stages if stage["structure"] == "ParallelStage"),  # ParallelStage 数量
        "demand_node_count": len(list(g.subjects(RDF.type, KG.DemandNode))),                # DemandNode 数量
        "defect_policy_count": len(list(g.subjects(RDF.type, KG.DefectPolicy))),            # DefectPolicy 数量
        "flow_node_type_counts": dict(sorted(node_type_counts.items())),                    # 各 FlowNode 类型计数字典
    }


def _process_rules(stages: list[dict[str, Any]]) -> list[str]:                               # 生成 process type 的执行语义规则
    used = {stage["process"] for stage in stages}                                           # 收集 RDF 图中实际出现的 stage_process_type

    lines = ["Process rules:"]                                                              # 小节标题

    if "OperationProcess" in used:                                                          # 如果图中有 OperationProcess
        lines.append("- OperationProcess: get one upstream item, process once, put one downstream item.")  # 普通工序的执行规则

    if "AssemblyProcess" in used:                                                           # 如果图中有 AssemblyProcess
        lines.append("- AssemblyProcess: get one item from every required upstream input before processing.")  # 装配必须先从所有输入取件
        lines.append("- AssemblyProcess: combine synchronized inputs into one assembled output item.")          # 装配必须组合成一个输出对象
        lines.append("- AssemblyProcess: do not merge all inputs into one generic queue.")                       # 禁止把所有输入 merge 成单队列

    if "TransportProcess" in used:                                                          # 如果图中有 TransportProcess
        lines.append("- TransportProcess: preserve item identity and use length/speed delay when available.")    # 输送过程保持对象身份并用 length/speed 延迟

    if "DisassemblyProcess" in used:                                                        # 如果图中有 DisassemblyProcess
        lines.append("- DisassemblyProcess: split one input item into explicit downstream component streams.")   # 拆解过程必须显式产生组件流

    lines.append("- Avoid one-second loops for long processing times; prefer event-level timeout.")              # 防止 Builder 生成超慢的逐秒循环

    return lines                                                                            # 返回 process rules


def _assembly_rules(stages: list[dict[str, Any]], incoming: dict[str, list[str]], outgoing: dict[str, list[str]]) -> list[str]:  # 生成具体 AssemblyProcess 节点规则
    lines = []                                                                              # 存储输出行

    for stage in stages:                                                                    # 遍历所有 stage
        if stage["process"] != "AssemblyProcess":                                           # 只处理 AssemblyProcess
            continue                                                                        # 其他类型跳过

        stage_id = stage["id"]                                                              # 取 stage ID，例如 OP40
        inputs = ", ".join(incoming.get(stage_id, []))                                      # 取 OP40 的所有上游输入
        outputs = ", ".join(outgoing.get(stage_id, []))                                     # 取 OP40 的所有下游输出

        lines.append(f"Assembly {stage_id}: inputs={inputs}; output={outputs}.")            # 写明装配节点输入和输出
        lines.append(f"- {stage_id}: each cycle must get from all inputs before processing.")  # 每个 cycle 必须从所有输入 get
        lines.append(f"- {stage_id}: forbidden pattern is forwarding inputs into one shared queue.")  # 禁止 merge queue 实现

    return lines                                                                            # 返回 assembly 规则


def _parallel_rules(stages: list[dict[str, Any]]) -> list[str]:                              # 生成具体 ParallelStage 规则
    lines = []                                                                              # 存储输出行

    for stage in stages:                                                                    # 遍历所有 stage
        if stage["structure"] != "ParallelStage":                                           # 只处理 ParallelStage
            continue                                                                        # 其他 stage 跳过

        stage_id = stage["id"]                                                              # 并行 stage ID，例如 PG70
        members = ", ".join(stage["members"])                                               # 并行成员，例如 OP70_1, OP70_2, OP70_3

        lines.append(f"Parallel {stage_id}: members={members}.")                            # 写明并行 stage 成员
        lines.append(f"- {stage_id}: split work across members and merge outputs according to graph flow.")  # 要求分流和合流遵守图结构

    return lines                                                                            # 返回 parallel 规则


def _defect_rules(g: Graph, stages: list[dict[str, Any]], outgoing: dict[str, list[str]]) -> list[str]:  # 生成缺陷路由规则
    lines = []                                                                              # 存储输出行

    for stage in stages:                                                                    # 遍历所有 stage
        policy = _uri(g, stage["uri"], KG.hasDefectPolicy)                                  # 查询该 stage 是否有 DefectPolicy
        if policy is None:                                                                  # 如果没有 DefectPolicy
            continue                                                                        # 跳过

        rate = _param_facts(g, policy).get("DefectRate", "")                                # 从 policy 读取 DefectRate
        defective_output = _id(_uri(g, policy, KG.routesDefectiveOutputTo))                  # 读取缺陷品输出目标，例如 SinkDefects
        normal_output = ", ".join(outgoing.get(stage["id"], []))                            # 普通良品输出走图中的正常下游

        lines.append(f"Defect {stage['id']}: DefectRate={rate}; defective_output={defective_output}; normal_output={normal_output}.")  # 写明缺陷规则
        lines.append(f"- {stage['id']}: implement defect routing here, not at another stage.")  # 强制缺陷逻辑在该 stage 实现

    return lines                                                                            # 返回 defect 规则


def _demand_rules(g: Graph) -> list[str]:
    lines = []

    for node in sorted(g.subjects(RDF.type, KG.DemandNode), key=_id):
        if not isinstance(node, URIRef):
            continue

        node_id = _id(node)
        policy = _uri(g, node, KG.hasDemandPolicy)
        fgi = _id(_uri(g, node, KG.fulfilledFrom))
        sink = _id(_uri(g, node, KG.deliveredTo))

        frequency = _lit(g, policy, KG.demandFrequency) if policy is not None else ""
        demand_interval_s = _lit(g, policy, KG.demandIntervalS) if policy is not None else ""

        lines.append(
            f"Demand {node_id}: fulfilled_from={fgi}; delivered_to={sink}; "
            f"frequency={frequency}; demand_interval_s={_fmt(demand_interval_s)}."
        )
        lines.append(
            f"- {node_id}: implement scheduled batch demand using demand_interval_s as the event interval."
        )
        lines.append(
            f"- {node_id}: trigger demand only at scheduled demand events, not by continuous polling."
        )
        lines.append(
            f"- {node_id}: backlog increases only by unmet scheduled demand quantity at demand events."
        )
        lines.append(
            f"- {node_id}: do not increase backlog just because {fgi} is temporarily empty between demand events."
        )

        if policy is None:
            continue

        policy_params = _param_facts(g, policy)
        if policy_params:
            lines.append(
                f"- {node_id}: demand_policy_params="
                f"variation_min_factor={policy_params.get('DemandVariationMinFactor', '')}, "
                f"variation_max_factor={policy_params.get('DemandVariationMaxFactor', '')}, "
                f"backlog_allowed={policy_params.get('BacklogAllowed', '')}, "
                f"must_eventually_fulfill={policy_params.get('MustEventuallyFulfill', '')}."
            )

        quantities = []

        for fact in g.objects(policy, KG.hasParameterFact):
            if not isinstance(fact, URIRef):
                continue

            if _id(_uri(g, fact, KG.hasParameterType)) != "AverageDemandQuantity":
                continue

            variant = _id(_uri(g, fact, KG.forDemandProductVariant))
            quantity = _fmt(_value(g, fact))

            if variant and quantity:
                quantities.append(f"{variant}={quantity}")

        if quantities:
            lines.append(
                f"- {node_id}: variant_demands_per_interval={', '.join(sorted(quantities))}."
            )

    return lines


def _flow_rules(outgoing: dict[str, list[str]], incoming: dict[str, list[str]]) -> list[str]:  # 生成完整 flow 规则
    lines = ["Flow:"]                                                                       # 小节标题

    for src in sorted(outgoing):                                                            # 按 source 排序
        lines.append(f"- {src} -> {', '.join(outgoing[src])}")                              # 输出 source -> downstreams

    multi_input_nodes = {                                                                   # 找出多输入节点
        node: sources                                                                       # node 是目标节点，sources 是所有上游
        for node, sources in incoming.items()                                               # 遍历 incoming 字典
        if len(sources) > 1                                                                 # 只保留上游数量大于 1 的节点
    }

    if multi_input_nodes:                                                                   # 如果存在多输入节点
        lines.append("Multi-input:")                                                        # 小节标题

        for node in sorted(multi_input_nodes):                                              # 按节点名排序
            lines.append(f"- {node} <= {', '.join(multi_input_nodes[node])}")                # 输出 OP40 <= B2, B3

    return lines                                                                            # 返回 flow 规则


def _grounding_summary(g: Graph) -> str:                                                    # 生成 Builder grounding contract 文本
    stages = _stages(g)                                                                     # 读取所有 ProcessStage
    outgoing, incoming = _flow(g)                                                           # 读取 flow 上下游索引

    sections = [                                                                            # 定义需要拼接的 contract 小节
        ["Builder grounding contract:"],                                                    # 标题
        _simulation_control_rules(g),
        _process_rules(stages),                                                             # 通用 process type 规则
        _assembly_rules(stages, incoming, outgoing),                                        # 具体 assembly stage 规则
        _parallel_rules(stages),                                                            # 具体 parallel stage 规则
        _defect_rules(g, stages, outgoing),                                                 # 具体 defect routing 规则
        _demand_rules(g),                                                                   # demand / FGI / backlog 规则
        _flow_rules(outgoing, incoming),                                                    # 完整 flow 规则
        ["Final: preserve process semantics, routing, defect routing, demand fulfillment, and parameter values."],  # 最终约束
    ]

    lines = []                                                                              # 存放最终输出行

    for section in sections:                                                                # 遍历每个小节
        if section:                                                                         # 如果小节非空
            lines.extend(section)                                                           # 加入小节内容
            lines.append("")                                                                # 小节之间添加空行

    return "\n".join(lines).strip()                                                         # 拼接成完整 grounding summary


def compile_builder_inputs_from_graph(data_graph_path: str | Path) -> dict[str, Any]:        # 对外主入口：从 RDF 生成 Builder 所需输入
    path = Path(data_graph_path)                                                            # 转成 Path 对象

    if not path.exists():                                                                   # 如果 RDF 图不存在
        raise FileNotFoundError(f"Data graph not found: {path}")                             # 抛出文件不存在错误

    graph = Graph()                                                                         # 创建 RDFLib Graph
    graph.parse(str(path), format="turtle")                                                 # 解析 Turtle RDF 文件

    return {                                                                                # 返回 Builder 输入字典
        "stations_md": _stations_md(graph),                                                 # 从 RDF 生成 stations_md
        "sequence_text": _sequence_text(graph),                                             # 从 RDF 生成 sequence_text
        "simulation_control": _simulation_control(graph),
        "source_summary": _source_summary(graph, path),                                     # 从 RDF 生成 source_summary
        "builder_grounding_summary": _grounding_summary(graph),                             # 从 RDF 生成 Builder grounding contract
    }


def compile_builder_grounding_summary(                                                       # 旧调用形式的薄 wrapper
    data_graph_path: str | Path,                                                            # RDF 图路径
    ontology_path: str | Path | None = None,                                                 # 保留参数位置；当前实现不需要 ontology_path
) -> str:                                                                                    # 返回 grounding summary 文本
    return compile_builder_inputs_from_graph(data_graph_path)["builder_grounding_summary"]   # 复用主入口，只取 builder_grounding_summary 字段