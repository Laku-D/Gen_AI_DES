from __future__ import annotations                                             # 允许在类型注解中前向引用当前模块中的类型

import json                                                                    # 读取和写入 action-space JSON
import math                                                                    # 用于 buffer capacity 上限计算
from collections import Counter                                                # 用于统计 action 类型和 target 数量
from pathlib import Path                                                       # 跨平台路径处理
from typing import Any, Dict, List, Optional                                   # 类型注解

from rdflib import Graph, Literal, Namespace, URIRef                           # RDF 图、字面量、命名空间和 URI 类型
from rdflib.namespace import RDF                                                # RDF.type 等标准 RDF 谓词


KG = Namespace("http://example.org/kg#")                                       # 项目 ontology / KG 使用的命名空间


MODEL_EDGES = (                                                                # Resource 指向各类行为模型的谓词集合
    KG.hasEnergyModel,                                                         # Resource -> EnergyModel
    KG.hasProcessBehaviorModel,                                                # Resource -> ProcessBehaviorModel
    KG.hasTransportBehaviorModel,                                              # Resource -> TransportBehaviorModel
    KG.hasReliabilityModel,                                                    # Resource -> ReliabilityModel
    KG.hasInventoryModel,                                                      # Resource -> InventoryModel
)

CHILD_MODEL_EDGES = (                                                          # 行为模型内部嵌套子模型的谓词集合
    KG.hasProcessingTimeModel,                                                 # ProcessBehaviorModel -> ProcessingTimeModel
    KG.hasSetupTimeModel,                                                      # ProcessBehaviorModel -> SetupTimeModel
)

CAPABILITY_BY_MODEL_EDGE = {                                                   # 根据模型边推导 Resource capability
    KG.hasEnergyModel: "EnergyCapable",                                        # 有 EnergyModel 则可视为 EnergyCapable
    KG.hasProcessBehaviorModel: "ProcessCapable",                              # 有 ProcessBehaviorModel 则可视为 ProcessCapable
    KG.hasTransportBehaviorModel: "TransportCapable",                          # 有 TransportBehaviorModel 则可视为 TransportCapable
    KG.hasReliabilityModel: "ReliabilityCapable",                              # 有 ReliabilityModel 则可视为 ReliabilityCapable
    KG.hasInventoryModel: "StorageCapable",                                    # 有 InventoryModel 则可视为 StorageCapable
}


class ActionSpaceCompiler:                                                     # ontology-v2 action-space 编译器
    """                                                                        # 类文档字符串开始
    Ontology-v2 action-space compiler.                                          # 说明当前编译器面向 ontology v2

    Boundary:                                                                  # 职责边界说明
    - source code is stable                                                    # 编译器源码应保持稳定
    - input graph is generated per run                                         # 输入 RDF graph 每次实验运行生成
    - action_space.json is generated per run                                   # action_space.json 每次实验运行生成
    - no scenario-specific object names                                        # 编译器内部不硬编码某个 scenario 的对象名
    - no ontology-v1 fallback                                                  # 不保留 ontology v1 fallback 逻辑

    Locking policy:                                                            # 锁定策略说明
    - parameter mutability is controlled only by RDF kg:isLocked facts          # 参数可改性只由 RDF 中的 kg:isLocked 控制
    - rules JSON controls action types, scopes, mappings, and value domains     # rules JSON 控制动作语义、作用域、参数映射和变化范围
    """                                                                        # 类文档字符串结束

    def __init__(                                                              # 初始化编译器
        self,                                                                  # 实例对象
        data_graph_path: str | Path,                                           # run-local RDF 数据图路径
        ontology_path: str | Path,                                             # ontology 文件路径，用于路径存在性检查和报告
        rules_path: str | Path,                                                # action rules JSON 路径
        output_path: Optional[str | Path] = None,                              # action-space 输出路径，可选
        strict: bool = True,                                                   # 严格模式开关，预留给后续校验逻辑
    ) -> None:                                                                 # 初始化函数无返回值
        self.data_graph_path = Path(data_graph_path).resolve()                 # 保存并规范化 RDF 数据图路径
        self.ontology_path = Path(ontology_path).resolve()                     # 保存并规范化 ontology 路径
        self.rules_path = Path(rules_path).resolve()                           # 保存并规范化 rules JSON 路径
        self.strict = strict                                                   # 保存严格模式设置

        self._assert_exists(self.data_graph_path, "data_graph_path")           # 检查 RDF 数据图是否存在
        self._assert_exists(self.ontology_path, "ontology_path")               # 检查 ontology 文件是否存在
        self._assert_exists(self.rules_path, "rules_path")                     # 检查 rules JSON 是否存在

        self.output_path = (                                                   # 确定 action-space 输出路径
            Path(output_path).resolve()                                        # 若显式传入 output_path，则使用该路径
            if output_path is not None                                         # 判断调用方是否传入输出路径
            else self._default_output_path()                                   # 否则使用默认输出路径
        )

        self.graph = Graph()                                                   # 创建 RDFLib Graph 实例
        self.graph.parse(str(self.data_graph_path), format="turtle")           # 读取 run-local Turtle 数据图

        self.rules_payload = self._load_rules()                                # 加载 action rules JSON
        self._validate_rules()                                                 # 校验 rules JSON 的基本 schema

        self.action_rules = self.rules_payload["action_rules"]                 # 读取当前启用的 action rule 集合
        self.stage_rules = self.rules_payload.get("scope_rules", {}).get(      # 读取 stage-level scope rules
            "stage_scope_rules",                                               # 只取 stage_scope_rules 子字段
            {},                                                                # 如果不存在则使用空字典
        )
        self.notes = self.rules_payload.get("notes_for_compiler", {})          # 读取 compiler notes，用于控制细节行为

        self.resources = self._resource_index()                                # 建立 object_id -> Resource URI 的索引
        self.targets = self._extract_targets()                                 # 从 RDF graph 中抽取所有 action target
        self.member_to_stage = self._member_to_stage_index()                   # 建立 stage member -> stage_id 的反向索引

        self._compiled: Optional[List[Dict[str, Any]]] = None                  # 缓存已编译的 action list
        self._skipped_rules: Dict[str, str] = {}                               # 记录被跳过的 action rule 及原因

    # ------------------------------------------------------------------       # 分隔线：Public API
    # Public API                                                               # 对外接口
    # ------------------------------------------------------------------       # 分隔线：Public API

    def compile(self) -> List[Dict[str, Any]]:                                 # 编译并返回 action list
        if self._compiled is not None:                                         # 如果已经编译过
            return self._compiled                                              # 直接返回缓存结果

        actions: List[Dict[str, Any]] = []                                     # 初始化 action 结果列表

        for action_type, rule in sorted(self.action_rules.items()):            # 按 action_type 稳定遍历规则
            if not rule.get("enabled", True):                                  # 如果该 action rule 被禁用
                self._skipped_rules[action_type] = "disabled"                  # 记录跳过原因
                continue                                                       # 跳过该 action rule

            if not self._rule_supported(action_type, rule):                    # 如果当前 compiler 不支持该规则类型
                continue                                                       # 跳过该 action rule

            for target in self._matching_targets(action_type, rule):           # 遍历所有匹配该规则的 target
                actions.extend(self._compile_for_target(action_type, rule, target))  # 为 target 编译具体 action

        self._compiled = self._dedupe(actions)                                 # 按 action_id 去重并缓存
        return self._compiled                                                  # 返回编译后的 action list

    def compile_as_dicts(self) -> List[Dict[str, Any]]:                        # 兼容性接口，返回 dict 列表
        return self.compile()                                                  # 直接复用 compile()

    def summarize(self) -> Dict[str, Any]:                                     # 生成 action-space 摘要
        actions = self.compile()                                               # 确保 action list 已编译

        return {                                                               # 返回摘要字典
            "data_graph_path": str(self.data_graph_path),                      # 当前使用的数据图路径
            "ontology_path": str(self.ontology_path),                          # 当前使用的 ontology 路径
            "rules_path": str(self.rules_path),                                # 当前使用的 rules JSON 路径
            "target_count": len(self.targets),                                 # 可识别 target 总数
            "total_actions": len(actions),                                     # 编译得到的 action 总数
            "action_types": dict(sorted(Counter(a["action_type"] for a in actions).items())),  # 各 action_type 数量
            "targets": dict(sorted(Counter(a["target"] for a in actions).items())),            # 各 target 的 action 数量
            "parallel_stages": {                                               # 并行 stage 摘要
                stage_id: list(rule.get("members", []))                        # 输出 stage_id -> members
                for stage_id, rule in sorted(self.stage_rules.items())          # 稳定遍历 stage rules
            },
            "skipped_action_rules": dict(sorted(self._skipped_rules.items())), # 被跳过 action rule 的原因
        }

    def save_json(self, output_path: Optional[str | Path] = None) -> str:       # 保存 action-space JSON
        target = Path(output_path).resolve() if output_path else self.output_path  # 确定实际输出路径
        target.parent.mkdir(parents=True, exist_ok=True)                       # 确保输出目录存在

        payload = {                                                            # 构造 JSON payload
            "summary": self.summarize(),                                       # 保存摘要
            "actions": self.compile(),                                         # 保存 action list
        }

        target.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")  # 写入 JSON 文件
        return str(target)                                                     # 返回保存路径字符串

    # ------------------------------------------------------------------       # 分隔线：Target extraction
    # Target extraction                                                        # target 抽取逻辑
    # ------------------------------------------------------------------       # 分隔线：Target extraction

    def _extract_targets(self) -> Dict[str, Dict[str, Any]]:                   # 从 RDF graph 抽取可作用 target
        targets: Dict[str, Dict[str, Any]] = {}                                # 初始化 target 索引

        for stage in self.graph.subjects(RDF.type, KG.ProcessStage):           # 遍历所有 ProcessStage
            target = self._stage_target(stage)                                 # 将 ProcessStage 转换为 target
            targets[target["object_id"]] = target                              # 按 object_id 保存 target

        stage_members = {                                                      # 收集所有 stage member 的 object_id
            member                                                               # stage member id
            for target in targets.values()                                     # 遍历已抽取的 stage target
            for member in target["members"]                                    # 遍历 stage target 的 members
        }

        for resource in self.graph.subjects(RDF.type, KG.Resource):            # 遍历所有 Resource
            object_id = self._object_id(resource)                              # 获取 Resource 的 object_id

            if object_id in stage_members:                                     # 如果 Resource 是某个 ProcessStage 的成员
                continue                                                       # 不再作为 member-isolated target 暴露

            target = self._resource_target(resource)                           # 将 Resource 转换为 target
            targets[target["object_id"]] = target                              # 按 object_id 保存 target

        return dict(sorted(targets.items()))                                   # 返回按 key 排序后的 target 索引

    def _stage_target(self, stage: URIRef) -> Dict[str, Any]:                  # 将 ProcessStage URI 转成 target dict
        object_id = self._object_id(stage)                                     # 提取 stage object_id

        members = [                                                            # 提取 stage 成员列表
            self._object_id(member)                                            # 将 member URI 转成 object_id
            for member in self.graph.objects(stage, KG.hasStageMember)         # 遍历 stage 的 hasStageMember 对象
            if isinstance(member, URIRef)                                      # 只接受 URIRef
        ]

        types = {"ProcessStage"}                                               # stage target 默认类型为 ProcessStage

        for obj in self.graph.objects(stage, KG.hasStageStructureType):        # 读取 stage 结构类型
            if isinstance(obj, URIRef):                                        # 只接受 URIRef
                types.add(self._local(obj))                                    # 添加本地名作为类型

        for obj in self.graph.objects(stage, KG.hasStageProcessType):          # 读取 stage 工艺类型
            if isinstance(obj, URIRef):                                        # 只接受 URIRef
                types.add(self._local(obj))                                    # 添加本地名作为类型

        for member_id in members:                                              # 遍历 stage members
            resource = self.resources.get(member_id)                           # 查找 member 对应的 Resource URI
            if resource is not None:                                           # 如果 Resource 存在
                types.update(self._resource_capabilities(resource))            # stage 继承 member 的 capability

        return {                                                               # 返回 stage target
            "object_id": object_id,                                            # stage id，例如 PG70
            "types": sorted(types),                                            # stage 类型集合
            "members": sorted(set(members)),                                   # stage 成员列表去重排序
            "parameters": {},                                                  # stage 本身不直接存参数，参数从 members 解析
        }

    def _resource_target(self, resource: URIRef) -> Dict[str, Any]:            # 将 Resource URI 转成 target dict
        object_id = self._object_id(resource)                                  # 提取 Resource object_id
        types = {"Resource"}                                                   # Resource target 默认类型

        flow_node = self._first_object(resource, KG.realizesFlowNode)          # 查找 Resource 实现的 flow node
        if flow_node is not None:                                              # 如果存在对应 flow node
            for rdf_type in self.graph.objects(flow_node, RDF.type):           # 读取 flow node 的 RDF 类型
                if isinstance(rdf_type, URIRef):                               # 只接受 URIRef
                    types.add(self._local(rdf_type))                           # 添加本地名作为 target 类型

        types.update(self._resource_capabilities(resource))                    # 根据行为模型补充 capability 类型

        return {                                                               # 返回 Resource target
            "object_id": object_id,                                            # Resource id，例如 OP20
            "types": sorted(types),                                            # target 类型集合
            "members": [],                                                     # 普通 Resource 没有 members
            "parameters": self._resource_parameters(resource, object_id),      # 提取 Resource 参数事实
        }

    def _resource_capabilities(self, resource: URIRef) -> set[str]:            # 根据模型边推导 Resource capability
        out: set[str] = set()                                                  # 初始化 capability 集合

        for edge, capability in CAPABILITY_BY_MODEL_EDGE.items():              # 遍历模型边到 capability 的映射
            if self._first_object(resource, edge) is not None:                 # 如果 Resource 有该模型边
                out.add(capability)                                            # 添加对应 capability

        return out                                                             # 返回 capability 集合

    def _resource_index(self) -> Dict[str, URIRef]:                            # 建立 Resource 索引
        return {                                                               # 返回 object_id -> Resource URI 字典
            self._object_id(resource): resource                                # key 为 object_id，value 为 Resource URI
            for resource in self.graph.subjects(RDF.type, KG.Resource)         # 遍历所有 Resource
            if isinstance(resource, URIRef)                                    # 只接受 URIRef
        }

    def _member_to_stage_index(self) -> Dict[str, str]:                        # 建立 stage member 到 stage 的索引
        out: Dict[str, str] = {}                                               # 初始化索引

        for target in self.targets.values():                                   # 遍历所有 target
            if "ProcessStage" not in target["types"]:                          # 如果 target 不是 ProcessStage
                continue                                                       # 跳过
            for member in target["members"]:                                   # 遍历 ProcessStage 成员
                out[member] = target["object_id"]                              # 记录 member -> stage_id

        for stage_id, rule in self.stage_rules.items():                        # 遍历 rules JSON 中的 stage rules
            for member in rule.get("members", []):                             # 遍历规则中声明的 members
                out[str(member)] = str(stage_id)                               # 补充 member -> stage_id

        return out                                                             # 返回反向索引

    # ------------------------------------------------------------------       # 分隔线：Parameter extraction
    # Parameter extraction                                                     # 参数抽取逻辑
    # ------------------------------------------------------------------       # 分隔线：Parameter extraction

    def _resource_parameters(self, resource: URIRef, object_id: str) -> Dict[str, Dict[str, Any]]:  # 提取 Resource 参数
        params: Dict[str, Dict[str, Any]] = {}                                 # 初始化参数字典

        for edge in MODEL_EDGES:                                               # 遍历 Resource 到行为模型的边
            for model in self.graph.objects(resource, edge):                   # 遍历该边上的模型对象
                if isinstance(model, URIRef):                                  # 只处理 URIRef 模型
                    params.update(self._model_parameters(model, object_id))    # 合并该模型下的参数事实

        return params                                                          # 返回参数字典

    def _model_parameters(self, model: URIRef, object_id: str) -> Dict[str, Dict[str, Any]]:  # 提取模型参数
        params: Dict[str, Dict[str, Any]] = {}                                 # 初始化参数字典

        for fact in self.graph.objects(model, KG.hasParameterFact):            # 遍历模型直接挂载的 ParameterFact
            if isinstance(fact, URIRef):                                       # 只处理 URIRef fact
                param = self._parameter_fact(fact, object_id)                  # 将 ParameterFact 转换成参数 dict
                if param is not None:                                          # 如果参数有效
                    params[param["name"]] = param                              # 按参数名保存参数

        for edge in CHILD_MODEL_EDGES:                                         # 遍历嵌套子模型边
            for child in self.graph.objects(model, edge):                      # 遍历子模型
                if isinstance(child, URIRef):                                  # 只处理 URIRef 子模型
                    params.update(self._model_parameters(child, object_id))    # 递归提取子模型参数

        return params                                                          # 返回模型参数字典

    def _parameter_fact(self, fact: URIRef, object_id: str) -> Optional[Dict[str, Any]]:  # 转换单个 ParameterFact
        parameter_type = self._first_object(fact, KG.hasParameterType)         # 读取参数类型 URI
        name = self._local(parameter_type)                                     # 将参数类型 URI 转为本地名

        if not name:                                                           # 如果参数类型缺失
            return None                                                        # 返回 None，表示该 fact 不可用

        value = (                                                              # 读取参数值
            self._first_literal(fact, KG.hasNumericValue)                      # 优先读取数值型 value
            or self._first_literal(fact, KG.hasBooleanValue)                   # 其次读取布尔型 value
            or self._first_literal(fact, KG.hasStringValue)                    # 最后读取字符串型 value
        )

        source = self._first_object(fact, KG.hasSourceOfTruth)                 # 读取 source-of-truth URI

        return {                                                               # 返回标准化参数事实
            "name": name,                                                      # 参数名，例如 ProcessingTime
            "value": self._to_float(value),                                    # 参数数值，无法转 float 时为 None
            "unit": self._literal_str(self._first_literal(fact, KG.hasParameterUnit)),  # 参数单位
            "locked": self._to_bool(self._first_literal(fact, KG.isLocked)),   # 只使用 RDF kg:isLocked 决定是否锁定
            "source_of_truth": self._local(source),                            # source-of-truth 本地名
        }

    # ------------------------------------------------------------------       # 分隔线：Rule matching
    # Rule matching                                                            # 规则匹配逻辑
    # ------------------------------------------------------------------       # 分隔线：Rule matching

    def _matching_targets(self, action_type: str, rule: Dict[str, Any]) -> List[Dict[str, Any]]:  # 找到匹配 target
        return [                                                               # 返回匹配 target 列表
            target                                                             # 当前 target
            for target in self.targets.values()                                # 遍历所有 target
            if self._target_matches(action_type, rule, target)                 # 保留匹配当前 action rule 的 target
        ]

    def _target_matches(self, action_type: str, rule: Dict[str, Any], target: Dict[str, Any]) -> bool:  # 判断 target 是否匹配
        if rule.get("allowed_targets"):                                        # 如果规则限定了具体 target
            if target["object_id"] not in set(rule["allowed_targets"]):        # 如果当前 target 不在 allowed_targets
                return False                                                   # 不匹配

        if rule.get("allowed_target_types"):                                   # 如果规则限定了 target 类型
            if not set(rule["allowed_target_types"]) & set(target["types"]):   # 如果没有类型交集
                return False                                                   # 不匹配

        stage_rule = self.stage_rules.get(target["object_id"])                 # 检查当前 target 是否有 stage-level rule
        if stage_rule is not None:                                             # 如果存在 stage-level rule
            allowed = set(stage_rule.get("allowed_stage_level_actions", []))   # 读取该 stage 允许的 action
            if action_type not in allowed:                                     # 如果当前 action 不在允许集合中
                return False                                                   # 不匹配

        parent_stage = self.member_to_stage.get(target["object_id"])           # 检查当前 target 是否是某个 stage 的 member
        if parent_stage is not None:                                           # 如果当前 target 属于某个 stage
            parent_rule = self.stage_rules.get(parent_stage, {})               # 读取 parent stage 的 rule
            disallowed = set(parent_rule.get("disallowed_member_isolated_actions", []))  # 读取禁止 member 单独执行的 action
            if action_type in disallowed:                                      # 如果当前 action 被禁止 member-isolated 执行
                if self.notes.get("disallow_member_isolated_actions_when_stage_scope_rule_exists", True):  # 检查 compiler note
                    return False                                               # 不匹配，必须走 stage-level target

        return True                                                            # 所有检查通过，target 匹配

    def _rule_supported(self, action_type: str, rule: Dict[str, Any]) -> bool: # 判断 compiler 是否支持该 action rule
        support = str(rule.get("compiler_support", "")).strip()               # 读取 compiler_support 字段

        if not support or support in {"parameter_action", "parameter_fact_action"}:  # 默认支持参数动作
            return True                                                        # 当前 compiler 支持

        if support in {"compound_policy_action", "topology_extension_action"}: # 对复杂策略和拓扑扩展动作做额外检查
            if rule.get("implementation_contract"):                            # 如果提供了实现契约
                return True                                                    # 当前 compiler 可接受
            self._skipped_rules[action_type] = f"unsupported compiler_support '{support}' without implementation_contract"  # 记录原因
            return False                                                       # 不支持没有 contract 的复杂动作

        self._skipped_rules[action_type] = f"unsupported compiler_support '{support}'"  # 记录未知 support 类型
        return False                                                           # 不支持

    # ------------------------------------------------------------------       # 分隔线：Action compilation
    # Action compilation                                                       # action 编译逻辑
    # ------------------------------------------------------------------       # 分隔线：Action compilation

    def _compile_for_target(                                                   # 为单个 target 编译 action
        self,                                                                  # 实例对象
        action_type: str,                                                      # action 类型
        rule: Dict[str, Any],                                                  # action rule
        target: Dict[str, Any],                                                # target dict
    ) -> List[Dict[str, Any]]:                                                 # 返回 action dict 列表
        if rule.get("parameter_mapping"):                                      # 如果 rule 映射到参数
            return self._compile_parameter_actions(action_type, rule, target)  # 编译参数型 action

        if rule.get("decision_variables"):                                     # 如果 rule 是决策变量包
            action = self._compile_decision_action(action_type, rule, target)  # 编译 compound decision action
            return [action] if action else []                                  # 有 action 则返回单元素列表，否则返回空列表

        self._skipped_rules.setdefault(                                        # 记录没有可编译内容的规则
            action_type,                                                       # action 类型
            "no parameter_mapping or decision_variables",                      # 跳过原因
        )
        return []                                                              # 返回空列表

    def _compile_parameter_actions(                                            # 编译参数型 action
        self,                                                                  # 实例对象
        action_type: str,                                                      # action 类型
        rule: Dict[str, Any],                                                  # action rule
        target: Dict[str, Any],                                                # target dict
    ) -> List[Dict[str, Any]]:                                                 # 返回 action dict 列表
        actions: List[Dict[str, Any]] = []                                     # 初始化 action 列表

        for parameter in rule.get("parameter_mapping", []):                    # 遍历 rule 映射的参数名
            resolution = self._resolve_parameter(target, parameter)            # 在 target 或 stage members 上解析参数

            if resolution is None:                                             # 如果 target 不具备该参数
                continue                                                       # 不生成 action

            fact = resolution["fact"]                                          # 取出解析得到的参数事实

            if fact["locked"]:                                                 # 如果 RDF kg:isLocked 为 true
                continue                                                       # 跳过该参数，不生成 action

            actions.append(                                                    # 添加 action candidate
                {                                                              # action candidate dict 开始
                    "action_id": f"{action_type}__{target['object_id']}__{parameter}",  # 稳定 action id
                    "action_type": action_type,                                # action 类型
                    "target": target["object_id"],                             # action 作用 target
                    "target_type": self._primary_type(target),                 # target 主类型
                    "parameter": parameter,                                    # 被修改的参数
                    "value_domain": self._value_domain(rule, parameter, fact), # 根据 rule 和当前值生成 value domain
                    "expanded_targets": resolution["expanded_targets"],        # stage-level action 展开到的成员对象
                    "preconditions": [],                                       # 预留前置条件字段
                    "hard_constraints": self._hard_constraints(rule, resolution),  # hard constraints
                    "repair_hints": list(rule.get("objective_hints", [])),     # objective hints / repair hints
                    "rationale": list(rule.get("examples", [])),               # 规则中的例子作为 rationale
                    "implementation_contract": dict(rule.get("implementation_contract", {}) or {}),  # 实现契约
                }                                                              # action candidate dict 结束
            )

        return actions                                                         # 返回该 target 的 action candidates

    def _compile_decision_action(                                              # 编译 compound decision action
        self,                                                                  # 实例对象
        action_type: str,                                                      # action 类型
        rule: Dict[str, Any],                                                  # action rule
        target: Dict[str, Any],                                                # target dict
    ) -> Optional[Dict[str, Any]]:                                             # 返回 action dict 或 None
        contract = dict(rule.get("implementation_contract", {}) or {})         # 读取 implementation contract

        if not contract:                                                       # 如果没有 contract
            return None                                                        # 不生成 compound decision action

        return {                                                               # 返回 compound decision action
            "action_id": f"{action_type}__{target['object_id']}__decision_bundle",  # action id
            "action_type": action_type,                                        # action 类型
            "target": target["object_id"],                                     # action target
            "target_type": self._primary_type(target),                         # target 主类型
            "parameter": "decision_bundle",                                    # 参数字段标记为 decision_bundle
            "value_domain": {                                                  # value domain 开始
                "type": "compound_decision",                                   # compound decision 类型
                "decision_variables": list(rule.get("decision_variables", [])),# 决策变量列表
            },
            "expanded_targets": list(target["members"]),                       # 对 stage target 展开成员
            "preconditions": [],                                               # 预留前置条件字段
            "hard_constraints": list(rule.get("hard_constraints", [])),         # hard constraints
            "repair_hints": list(rule.get("objective_hints", [])),             # objective hints / repair hints
            "rationale": list(rule.get("examples", [])),                       # rationale
            "implementation_contract": contract,                                # implementation contract
        }

    def _resolve_parameter(self, target: Dict[str, Any], parameter: str) -> Optional[Dict[str, Any]]:  # 解析 target 参数
        direct = target["parameters"].get(parameter)                            # 优先查找 target 自身参数

        if direct is not None:                                                  # 如果 target 自身有该参数
            return {                                                            # 返回 direct resolution
                "mode": "direct",                                               # 解析模式为 direct
                "fact": direct,                                                 # 参数事实
                "expanded_targets": [],                                         # direct action 不展开 target
            }

        if not target["members"]:                                               # 如果 target 没有 stage members
            return None                                                         # 无法解析参数

        member_facts = []                                                       # 初始化 stage member 参数事实列表

        for member_id in target["members"]:                                     # 遍历 stage members
            resource = self.resources.get(member_id)                            # 查找 member 对应 Resource URI

            if resource is None:                                                # 如果 member Resource 缺失
                return None                                                     # stage 参数解析失败

            params = self._resource_parameters(resource, member_id)             # 提取 member 参数
            fact = params.get(parameter)                                        # 读取目标参数

            if fact is None:                                                    # 如果任意 member 缺少该参数
                return None                                                     # stage 参数解析失败

            member_facts.append(fact)                                           # 保存 member 参数事实

        if not member_facts:                                                    # 如果没有成功收集任何 member fact
            return None                                                         # 返回 None

        return {                                                                # 返回 stage-member resolution
            "mode": "stage_member_parameter",                                   # 解析模式为 stage member 参数
            "fact": {                                                           # 聚合后的 stage-level 参数事实
                "name": parameter,                                              # 参数名
                "value": member_facts[0]["value"],                              # 使用第一个 member 的当前值作为代表值
                "unit": member_facts[0]["unit"],                                # 使用第一个 member 的单位
                "locked": any(f["locked"] for f in member_facts),               # 任一 member 被 RDF 锁定，则 stage-level action 锁定
                "source_of_truth": member_facts[0]["source_of_truth"],          # 使用第一个 member 的 source-of-truth
            },
            "expanded_targets": list(target["members"]),                        # stage action 展开到所有 members
        }

    # ------------------------------------------------------------------        # 分隔线：Output helpers
    # Output helpers                                                            # 输出辅助逻辑
    # ------------------------------------------------------------------        # 分隔线：Output helpers

    def _value_domain(self, rule: Dict[str, Any], parameter: str, fact: Dict[str, Any]) -> Dict[str, Any]:  # 构造 value domain
        current_value = fact.get("value")                                       # 读取参数当前值

        if rule.get("max_relative_increase") is not None:                       # 如果规则定义最大相对增加幅度
            max_delta = float(rule["max_relative_increase"])                    # 转为 float
            return {                                                            # 返回 relative increase domain
                "type": "relative_change",                                      # 类型为相对变化
                "direction": "increase",                                        # 方向为增加
                "current_value": current_value,                                 # 当前值
                "min": 0.0,                                                     # 最小变化比例
                "max": max_delta,                                               # 最大变化比例
                "suggested_values": self._relative_suggestions(max_delta),      # 建议变化比例
            }

        if rule.get("max_relative_decrease") is not None:                       # 如果规则定义最大相对减少幅度
            max_delta = float(rule["max_relative_decrease"])                    # 转为 float
            return {                                                            # 返回 relative decrease domain
                "type": "relative_change",                                      # 类型为相对变化
                "direction": "decrease",                                        # 方向为减少
                "current_value": current_value,                                 # 当前值
                "min": 0.0,                                                     # 最小变化比例
                "max": max_delta,                                               # 最大变化比例
                "suggested_values": self._relative_suggestions(max_delta),      # 建议变化比例
            }

        if parameter == "StorageCapacity":                                      # 如果参数是 StorageCapacity
            current = int(round(current_value or 1))                            # 将当前 capacity 转为整数
            return {                                                            # 返回整数范围 domain
                "type": "integer_range",                                        # 类型为整数范围
                "current_value": current,                                       # 当前 capacity
                "min": current + 1,                                             # 最小建议值为当前值加一
                "max": current + max(5, math.ceil(current * 0.5)),              # 最大值为当前值加 max(5, 50%)
                "suggested_values": [current + 1, current + 2, current + 5],    # 简单建议值
            }

        return {                                                                # 默认返回未指定 domain
            "type": "unspecified",                                              # 类型未指定
            "current_value": current_value,                                     # 当前值
        }

    def _hard_constraints(self, rule: Dict[str, Any], resolution: Dict[str, Any]) -> List[str]:  # 构造 hard constraints
        constraints = list(rule.get("hard_constraints", []))                    # 复制 rule 中的 hard constraints

        if resolution["mode"] == "stage_member_parameter":                      # 如果 action 来自 stage member 参数解析
            extra = "Stage-level parameter actions must be applied consistently to all expanded member resources."  # 一致性约束
            if extra not in constraints:                                        # 避免重复添加
                constraints.append(extra)                                       # 添加 stage-level 一致性约束

        return constraints                                                      # 返回 hard constraints

    def _relative_suggestions(self, max_delta: float) -> List[float]:            # 生成相对变化建议值
        return sorted({                                                         # 去重并排序
            round(max_delta * 0.25, 4),                                         # 最大幅度的 25%
            round(max_delta * 0.5, 4),                                          # 最大幅度的 50%
            round(max_delta, 4),                                                # 最大幅度
        })

    def _primary_type(self, target: Dict[str, Any]) -> str:                     # 选择 target 的主类型
        order = [                                                               # 类型优先级
            "ParallelStage",                                                    # 并行 stage 优先
            "AtomicStage",                                                      # 原子 stage
            "OperationProcess",                                                 # 操作工序
            "AssemblyProcess",                                                  # 装配工序
            "TransportProcess",                                                 # 输送工序
            "InventoryNode",                                                    # 库存节点
            "EntryNode",                                                        # 入口节点
            "ExitNode",                                                         # 出口节点
            "DemandNode",                                                       # 需求节点
            "ProcessStage",                                                     # 一般 ProcessStage
            "Resource",                                                         # 一般 Resource
        ]

        types = set(target["types"])                                            # 转成集合便于查找

        for item in order:                                                      # 按优先级遍历
            if item in types:                                                   # 如果 target 具有该类型
                return item                                                     # 返回该类型作为主类型

        return target["types"][0] if target["types"] else "Unknown"             # fallback 到第一个类型或 Unknown

    def _dedupe(self, actions: List[Dict[str, Any]]) -> List[Dict[str, Any]]:   # 按 action_id 去重
        by_id = {action["action_id"]: action for action in actions}             # 后出现的同 id action 覆盖前者
        return [by_id[key] for key in sorted(by_id)]                            # 按 action_id 排序返回

    # ------------------------------------------------------------------        # 分隔线：IO / RDF helpers
    # IO / RDF helpers                                                          # IO 与 RDF 辅助函数
    # ------------------------------------------------------------------        # 分隔线：IO / RDF helpers

    def _default_output_path(self) -> Path:                                     # 生成默认输出路径
        name = self.rules_path.stem                                             # 取 rules 文件名，不含扩展名
        if name.endswith("_rules"):                                             # 如果文件名以 _rules 结尾
            name = name[:-6] + "_action_space"                                  # 替换成 _action_space
        else:                                                                   # 如果不是 _rules 命名
            name = name + "_action_space"                                       # 直接追加 _action_space

        return (self.project_root / "models" / f"{name}.json").resolve()        # 返回 kg/models 下的默认路径

    @property                                                                   # 声明只读属性
    def project_root(self) -> Path:                                             # 返回 kg 包根目录
        return Path(__file__).resolve().parents[1]                              # 当前文件 kg/action_space.py 的 parents[1] 是项目中的 kg 上一级逻辑根

    def _load_rules(self) -> Dict[str, Any]:                                    # 读取 rules JSON
        return json.loads(self.rules_path.read_text(encoding="utf-8"))          # 以 UTF-8 读取并解析 JSON

    def _validate_rules(self) -> None:                                          # 校验 rules JSON
        if str(self.rules_payload.get("schema_version", "")) != "2.0":          # 检查 schema_version
            raise ValueError("Action rules must use schema_version '2.0'.")     # schema_version 不匹配时报错

        if not isinstance(self.rules_payload.get("action_rules"), dict):        # 检查 action_rules 是否为对象
            raise TypeError("Action rules file must contain object field 'action_rules'.")  # 类型错误时报错

    def _assert_exists(self, path: Path, label: str) -> None:                   # 检查路径存在
        if not path.exists():                                                   # 如果路径不存在
            raise FileNotFoundError(f"Missing {label}: {path}")                 # 抛出明确错误

    def _first_object(self, subject: URIRef, predicate: URIRef) -> Optional[URIRef]:  # 获取第一个 URI 对象
        for obj in self.graph.objects(subject, predicate):                      # 遍历 subject-predicate 的 objects
            if isinstance(obj, URIRef):                                         # 如果 object 是 URIRef
                return obj                                                      # 返回第一个 URIRef
        return None                                                             # 没有 URIRef object 则返回 None

    def _first_literal(self, subject: URIRef, predicate: URIRef) -> Optional[Literal]:  # 获取第一个 Literal 对象
        for obj in self.graph.objects(subject, predicate):                      # 遍历 subject-predicate 的 objects
            if isinstance(obj, Literal):                                        # 如果 object 是 Literal
                return obj                                                      # 返回第一个 Literal
        return None                                                             # 没有 Literal object 则返回 None

    def _object_id(self, uri: URIRef) -> str:                                   # 从 URI 提取业务 object_id
        name = self._local(uri)                                                 # 先取 URI 本地名

        for prefix in (                                                         # 需要剥离的 URI 本地名前缀
            "Resource_",                                                        # Resource 前缀
            "Stage_",                                                           # Stage 前缀
            "Model_",                                                           # Model 前缀
            "Policy_",                                                          # Policy 前缀
            "Fact_",                                                            # Fact 前缀
            "Variant_",                                                         # Variant 前缀
            "State_",                                                           # State 前缀
        ):
            if name.startswith(prefix):                                         # 如果本地名带该前缀
                return name[len(prefix):]                                       # 剥离前缀后返回

        return name                                                             # 没有已知前缀则直接返回本地名

    def _local(self, value: Any) -> str:                                        # 将 URI 或任意值转为本地名
        if value is None:                                                       # 如果值为空
            return ""                                                           # 返回空字符串

        text = str(value)                                                       # 转成字符串

        if "#" in text:                                                         # 如果是 hash namespace URI
            return text.rsplit("#", 1)[-1]                                      # 返回 # 后的本地名

        if "/" in text:                                                         # 如果是 slash URI
            return text.rsplit("/", 1)[-1]                                      # 返回最后一个 / 后的本地名

        return text                                                             # 普通字符串直接返回

    def _literal_str(self, value: Any) -> str:                                  # 将 Literal 转成字符串
        return "" if value is None else str(value)                              # None 转空字符串，否则转 str

    def _to_float(self, value: Any) -> Optional[float]:                         # 尝试将值转成 float
        if value is None:                                                       # 如果值为空
            return None                                                         # 返回 None

        try:                                                                    # 尝试转换
            return float(str(value))                                            # 先转字符串再转 float
        except Exception:                                                       # 任意转换失败
            return None                                                         # 返回 None

    def _to_bool(self, value: Any) -> bool:                                     # 将 RDF Literal 转成 bool
        if value is None:                                                       # 如果值为空
            return False                                                        # 默认 False

        text = str(value).strip().lower()                                       # 标准化字符串
        return text in {"true", "1", "yes", "y"}                                # 识别常见 true 表达