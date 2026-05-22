from __future__ import annotations                                                   # 允许类型标注延迟解析，减少运行时类型解析负担

import json                                                                          # 用于读取 scenario JSON 文件
from copy import deepcopy                                                             # 用于复制原始 scenario dict，避免直接修改 raw JSON
from importlib import import_module                                                   # 用于根据 "module:function" 动态导入 IR extractor
from pathlib import Path                                                              # 用于路径拼接、路径解析、文件存在性检查
from typing import Any, Callable                                                      # Any 用于通用 dict 内容；Callable 用于 extractor 函数类型


REQUIRED_IR_FIELDS = (                                                                # ontology-v2 ScenarioIR 必须具有的核心集合字段
    "flow_nodes",                                                                     # FlowNode 列表
    "resources",                                                                      # Resource 列表
    "flow_edges",                                                                     # FlowEdge 列表
    "process_stages",                                                                 # ProcessStage 列表
    "product_variants",                                                               # ProductVariant 列表
    "fulfillment_states",                                                             # FulfillmentState 列表
    "demand_policies",                                                                # DemandPolicy 列表
    "defect_policies",                                                                # DefectPolicy 列表
    "production_calendar_policies",                                                   # ProductionCalendarPolicy 列表
    "source_refs",                                                                    # SourceRef 列表
)


class ScenarioLoader:                                                                 # 只负责加载 scenario、校验、路径解析、调用 IR extractor
    def __init__(                                                                     # 构造 ScenarioLoader
        self,                                                                         # 当前对象
        scenarios_dir: str = r".\config\scenarios",                                   # scenario JSON 所在目录
        project_root: str | Path | None = None,                                       # 项目根目录；不传则自动推断
    ) -> None:                                                                        # 构造函数不返回值
        self.project_root = Path(project_root).resolve() if project_root else Path(__file__).resolve().parents[1]  # 项目根目录
        self.scenarios_dir = Path(scenarios_dir)                                      # scenario 目录转 Path

        if not self.scenarios_dir.is_absolute():                                      # 如果 scenario 目录是相对路径
            self.scenarios_dir = (self.project_root / self.scenarios_dir).resolve()   # 解析为项目根目录下的绝对路径

    def load(self, scenario_id: str) -> dict[str, Any]:                               # 加载并返回规范化后的 scenario dict
        path = self.scenarios_dir / f"{scenario_id}.json"                             # 拼出 config/scenarios/<scenario_id>.json

        if not path.exists():                                                         # 如果 scenario 文件不存在
            raise FileNotFoundError(f"Scenario file not found: {path}")                # 报错并指出缺失文件

        with path.open("r", encoding="utf-8") as f:                                   # 用 UTF-8 打开 JSON 文件
            raw = json.load(f)                                                        # 读取 JSON 为 Python dict

        scenario = self._normalize(raw, scenario_id)                                  # 补齐默认 section 并解析路径
        self._validate(scenario)                                                      # 校验 scenario schema 和关键文件路径
        return scenario                                                               # 返回可供 main.py 使用的 scenario

    def build_ir(self, scenario: dict[str, Any]):                                     # 根据 scenario 里的 ir_extractor 构建 ScenarioIR
        spec = scenario.get("pipeline", {}).get("ir_extractor", "")                   # 读取 pipeline.ir_extractor

        if not spec:                                                                  # 如果没有配置 extractor
            raise ValueError(                                                         # 抛出配置错误
                f"Scenario '{scenario.get('scenario_id', '<unknown>')}' is missing "   # 错误信息前半
                "'pipeline.ir_extractor'."                                            # 错误信息后半
            )

        extractor = self._resolve_callable(spec)                                      # 把 "module:function" 解析成函数
        ir = extractor(scenario)                                                      # 调用 extractor，生成 ScenarioIR
        self._assert_ir(ir, spec)                                                     # 校验 extractor 返回 ontology-v2 IR
        return ir                                                                     # 返回 ScenarioIR

    def _normalize(self, raw: dict[str, Any], scenario_id: str) -> dict[str, Any]:      # 规范化 scenario dict
        if not isinstance(raw, dict):                                                  # 如果 JSON 顶层不是对象
            raise ValueError(f"Scenario '{scenario_id}' must be a JSON object.")        # 报错

        scenario = deepcopy(raw)                                                       # 深拷贝，避免修改原始 raw
        scenario.setdefault("scenario_id", scenario_id)                                # 如果没写 scenario_id，则用文件名
        scenario.setdefault("pipeline", {})                                            # 确保 pipeline section 存在
        scenario.setdefault("kg", {})                                                  # 确保 kg section 存在
        scenario.setdefault("data_sources", {})                                        # 确保 data_sources section 存在
        scenario.setdefault("blueprints", {})                                          # 确保 blueprints section 存在
        scenario.setdefault("builder_inputs", {})                                      # 确保 builder_inputs section 存在
        scenario.setdefault("builder_notes", [])                                       # 确保 builder_notes 存在
        scenario.setdefault("artifacts", {})                                           # 确保 artifacts section 存在
        scenario["kg"].setdefault("enabled", False)                                    # kg.enabled 默认 False
        scenario["kg"].setdefault("builder_grounding_enabled", False)                  # builder_grounding_enabled 默认 False

        return self._resolve_paths(scenario)                                           # 解析所有 *_path / *_dir / *_paths 字段

    def _resolve_paths(self, obj: Any) -> Any:                                          # 递归解析路径字段
        if isinstance(obj, dict):                                                       # 如果当前对象是 dict
            out = {}                                                                    # 创建输出 dict

            for key, value in obj.items():                                              # 遍历每个字段
                if isinstance(value, str) and (key.endswith("_path") or key.endswith("_dir")):  # 单路径字段
                    out[key] = self._abs_path(value)                                    # 转成绝对路径
                elif isinstance(value, list) and key.endswith("_paths"):                # 多路径字段
                    out[key] = [self._abs_path(x) if isinstance(x, str) else x for x in value]  # 逐个转绝对路径
                else:                                                                   # 非路径字段
                    out[key] = self._resolve_paths(value)                               # 递归处理嵌套结构

            return out                                                                  # 返回处理后的 dict

        if isinstance(obj, list):                                                       # 如果当前对象是 list
            return [self._resolve_paths(x) for x in obj]                                # 递归处理每个元素

        return obj                                                                      # 普通值原样返回

    def _abs_path(self, value: str) -> str:                                              # 把 repo-relative 路径转为绝对路径
        path = Path(value)                                                              # 字符串转 Path

        if path.is_absolute():                                                          # 如果已经是绝对路径
            return str(path)                                                            # 原样返回

        return str((self.project_root / path).resolve())                                # 否则按项目根目录解析

    def _validate(self, scenario: dict[str, Any]) -> None:                               # 校验 scenario schema
        scenario_id = scenario.get("scenario_id", "<unknown>")                           # 取 scenario_id 供报错使用
        input_mode = scenario.get("input_mode")                                          # 读取 input_mode
        kg_cfg = scenario.get("kg", {})                                                  # 读取 kg section

        self._require(scenario, "input_mode", scenario_id)                               # 顶层必须有 input_mode
        self._require_section(scenario, "pipeline", ["ir_extractor"], scenario_id)        # pipeline 必须有 ir_extractor
        self._require_section(scenario, "blueprints", ["active_path", "utilization_path"], scenario_id)  # 必须有两份 blueprint
        self._validate_simulation_control(scenario, scenario_id)                         # simulation_control 只允许来自 scenario JSON

        if input_mode == "parameter":                                                    # parameter 模式
            self._require_section(scenario, "data_sources", ["parameter_workbook_path"], scenario_id)  # 必须有 workbook 路径
            self._exists(scenario["data_sources"]["parameter_workbook_path"], scenario_id, "data_sources.parameter_workbook_path")  # 检查 workbook 存在
        elif input_mode == "eventlog":                                                   # eventlog 模式
            self._require_section(scenario, "data_sources", ["eventlog_path"], scenario_id)  # 必须有 eventlog 路径
            self._exists(scenario["data_sources"]["eventlog_path"], scenario_id, "data_sources.eventlog_path")  # 检查 eventlog 存在
        else:                                                                            # 其他模式
            raise ValueError(                                                            # 报错
                f"Scenario '{scenario_id}' has unsupported input_mode='{input_mode}'."    # 明确指出不支持的 input_mode
            )

        self._exists(scenario["blueprints"]["active_path"], scenario_id, "blueprints.active_path")  # 检查 active blueprint 存在
        self._exists(scenario["blueprints"]["utilization_path"], scenario_id, "blueprints.utilization_path")  # 检查 utilization blueprint 存在

        if kg_cfg.get("builder_grounding_enabled", False) and not kg_cfg.get("enabled", False):  # 如果启用 grounding 但未启用 KG
            raise ValueError(                                                            # 报错
                f"Scenario '{scenario_id}' has builder_grounding_enabled=true but kg.enabled=false."  # 配置矛盾
            )

        if kg_cfg.get("enabled", False):                                                 # 如果启用 KG
            self._require_section(scenario, "kg", ["ontology_path", "rules_path"], scenario_id)  # 只要求 ontology/rules，不能要求 data_graph_path
            self._exists(kg_cfg["ontology_path"], scenario_id, "kg.ontology_path")        # 检查 ontology 文件存在
            self._exists(kg_cfg["rules_path"], scenario_id, "kg.rules_path")              # 检查 rules 文件存在

        for key, value in scenario.get("builder_inputs", {}).items():                    # 遍历辅助文本路径
            if isinstance(value, str) and key.endswith("_path") and value:                # 只检查非空 *_path 字段
                self._exists(value, scenario_id, f"builder_inputs.{key}")                 # 检查辅助文本文件存在


    def _validate_simulation_control(self, scenario: dict[str, Any], scenario_id: str) -> None:  # 校验 JSON 中的仿真运行控制参数
        payload = scenario.get("simulation_control")                                      # 仿真控制必须由 scenario JSON 显式提供

        if not isinstance(payload, dict):                                                  # 缺失或类型不正确
            raise ValueError(f"Scenario '{scenario_id}' is missing section 'simulation_control'.")

        required = ("simulation_time_s", "warm_up_time_s", "replications")               # Builder runtime contract 必需字段
        missing = [key for key in required if key not in payload or payload[key] in (None, "")]
        if missing:
            raise ValueError(f"Scenario '{scenario_id}' is missing simulation_control fields: {missing}.")

        try:
            simulation_time_s = float(payload["simulation_time_s"])                       # 仿真总时长，单位秒
            warm_up_time_s = float(payload["warm_up_time_s"])                             # warm-up 时长，单位秒
            replications = int(payload["replications"])                                  # replication 次数
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Scenario '{scenario_id}' has invalid numeric values in simulation_control."
            ) from exc

        if simulation_time_s <= 0:
            raise ValueError(f"Scenario '{scenario_id}' simulation_control.simulation_time_s must be greater than 0.")

        if warm_up_time_s < 0:
            raise ValueError(f"Scenario '{scenario_id}' simulation_control.warm_up_time_s must be greater than or equal to 0.")

        if warm_up_time_s >= simulation_time_s:
            raise ValueError(f"Scenario '{scenario_id}' simulation_control.warm_up_time_s must be smaller than simulation_time_s.")

        if replications <= 0:
            raise ValueError(f"Scenario '{scenario_id}' simulation_control.replications must be a positive integer.")

        payload["simulation_time_s"] = simulation_time_s                                  # 规范化类型，后续 runtime_block 直接使用
        payload["warm_up_time_s"] = warm_up_time_s                                        # 规范化类型
        payload["replications"] = replications                                            # 规范化类型

    def _require(self, obj: dict[str, Any], key: str, scenario_id: str) -> None:           # 要求 dict 有某个非空 key
        if key not in obj or obj[key] in (None, ""):                                      # key 缺失或为空
            raise ValueError(f"Scenario '{scenario_id}' is missing required key '{key}'.") # 报错

    def _require_section(                                                                 # 要求某个 section 有若干字段
        self,                                                                             # 当前对象
        scenario: dict[str, Any],                                                         # scenario dict
        section: str,                                                                     # section 名
        keys: list[str],                                                                  # 必需字段列表
        scenario_id: str,                                                                 # scenario id
    ) -> None:                                                                            # 无返回值
        payload = scenario.get(section)                                                    # 取 section

        if not isinstance(payload, dict):                                                  # section 不存在或不是 dict
            raise ValueError(f"Scenario '{scenario_id}' is missing section '{section}'.")   # 报错

        for key in keys:                                                                  # 遍历必需字段
            if key not in payload or payload[key] in (None, ""):                          # 字段缺失或为空
                raise ValueError(                                                         # 报错
                    f"Scenario '{scenario_id}' is missing field '{section}.{key}'."         # 指出缺失字段
                )

    def _exists(self, path_str: str, scenario_id: str, field: str) -> None:                 # 检查路径是否存在
        path = Path(path_str)                                                             # 转成 Path

        if not path.exists():                                                             # 文件不存在
            raise FileNotFoundError(                                                       # 报错
                f"Scenario '{scenario_id}' references missing path for '{field}': {path}"   # 指出哪个字段的路径不存在
            )

    def _resolve_callable(self, spec: str) -> Callable[..., Any]:                          # 把 "module:function" 解析成函数对象
        if ":" not in spec:                                                               # 如果没有冒号
            raise ValueError(f"Invalid callable spec '{spec}'. Expected 'module:function'.")  # 报错

        module_name, function_name = [part.strip() for part in spec.split(":", 1)]         # 拆分 module 和 function

        if not module_name or not function_name:                                           # 任一部分为空
            raise ValueError(f"Invalid callable spec '{spec}'.")                           # 报错

        module = import_module(module_name)                                                # 动态导入 module
        fn = getattr(module, function_name)                                                # 从 module 获取函数

        if not callable(fn):                                                              # 如果不是可调用对象
            raise TypeError(f"Resolved object '{spec}' is not callable.")                  # 报错

        return fn                                                                         # 返回函数

    def _assert_ir(self, ir: Any, extractor_spec: str) -> None:                            # 校验 extractor 返回 ontology-v2 ScenarioIR-like 对象
        if not hasattr(ir, "scenario_id"):                                                 # 必须有 scenario_id
            raise TypeError(f"IR extractor '{extractor_spec}' returned object without scenario_id.")  # 报错

        missing = [name for name in REQUIRED_IR_FIELDS if not hasattr(ir, name)]            # 找缺失字段

        if missing:                                                                        # 如果有缺失字段
            raise TypeError(                                                               # 报错
                f"IR extractor '{extractor_spec}' returned invalid ScenarioIR; missing {missing}."  # 指出缺失字段
            )

        non_lists = [name for name in REQUIRED_IR_FIELDS if not isinstance(getattr(ir, name), list)]  # 找非 list 字段

        if non_lists:                                                                      # 如果有字段不是 list
            raise TypeError(                                                               # 报错
                f"IR extractor '{extractor_spec}' returned invalid ScenarioIR; non-list fields {non_lists}."  # 指出字段
            )