import os
from pathlib import Path                                                       # 新增：用于创建 run-local 输出目录和 KG artifact 路径

from matplotlib import pyplot as plt
from openai import OpenAI

from agents.builder import ModelBuilder
from agents.optimizer import Modeloptimizer
from agents.adapter import Modeladaptor
from agents.evaluator import Evaluater
from agents.cpdagent import CPD

from kg.scenario_loader import ScenarioLoader                                  # 新增：从 config/scenarios 读取 scenario 配置
from kg.builders.rdf_graph_builder import RDFGraphBuilder                       # 新增：把 ScenarioIR 编译成 run-local RDF graph
from kg.builder_grounding_summary import compile_builder_inputs_from_graph      # 新增：从 RDF graph 生成 builder 所需 stations_md / sequence_text
from kg.builder_input_loader import load_builder_text_inputs                    # 新增：读取 CPD 等辅助文本输入
from kg.action_space import ActionSpaceCompiler                                 # 新增：由 RDF graph + action_rules 编译 KG-derived action space

from runtime.logging import setup_logging                                       # 新增：runtime 日志初始化，已从 main 抽出
from runtime.plotting import patch_matplotlib_show_for_autosave                 # 新增：图像自动保存 patch，已从 main 抽出
from runtime.json_io import pretty_json                                         # 新增：JSON 格式化输出工具，已从 main 抽出

from helpers.other_helpers import (
    save_model,
    remove_code_wrappers,
    retrieve_KPIs,
    visualize_results,
)


client = OpenAI()                                                              # 修改：使用环境变量中的 OpenAI API 配置，不再硬编码 api_key


# ------------------------------------------------------------------
# 新增：构建本轮实验的 run-local RDF graph
# 作用：替代 Nils 原版中的 eventlog -> metrics 输入准备方式
# ------------------------------------------------------------------
def build_run_graph(scenario_loader: ScenarioLoader, scenario: dict, final_path: str | Path) -> dict:
    kg_cfg = scenario.get("kg", {})

    if not kg_cfg.get("enabled", False):
        raise ValueError("kg.enabled must be true because Builder inputs are compiled from the run-local RDF graph.")

    scenario_id = scenario["scenario_id"]
    graph_path = Path(final_path) / "kg" / f"{scenario_id}_graph.ttl"
    graph_path.parent.mkdir(parents=True, exist_ok=True)

    ir = scenario_loader.build_ir(scenario)

    graph_builder = RDFGraphBuilder(output_path=str(graph_path.resolve()))
    graph = graph_builder.build_from_ir(ir)
    saved_path = str(Path(graph_builder.save()).resolve())

    scenario["kg"]["data_graph_path"] = saved_path

    return {
        "path": saved_path,
        "triple_count": len(graph),
    }


# ------------------------------------------------------------------
# 新增：编译 KG-derived action space
# 作用：在 Nils 原版 optimizer 之前加入 KG 约束与候选动作空间
# ------------------------------------------------------------------
def compile_action_space(scenario: dict, final_path: str | Path) -> dict | None:
    kg_cfg = scenario.get("kg", {})

    if not kg_cfg.get("enabled", False):
        print("KG action space is disabled for this scenario.")
        return None

    data_graph_path = kg_cfg.get("data_graph_path")

    if not data_graph_path:
        raise ValueError("scenario['kg']['data_graph_path'] is missing. Build the run-local RDF graph first.")

    scenario_id = scenario["scenario_id"]
    output_path = Path(final_path) / "kg" / f"{scenario_id}_action_space.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    compiler = ActionSpaceCompiler(
        data_graph_path=data_graph_path,
        ontology_path=kg_cfg["ontology_path"],
        rules_path=kg_cfg["rules_path"],
        output_path=str(output_path.resolve()),
    )

    saved_path = compiler.save_json()

    payload = {
        "summary": compiler.summarize(),
        "actions": compiler.compile_as_dicts(),
    }

    if not payload["actions"]:                                                 # 新增：如果 action space 为空，提前报错，避免浪费后续 API 调用
        raise ValueError(
            "KG-derived action space is empty. Check RDF kg:isLocked values, "
            "action_rules parameter mappings, and target capability facts."
        )

    print(f"KG-derived action space saved to: {saved_path}")
    print("Action space summary:")
    print(pretty_json(payload["summary"]))

    return payload


# ------------------------------------------------------------------
# 新增：标准化 optimizer 输出
# 作用：兼容 Nils 原版的简单 step_list，也兼容当前 KG action-space 的结构化 proposal
# ------------------------------------------------------------------
def normalize_optimizer_output(suggestions):
    proposal_records = []

    if isinstance(suggestions, dict):
        selected_actions = suggestions.get("selected_actions", [])

        if isinstance(selected_actions, list) and selected_actions:
            for item in selected_actions:
                if not isinstance(item, dict):
                    continue

                instruction = (
                    item.get("generated_instruction")
                    or item.get("instruction")
                    or item.get("description")
                    or ""
                ).strip()

                if not instruction:
                    continue

                proposal_records.append(
                    {
                        "source": "optimizer_action_space",
                        "action_id": item.get("action_id"),
                        "action_type": item.get("action_type"),
                        "target": item.get("target"),
                        "target_type": item.get("target_type"),
                        "parameter": item.get("parameter"),
                        "chosen_value": item.get("chosen_value"),
                        "expanded_targets": item.get("expanded_targets", []),
                        "hard_constraints": item.get("hard_constraints", []),
                        "repair_hints": item.get("repair_hints", []),
                        "justification": item.get("justification", ""),
                        "instruction": instruction,
                    }
                )

            if proposal_records:
                return proposal_records

        raw_steps = (
            suggestions.get("instructions")
            or suggestions.get("improvements")
            or suggestions.get("suggestions")
            or []
        )

    elif isinstance(suggestions, list):
        raw_steps = suggestions

    else:
        raise ValueError("Unexpected format from optimizer.")

    for item in raw_steps:
        if isinstance(item, str):
            instruction = item.strip()
        elif isinstance(item, dict):
            instruction = (
                item.get("instruction")
                or item.get("description")
                or item.get("code_change")
                or ""
            ).strip()
        else:
            instruction = str(item).strip()

        if instruction:
            proposal_records.append(
                {
                    "source": "optimizer_free_text",
                    "action_id": None,
                    "action_type": None,
                    "target": None,
                    "target_type": None,
                    "parameter": None,
                    "chosen_value": None,
                    "expanded_targets": [],
                    "hard_constraints": [],
                    "repair_hints": [],
                    "justification": "",
                    "instruction": instruction,
                }
            )

    return proposal_records


# ------------------------------------------------------------------
# 修改：保留 Nils 原版的 blueprint 选择逻辑，但路径从 scenario 配置读取
# ------------------------------------------------------------------
def choose_blueprint(scenario: dict) -> str:
    manual_bottleneck = input(
        "Do you want to work with the utilization for bottleneck analysis (type 1) "
        "or the active period (type 2)? Enter 1 or 2 "
    ).strip().lower()

    if manual_bottleneck == "1":
        path = scenario["blueprints"]["utilization_path"]
    elif manual_bottleneck == "2":
        path = scenario["blueprints"]["active_path"]
    else:
        raise IndexError("Please enter 1 or 2.")

    with open(path, "r", encoding="utf-8") as f:
        return f.read()


# ------------------------------------------------------------------
# 新增：从 scenario 配置生成 builder manual_note
# 作用：保留 Nils 原版 manual_note 机制，但不再把说明硬编码在 main.py 里
# ------------------------------------------------------------------
def make_manual_note(scenario: dict) -> str:
    notes = scenario.get("builder_notes", [])

    if isinstance(notes, str):
        notes = [notes]

    if not notes:
        return ""

    return "Scenario-specific builder notes:\n- " + "\n- ".join(notes)


# ------------------------------------------------------------------
# 新增：打印 RDF-derived 输入摘要
# 作用：对应 Nils 原版中的 print(stations_md) 和 print(sequence_text)
# ------------------------------------------------------------------
def print_source_inputs(scenario_id: str, source_summary: dict, stations_md: str, sequence_text: str) -> None:
    print(f"Using scenario: {scenario_id}")
    print(f"Input mode: {source_summary.get('mode_name', source_summary.get('input_mode', 'rdf_graph'))}")

    for key, value in source_summary.items():
        if key not in {"input_mode", "mode_name"}:
            print(f"{key}: {value}")

    print(stations_md)
    print("")
    print(sequence_text)


def main():
    # ------------------------------------------------------------------
    # 1. Runtime setup
    # 对应 Nils 原版 main 开始前的环境准备；这里只是把日志和图像保存工具模块化
    # ------------------------------------------------------------------
    setup_logging()                                                            # 新增：根据 GENAI_DES_LOG_FILE 写日志
    patch_matplotlib_show_for_autosave()                                        # 新增：根据 GENAI_DES_FIG_DIR 自动保存 matplotlib 图

    # ------------------------------------------------------------------
    # 2. Input preparation
    # Nils 原版：
    #   eventlog.load -> preprocess -> metrics.compute -> to_sequence_text
    # 当前项目：
    #   scenario -> ScenarioIR -> RDF graph -> stations_md / sequence_text
    # ------------------------------------------------------------------
    scenario_id = os.getenv("GENAI_DES_SCENARIO", "cfs_line")                   # 修改：默认 scenario 改为 cfs_line
    scenario_loader = ScenarioLoader(r".\config\scenarios")                    # 新增：读取 scenario 配置目录
    scenario = scenario_loader.load(scenario_id)                                # 新增：加载当前 scenario
    scenario_id = scenario["scenario_id"]                                       # 新增：使用 scenario 配置中的规范化 id

    final_path = os.getenv(                                                     # 修改：输出目录来自环境变量或 scenario 默认配置
        "GENAI_DES_RUN_DIR",
        scenario.get("artifacts", {}).get("default_run_dir", r".\runs\baseline"),
    )
    Path(final_path).mkdir(parents=True, exist_ok=True)                         # 新增：确保本轮 run 目录存在

    graph_info = build_run_graph(scenario_loader, scenario, final_path)         # 新增：构建 run-local RDF graph

    print("Scenario graph built from ScenarioIR.")                              # 新增：打印 graph 构建状态
    print(f"Scenario graph triples: {graph_info['triple_count']}")              # 新增：打印 triple 数量
    print(f"Scenario graph path: {graph_info['path']}")                         # 新增：打印 graph 保存路径

    action_space_payload = compile_action_space(scenario, final_path)           # 新增：编译 KG-derived action space

    builder_inputs = compile_builder_inputs_from_graph(                         # 新增：从 RDF graph 生成 Builder 输入
        scenario["kg"]["data_graph_path"]
    )
    aux_inputs = load_builder_text_inputs(scenario)                             # 新增：读取 CPD 等辅助输入

    stations_md = builder_inputs["stations_md"]                                 # 修改：与 Nils 原版 stations_md 同角色，但来源为 RDF
    sequence_text = builder_inputs["sequence_text"]                             # 修改：与 Nils 原版 sequence_text 同角色，但来源为 RDF
    source_summary = builder_inputs["source_summary"]                           # 新增：输入来源摘要，用于调试
    builder_grounding_summary = builder_inputs["builder_grounding_summary"]     # 新增：传给 Builder 的 KG grounding 信息
    cpd_info = aux_inputs["cpd_info"]                                           # 修改：CPD 信息从 scenario 辅助输入读取

    print_source_inputs(scenario_id, source_summary, stations_md, sequence_text) # 修改：等价于 Nils 原版打印 stations_md 和 sequence_text

    # ------------------------------------------------------------------
    # 3. Blueprint selection and initial model generation
    # 对应 Nils 原版：选择 blueprint，然后调用 ModelBuilder.build()
    # ------------------------------------------------------------------
    blueprint_code = choose_blueprint(scenario)                                 # 修改：保留人工选择，但 blueprint 路径来自 scenario

    builder = ModelBuilder(client)
    model_code = builder.build(
        blueprint_code=blueprint_code,
        stations_table_md=stations_md,
        sequence_text=sequence_text,
        buffers="",                                                            # 修改：buffer 信息已经由 RDF-derived stations_md / grounding 提供
        defects="",                                                            # 修改：defect 信息已经由 RDF-derived grounding 提供
        manual_note=make_manual_note(scenario),                                # 修改：manual_note 从 scenario 配置生成
        builder_grounding_summary=builder_grounding_summary,                    # 新增：把 KG grounding 信息传给当前项目的 Builder
    )

    clean_initial_model = remove_code_wrappers(model_code)
    save_model(clean_initial_model, final_path, "initial_model.py")
    init_model_path = os.path.join(final_path, "initial_model.py")

    # ------------------------------------------------------------------
    # 4. Manual adaptation
    # 对应 Nils 原版：允许人工手动修正 initial_model.py
    # ------------------------------------------------------------------
    manual = input("Do you want to manually edit the initial model before proceeding? (y/n): ").strip().lower()

    if manual == "y":
        print(f" Please open and edit:\n  {init_model_path}\n When you're done, save it and press Enter.")
        input()

        with open(init_model_path, "r", encoding="utf-8") as f:
            clean_initial_model = f.read()

        print("Loaded your manually adapted model.")

    # ------------------------------------------------------------------
    # 5. Baseline KPI retrieval
    # 对应 Nils 原版：运行 initial model 并获取 baseline KPI
    # ------------------------------------------------------------------
    kpis_original = retrieve_KPIs(clean_initial_model, "Original model")

    results = []
    results.append(kpis_original)
    print(kpis_original)

    # ------------------------------------------------------------------
    # 6. Optimizer proposal generation
    # Nils 原版：optimizer.optimize(model_code=clean_initial_model)
    # 当前项目：额外传入 KG-derived action_space，约束和 grounding 优化建议
    # ------------------------------------------------------------------
    optimizer = Modeloptimizer(client)
    suggestions = optimizer.optimize(
        model_code=clean_initial_model,
        action_space=action_space_payload,                                      # 新增：把 KG action-space 传给 optimizer
    )

    print("Optimizer selected proposals:")                                      # 修改：更明确地打印 optimizer 输出
    print(pretty_json(suggestions))                                             # 修改：用统一 JSON formatter 输出

    proposal_records = normalize_optimizer_output(suggestions)                  # 新增：将 optimizer 输出转为统一 proposal record

    human_input = input(
        "Do you want to manually add one change to the model? "
        "If yes please answer with the change (leave blank to skip): "
    ).strip()                                                                   # 修改：不再 lower，避免破坏人工输入中的对象名大小写

    if human_input:
        print("Added human input.")
        proposal_records.append(                                                # 修改：人工输入也转成 proposal record，而不是直接 append 字符串
            {
                "source": "human_manual_input",
                "action_id": None,
                "action_type": None,
                "target": None,
                "target_type": None,
                "parameter": None,
                "chosen_value": None,
                "expanded_targets": [],
                "hard_constraints": [],
                "repair_hints": [],
                "justification": "",
                "instruction": human_input,
            }
        )

    if not proposal_records:                                                    # 新增：如果没有任何 proposal，明确失败
        raise ValueError("No proposal records available after optimizer selection.")

    step_list = [                                                               # 修改：CPD 仍然接收 Nils-style instruction list
        record["instruction"]
        for record in proposal_records
        if record.get("instruction")
    ]

    # ------------------------------------------------------------------
    # 7. CPD safety check
    # 对应 Nils 原版：检查建议是否触碰 critical process definitions
    # ------------------------------------------------------------------
    cpdexpert = CPD(client)
    print(cpdexpert.evaluatecpd(step_list, cpd_info))

    # ------------------------------------------------------------------
    # 8. Model adaptation loop
    # 对应 Nils 原版：每条建议生成一个 adapted model
    # ------------------------------------------------------------------
    for idx, record in enumerate(proposal_records, start=1):
        adaptor = Modeladaptor(client)

        adapted_model = adaptor.adapter(
            original_code=clean_initial_model,
            instruction=record["instruction"],
            proposal_record=record,                                             # 新增：把 KG action metadata 传给当前项目的 adapter
            final_path=final_path,
            multi_agent_setting=True,                                           # 修改：当前项目默认使用 multi-agent adaptation
            index_model=idx,
        )

        results.append(adapted_model)

    print(results)

    # ------------------------------------------------------------------
    # 9. Evaluation and visualization
    # 对应 Nils 原版：Evaluator 总结结果，然后 visualize_results，最后 plt.show()
    # ------------------------------------------------------------------
    evaluator = Evaluater(client)
    print(evaluator.evaluate(results))

    visualize_results(results)
    plt.show()


if __name__ == "__main__":
    main()