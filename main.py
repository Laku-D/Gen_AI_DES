import os
from pathlib import Path                                                       

from matplotlib import pyplot as plt
from openai import OpenAI
from phoenix.otel import register
from opentelemetry import trace

from agents.builder import ModelBuilder
from agents.optimizer import Modeloptimizer
from agents.adapter import Modeladaptor
from agents.evaluator import Evaluater
from agents.cpdagent import CPD

from kg.scenario_loader import ScenarioLoader                                  
from kg.builders.rdf_graph_builder import RDFGraphBuilder
from kg.sparql_views import compile_builder_input_from_graph, compile_intermediate_repr_from_graph
from kg.builder_input_loader import load_builder_text_inputs                    
from kg.action_space import ActionSpaceCompiler                                 

from runtime.logging import setup_logging                                      
from runtime.plotting import patch_matplotlib_show_for_autosave                
from runtime.json_io import pretty_json                                         

from helpers.other_helpers import (
    save_model,
    remove_code_wrappers,
    retrieve_KPIs,
    visualize_results,
)


tracer_provider = register(
    project_name="Gen_AI_DES_token_monitoring",
    auto_instrument=True,
)

tracer = trace.get_tracer("gen_ai_des")

client = OpenAI()                                                      


# ------------------------------------------------------------------
# 构建本轮实验的 run-local RDF graph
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
# 编译 KG-derived action space
# ------------------------------------------------------------------
def compile_action_space(scenario: dict, final_path: str | Path) -> dict:
    kg_cfg = scenario.get("kg", {})

    if not kg_cfg.get("enabled", False):
        raise ValueError("kg.enabled must be true because optimizer proposals are constrained by the KG-derived action space.")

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

    if not payload["actions"]:                                                 # 如果 action space 为空，提前报错，避免浪费后续 API 调用
        raise ValueError(
            "KG-derived action space is empty. Check RDF kg:isLocked values, "
            "action_rules parameter mappings, and target capability facts."
        )

    print(f"KG-derived action space saved to: {saved_path}")

    return payload


# ------------------------------------------------------------------
# 标准化 optimizer 输出，兼容简单 step_list，也兼容当前 KG action-space 的结构化 proposal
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
# 人工进行 blueprint 选择，路径从 scenario 配置读取
# ------------------------------------------------------------------
def choose_blueprint(scenario: dict) -> str:
    manual_bottleneck = input(
        "Do you want to work with the utilization for bottleneck analysis (type 1), "
        "the active period (type 2), or the RDF-only utilization blueprint (type 3)? "
        "Enter 1, 2, or 3 "
    ).strip().lower()

    if manual_bottleneck == "1":
        path = scenario["blueprints"]["utilization_path"]
    elif manual_bottleneck == "2":
        path = scenario["blueprints"]["active_path"]
    elif manual_bottleneck == "3":
        path = scenario["blueprints"]["utilization_rdf_path"]
    else:
        raise IndexError("Please enter 1, 2, or 3.")

    with open(path, "r", encoding="utf-8") as f:
        return f.read()

def main():
    # ------------------------------------------------------------------
    # 1. Runtime setup
    # ------------------------------------------------------------------
    setup_logging()
    patch_matplotlib_show_for_autosave()

    # ------------------------------------------------------------------
    # 2. Input preparation
    #scenario -> input-mode-specific IR extractor -> ScenarioIR -> RDF graph
    # ------------------------------------------------------------------
    scenario_id = os.environ["GENAI_DES_SCENARIO"]
    scenario_loader = ScenarioLoader(r".\config\scenarios")                    # 读取 scenario 配置目录
    scenario = scenario_loader.load(scenario_id)                                # 加载当前 scenario
    scenario_id = scenario["scenario_id"]                                       # 使用 scenario 配置中的规范化 id

    final_path = os.environ["GENAI_DES_RUN_DIR"]                               # 输出目录来自环境变量
    Path(final_path).mkdir(parents=True, exist_ok=True)

    graph_info = build_run_graph(scenario_loader, scenario, final_path)

    print("Scenario graph built from ScenarioIR.")
    print(f"Scenario graph triples: {graph_info['triple_count']}")
    print(f"Scenario graph path: {graph_info['path']}")

    run_data_graph_path = scenario["kg"]["data_graph_path"]                     # 本轮 run-local RDF graph 路径

    # ------------------------------------------------------------------
    # 2.1 Compile KG-derived ordered builder input
    # RDF/KG -> SPARQL/RDFLib views -> builder_input.json
    # ------------------------------------------------------------------
    builder_input_payload = compile_builder_input_from_graph(run_data_graph_path)

    builder_input_path = Path(final_path) / "kg" / f"{scenario_id}_builder_input.json"
    builder_input_path.parent.mkdir(parents=True, exist_ok=True)
    builder_input_path.write_text(
        pretty_json(builder_input_payload),
        encoding="utf-8",
    )

    print(f"KG-derived builder input saved to: {builder_input_path}")

    # ------------------------------------------------------------------
    # 2.2 Compile KG-derived action space
    # RDF/KG + rules JSON -> action_space.json
    # ------------------------------------------------------------------
    action_space_payload = compile_action_space(scenario, final_path)

    aux_inputs = load_builder_text_inputs(scenario)
    cpd_info = aux_inputs["cpd_info"]                                           # CPD 信息从 scenario 辅助输入读取

    # ------------------------------------------------------------------
    # 3. Blueprint selection and initial model generation
    # ------------------------------------------------------------------
    blueprint_code = choose_blueprint(scenario)                                 # 人工选择， blueprint 路径来自 scenario
    runtime_config = scenario["simulation_control"]                             # 仿真运行参数来自 scenario JSON

    # 中间表示：SPARQL 拓扑推断 → Markdown 表格 → LLM 直接使用
    ir_markdown = compile_intermediate_repr_from_graph(
        run_data_graph_path,
        runtime_config,
    )

    builder = ModelBuilder(client)

    with tracer.start_as_current_span("agent.builder_and_inspector"):
        model_code = builder.build(
            blueprint_code=blueprint_code,
            ir_markdown=ir_markdown,
            runtime_config=runtime_config,
        )

    clean_initial_model = remove_code_wrappers(model_code)
    save_model(clean_initial_model, final_path, "initial_model.py")
    init_model_path = os.path.join(final_path, "initial_model.py")

    # ------------------------------------------------------------------
    # 4. Manual adaptation-允许人工手动修正 initial_model.py
    # ------------------------------------------------------------------
    manual = input("Do you want to manually edit the initial model before proceeding? (y/n): ").strip().lower()

    if manual == "y":
        print(f" Please open and edit:\n  {init_model_path}\n When you're done, save it and press Enter.")
        input()

        with open(init_model_path, "r", encoding="utf-8") as f:
            clean_initial_model = f.read()

        print("Loaded your manually adapted model.")

    # ------------------------------------------------------------------
    # 5. Baseline KPI retrieval-运行 initial model 并获取 baseline KPI
    # ------------------------------------------------------------------
    kpis_original = retrieve_KPIs(clean_initial_model, "Original model")

    results = []
    results.append(kpis_original)
    print(kpis_original)

    # ------------------------------------------------------------------
    # 6. Optimizer proposal generation
    # optimizer.optimize(model_code=clean_initial_model, action_space=action_space_payload)
    # ------------------------------------------------------------------
    optimizer = Modeloptimizer(client)
    with tracer.start_as_current_span("agent.optimizer"):
        suggestions = optimizer.optimize(
            model_code=clean_initial_model,
            action_space=action_space_payload,
        )

    print("Optimizer selected proposals:")
    print(pretty_json(suggestions))

    proposal_records = normalize_optimizer_output(suggestions)                  # 将 optimizer 输出转为统一 proposal record

    human_input = input(
        "Do you want to manually add one change to the model? "
        "If yes please answer with the change (leave blank to skip): "
    ).strip()

    if human_input:
        print("Added human input.")
        proposal_records.append(                                                # 人工输入也转成 proposal record，而不是直接 append 字符串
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

    if not proposal_records:                                                    # 如果没有任何 proposal，明确失败
        raise ValueError("No proposal records available after optimizer selection.")

    step_list = [                                                               # CPD 仍然接收 Nils-style instruction list
        record["instruction"]
        for record in proposal_records
        if record.get("instruction")
    ]

    # ------------------------------------------------------------------
    # 7. CPD safety check
    # ------------------------------------------------------------------
    cpdexpert = CPD(client)

    with tracer.start_as_current_span("agent.cpd"):
        cpd_report = cpdexpert.evaluatecpd(step_list, cpd_info)
        print(cpd_report)
    # ------------------------------------------------------------------
    # 8. Model adaptation loop
    # ------------------------------------------------------------------
    for idx, record in enumerate(proposal_records, start=1):
        adaptor = Modeladaptor(client)

        with tracer.start_as_current_span(f"agent.adapter.step{idx}"):
            adapted_model = adaptor.adapter(
                original_code=clean_initial_model,
                instruction=record["instruction"],
                final_path=final_path,
                multi_agent_setting=True,
                index_model=idx,
            )

        results.append(adapted_model)

    print(results)

    # ------------------------------------------------------------------
    # 9. Evaluation and visualization
    # ------------------------------------------------------------------
    evaluator = Evaluater(client)
    print(evaluator.evaluate(results))

    visualize_results(results)
    plt.show()


if __name__ == "__main__":
    main()