import os
import re
import sys
import json
import time
from pathlib import Path

from matplotlib import pyplot as plt
from openai import OpenAI

from agents.builder import ModelBuilder
from agents.optimizer import Modeloptimizer
from agents.adapter import Modeladaptor
from agents.evaluator import Evaluater
from agents.cpdagent import CPD

from kg.scenario_loader import ScenarioLoader
from kg.builders.rdf_graph_builder import RDFGraphBuilder
from kg.builder_grounding_summary import compile_builder_inputs_from_graph
from kg.builder_input_loader import load_builder_text_inputs
from kg.action_space import ActionSpaceCompiler

from helpers.other_helpers import (
    save_model,
    remove_code_wrappers,
    retrieve_KPIs,
    visualize_results,
)


def _patch_matplotlib_show_for_autosave():
    orig_show = plt.show

    def _safe_name(s: str) -> str:
        s = s.strip() if s else "figure"
        s = re.sub(r'[\\/:*?"<>|]+', "_", s)
        s = re.sub(r"\s+", "_", s)
        return s[:80]

    def patched_show(*args, **kwargs):
        fig_dir = os.getenv("GENAI_DES_FIG_DIR", "").strip()
        ts = os.getenv("GENAI_DES_RUN_TS", time.strftime("%Y%m%d_%H%M%S"))

        if fig_dir:
            Path(fig_dir).mkdir(parents=True, exist_ok=True)

            for num in plt.get_fignums():
                fig = plt.figure(num)

                title = ""
                if getattr(fig, "_suptitle", None) is not None and fig._suptitle is not None:
                    title = fig._suptitle.get_text() or ""

                if not title and fig.axes:
                    title = fig.axes[0].get_title() or ""

                out = Path(fig_dir) / f"{_safe_name(title or f'fig_{num}')}_{ts}.png"

                try:
                    fig.savefig(out, dpi=200, bbox_inches="tight")
                except Exception:
                    pass

        return orig_show(*args, **kwargs)

    plt.show = patched_show


def _setup_logging():
    log_path = os.getenv("GENAI_DES_LOG_FILE", "").strip()

    if not log_path:
        return

    Path(log_path).parent.mkdir(parents=True, exist_ok=True)
    log_file = open(log_path, "w", encoding="utf-8", buffering=1)

    stdout = sys.stdout
    stderr = sys.stderr

    class Tee:
        def __init__(self, *streams):
            self.streams = streams

        def write(self, data):
            for stream in self.streams:
                stream.write(data)
                stream.flush()

        def flush(self):
            for stream in self.streams:
                stream.flush()

        def isatty(self):
            return any(getattr(stream, "isatty", lambda: False)() for stream in self.streams)

    sys.stdout = Tee(stdout, log_file)
    sys.stderr = Tee(stderr, log_file)


def pretty_json(payload) -> str:
    return json.dumps(payload, ensure_ascii=False, indent=2, default=str)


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

    print(f"KG-derived action space saved to: {saved_path}")
    print("Action space summary:")
    print(pretty_json(payload["summary"]))

    return payload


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


def make_manual_note(scenario: dict) -> str:
    notes = scenario.get("builder_notes", [])

    if isinstance(notes, str):
        notes = [notes]

    if not notes:
        return ""

    return "Scenario-specific builder notes:\n- " + "\n- ".join(notes)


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
    _setup_logging()
    _patch_matplotlib_show_for_autosave()

    client = OpenAI()

    scenario_id = os.getenv("GENAI_DES_SCENARIO", "sample")
    scenario_loader = ScenarioLoader(r".\config\scenarios")
    scenario = scenario_loader.load(scenario_id)
    scenario_id = scenario["scenario_id"]

    final_path = os.getenv(
        "GENAI_DES_RUN_DIR",
        scenario.get("artifacts", {}).get("default_run_dir", r".\runs\baseline"),
    )
    Path(final_path).mkdir(parents=True, exist_ok=True)

    graph_info = build_run_graph(scenario_loader, scenario, final_path)

    print("Scenario graph built from ScenarioIR.")
    print(f"Scenario graph triples: {graph_info['triple_count']}")
    print(f"Scenario graph path: {graph_info['path']}")

    action_space_payload = compile_action_space(scenario, final_path)

    builder_inputs = compile_builder_inputs_from_graph(scenario["kg"]["data_graph_path"])
    aux_inputs = load_builder_text_inputs(scenario)

    stations_md = builder_inputs["stations_md"]
    sequence_text = builder_inputs["sequence_text"]
    source_summary = builder_inputs["source_summary"]
    builder_grounding_summary = builder_inputs["builder_grounding_summary"]
    cpd_info = aux_inputs["cpd_info"]

    print_source_inputs(scenario_id, source_summary, stations_md, sequence_text)

    blueprint_code = choose_blueprint(scenario)

    builder = ModelBuilder(client)
    model_code = builder.build(
        blueprint_code=blueprint_code,
        stations_table_md=stations_md,
        sequence_text=sequence_text,
        buffers="",
        defects="",
        manual_note=make_manual_note(scenario),
        builder_grounding_summary=builder_grounding_summary,
    )

    clean_initial_model = remove_code_wrappers(model_code)
    save_model(clean_initial_model, final_path, "initial_model.py")
    init_model_path = os.path.join(final_path, "initial_model.py")

    manual = input("Do you want to manually edit the initial model before proceeding? (y/n): ").strip().lower()

    if manual == "y":
        print(f" Please open and edit:\n  {init_model_path}\n When you're done, save it and press Enter.")
        input()

        with open(init_model_path, "r", encoding="utf-8") as f:
            clean_initial_model = f.read()

        print("Loaded your manually adapted model.")

    kpis_original = retrieve_KPIs(clean_initial_model, "Original model")

    results = [kpis_original]
    print(kpis_original)

    optimizer = Modeloptimizer(client)
    suggestions = optimizer.optimize(
        model_code=clean_initial_model,
        action_space=action_space_payload,
    )

    print("Optimizer selected proposals:")
    print(pretty_json(suggestions))

    proposal_records = normalize_optimizer_output(suggestions)

    human_input = input(
        "Do you want to manually add one change to the model? "
        "If yes please answer with the change (leave blank to skip): "
    ).strip()

    if human_input:
        print("Added human input.")
        proposal_records.append(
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

    if not proposal_records:
        raise ValueError("No proposal records available after optimizer selection.")

    step_list = [record["instruction"] for record in proposal_records if record.get("instruction")]

    cpdexpert = CPD(client)
    print(cpdexpert.evaluatecpd(step_list, cpd_info))

    for idx, record in enumerate(proposal_records, start=1):
        adaptor = Modeladaptor(client)

        adapted_model = adaptor.adapter(
            original_code=clean_initial_model,
            instruction=record["instruction"],
            proposal_record=record,
            final_path=final_path,
            multi_agent_setting=True,
            index_model=idx,
        )

        results.append(adapted_model)

    print(results)

    evaluator = Evaluater(client)
    print(evaluator.evaluate(results))

    visualize_results(results)
    plt.show()


if __name__ == "__main__":
    main()