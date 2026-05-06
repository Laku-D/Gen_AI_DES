import os
import re
import time
import sys
import json
from pathlib import Path

from matplotlib import pyplot as plt
from openai import OpenAI

from agents.builder import ModelBuilder
from agents.optimizer import Modeloptimizer
from agents.adapter import Modeladaptor
from agents.evaluator import Evaluater
from agents.cpdagent import CPD

from kg.scenario_loader import ScenarioLoader
from kg.builder_grounding_summary import compile_builder_grounding_summary
from kg.action_space import ActionSpaceCompiler
from kg.pipeline_loader import (
    load_scenario_inputs_via_config,
    build_scenario_ir_via_config,
    build_graph_path_for_run,
)
from kg.builders.rdf_graph_builder import RDFGraphBuilder

from helpers.other_helpers import (
    save_model,
    remove_code_wrappers,
    retrieve_KPIs,
    visualize_results,
)


# --- Auto-save matplotlib figures to runs\<exp>\fig via env vars ---
def _patch_matplotlib_show_for_autosave():
    orig_show = plt.show

    def _safe_name(s: str) -> str:
        s = s.strip() if s else "figure"
        s = re.sub(r'[\\/:*?"<>|]+', "_", s)
        s = re.sub(r"\s+", "_", s)
        return s[:80] if len(s) > 80 else s

    def patched_show(*args, **kwargs):
        fig_dir = os.getenv("GENAI_DES_FIG_DIR", "")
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

                name = _safe_name(title) if title else f"fig_{num}"
                out = Path(fig_dir) / f"{name}_{ts}.png"

                try:
                    fig.savefig(out, dpi=200, bbox_inches="tight")
                except Exception:
                    pass

        return orig_show(*args, **kwargs)

    plt.show = patched_show


_patch_matplotlib_show_for_autosave()


# --- Tee stdout/stderr to log file (full interactive trace) ---
_log_path = os.getenv("GENAI_DES_LOG_FILE", "").strip()
_log_f = None

if _log_path:
    Path(_log_path).parent.mkdir(parents=True, exist_ok=True)
    _log_f = open(_log_path, "w", encoding="utf-8", buffering=1)

    _stdout = sys.stdout
    _stderr = sys.stderr

    class _Tee:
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

    sys.stdout = _Tee(_stdout, _log_f)
    sys.stderr = _Tee(_stderr, _log_f)


def pretty_json(payload) -> str:
    return json.dumps(payload, ensure_ascii=False, indent=2, default=str)


def normalize_optimizer_output(suggestions):
    """
    Convert optimizer output into structured proposal records.

    Preferred KG-enhanced shape:
    {
        "selected_actions": [
            {
                "action_id": ...,
                "action_type": ...,
                "target": ...,
                "parameter": ...,
                "chosen_value": ...,
                "generated_instruction": ...
            }
        ],
        "instructions": [...]
    }

    Legacy-compatible shape:
    {
        "instructions": [...]
    }
    """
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

    # Legacy / fallback normalization
    for item in raw_steps:
        if isinstance(item, str):
            text = item.strip()

        elif isinstance(item, dict):
            text = (
                item.get("instruction")
                or item.get("description")
                or item.get("code_change")
                or ""
            ).strip()

        else:
            text = str(item).strip()

        if text:
            proposal_records.append(
                {
                    "source": "optimizer_legacy",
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
                    "instruction": text,
                }
            )

    return proposal_records


client = OpenAI()


def main():
    # ---- Scenario selection ----
    scenario_id = os.getenv("GENAI_DES_SCENARIO", "sample")

    scenario_loader = ScenarioLoader(r".\config\scenarios")
    scenario = scenario_loader.load(scenario_id)

    input_mode = scenario["input_mode"]
    blueprint_active_path = scenario["blueprints"]["active_path"]
    blueprint_utilization_path = scenario["blueprints"]["utilization_path"]

    final_path = os.getenv(
        "GENAI_DES_RUN_DIR",
        scenario.get("artifacts", {}).get("default_run_dir", r".\runs\baseline"),
    )

    kg_cfg = scenario.get("kg", {})

    # ---- Build graph for this run from scenario-configured IR pipeline ----
    graph_path_for_this_run = ""

    if kg_cfg.get("enabled", False) or kg_cfg.get("builder_grounding_enabled", False):
        ir = build_scenario_ir_via_config(scenario)

        graph_output_path = build_graph_path_for_run(
            final_path=final_path,
            scenario_id=scenario_id,
        )

        rdf_builder = RDFGraphBuilder(output_path=graph_output_path)
        graph = rdf_builder.build_from_ir(ir)
        saved_graph_path = rdf_builder.save()

        graph_path_for_this_run = str(Path(saved_graph_path).resolve())

        print("Scenario graph built from ScenarioIR.")
        print(f"Scenario graph triples: {len(graph)}")
        print(f"Scenario graph path: {graph_path_for_this_run}")

    # ---- Compile KG-derived action space for optimizer ----
    action_space_payload = None

    if kg_cfg.get("enabled", False):
        if not graph_path_for_this_run:
            raise ValueError(
                "KG is enabled, but graph_path_for_this_run is empty."
            )

        action_space_output_path = str(
            (Path(final_path) / "kg" / f"{scenario_id}_action_space.json").resolve()
        )

        action_compiler = ActionSpaceCompiler(
            data_graph_path=graph_path_for_this_run,
            ontology_path=kg_cfg["ontology_path"],
            rules_path=kg_cfg["rules_path"],
            output_path=action_space_output_path,
        )

        action_space_path = action_compiler.save_json()

        action_space_payload = {
            "summary": action_compiler.summarize(),
            "actions": action_compiler.compile_as_dicts(),
        }

        print(f"KG-derived action space saved to: {action_space_path}")
        print("Action space summary:")
        print(pretty_json(action_space_payload["summary"]))

    else:
        print("KG action space is disabled for this scenario.")

    # ---- Load scenario inputs ----
    loaded = load_scenario_inputs_via_config(scenario)

    stations_md = loaded["stations_md"]
    sequence_text = loaded["sequence_text"]
    buffers_info_specific = loaded["buffers_info"]
    defect_info = loaded["defect_info"]
    cpd_info = loaded["cpd_info"]
    source_summary = loaded["source_summary"]

    mode_names = {
        "eventlog": "eventlog mode",
        "parameter": "parameter mode",
    }
    mode_name = mode_names.get(input_mode, f"{input_mode} mode")

    print(f"Using scenario: {scenario_id}")
    print(f"Input mode: {mode_name}")

    for key, value in source_summary.items():
        if key not in {"input_mode", "mode_name"}:
            print(f"{key}: {value}")

    print(stations_md)
    print("")
    print(sequence_text)

    # ---- Read the blueprint ----
    manual_bottleneck = input(
        "Do you want to work with the utilization for bottleneck analysis (type 1) "
        "or the active period (type 2)? Enter 1 or 2 "
    ).strip().lower()

    if manual_bottleneck == "1":
        with open(blueprint_utilization_path, "r", encoding="utf-8") as f:
            blueprint_code = f.read()

    elif manual_bottleneck == "2":
        with open(blueprint_active_path, "r", encoding="utf-8") as f:
            blueprint_code = f.read()

    else:
        raise IndexError("Please enter 1 or 2.")

    # ---- Compile builder grounding summary ----
    builder_grounding_summary = ""

    if kg_cfg.get("builder_grounding_enabled", False):
        if not graph_path_for_this_run:
            raise ValueError(
                "builder_grounding_enabled is True, but graph_path_for_this_run is empty."
            )

        builder_grounding_summary = compile_builder_grounding_summary(
            data_graph_path=graph_path_for_this_run
        )

    # ---- Scenario-specific manual builder notes ----
    builder_notes = scenario.get("builder_notes", [])

    if isinstance(builder_notes, str):
        builder_notes = [builder_notes]

    manual_note = ""

    if builder_notes:
        manual_note = "Scenario-specific builder notes:\n- " + "\n- ".join(builder_notes)

    # ---- Build baseline model ----
    builder = ModelBuilder(client)

    model_code = builder.build(
        blueprint_code=blueprint_code,
        stations_table_md=stations_md,
        sequence_text=sequence_text,
        buffers=buffers_info_specific,
        defects=defect_info,
        manual_note=manual_note,
        builder_grounding_summary=builder_grounding_summary,
    )

    clean_initial_model = remove_code_wrappers(model_code)

    save_model(clean_initial_model, final_path, "initial_model.py")
    init_model_path = os.path.join(final_path, "initial_model.py")

    # ---- Manual adaptation of initial model (Nils flow preserved) ----
    manual = input(
        "Do you want to manually edit the initial model before proceeding? (y/n): "
    ).strip().lower()

    if manual == "y":
        print(f" Please open and edit:\n  {init_model_path}\n When you're done, save it and press Enter.")
        input()

        with open(init_model_path, "r", encoding="utf-8") as f:
            clean_initial_model = f.read()

        print("Loaded your manually adapted model.")

    # ---- Baseline simulation / KPI retrieval ----
    kpis_original = retrieve_KPIs(clean_initial_model, "Original model")

    results = []
    results.append(kpis_original)

    print(kpis_original)

    # ---- Optimizer ----
    optimizer = Modeloptimizer(client)

    suggestions = optimizer.optimize(
        model_code=clean_initial_model,
        action_space=action_space_payload,
    )

    print("Optimizer selected proposals:")
    print(pretty_json(suggestions))

    proposal_records = normalize_optimizer_output(suggestions)
    # ---- Human manual input (Nils flow preserved) ----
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

    # ---- Reconstruct Nils-style step_list for CPD ----
    step_list = [
        record["instruction"]
        for record in proposal_records
        if record.get("instruction")
    ]

    # ---- CPD check (Nils flow preserved) ----
    cpdexpert = CPD(client)
    print(cpdexpert.evaluatecpd(step_list, cpd_info))

    # ---- Adapt all proposals ----
    for idx, record in enumerate(proposal_records, start=1):
        step = record["instruction"]

        adaptor = Modeladaptor(client)

        adapted_model = adaptor.adapter(
            original_code=clean_initial_model,
            instruction=step,
            proposal_record=record,
            final_path=final_path,
            multi_agent_setting=False,
            index_model=idx,
        )

        results.append(adapted_model)

    print(results)

    # ---- Evaluate all results ----
    evaluator = Evaluater(client)
    print(evaluator.evaluate(results))

    visualize_results(results)
    plt.show()


if __name__ == "__main__":
    main()