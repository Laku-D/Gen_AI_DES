import os
import re
import time
import sys
from pathlib import Path
from matplotlib import pyplot as plt
from openai import OpenAI
from processmining import eventlog, metrics
from agents.builder import ModelBuilder
from agents.optimizer import Modeloptimizer
from agents.adapter import Modeladaptor
from agents.evaluator import Evaluater
from agents.cpdagent import CPD
from helpers.other_helpers import save_model, remove_code_wrappers, retrieve_KPIs, visualize_results

from kg.constraint_store import ConstraintStore
from gates.proposal_gate import ProposalGate
from gates.model_gate import ModelGate
from gates.output_gate import OutputGate
from gates.report_io import save_gate_report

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
            for s in self.streams:
                s.write(data)
                s.flush()

        def flush(self):
            for s in self.streams:
                s.flush()

        def isatty(self):
            return any(getattr(s, "isatty", lambda: False)() for s in self.streams)

    sys.stdout = _Tee(_stdout, _log_f)
    sys.stderr = _Tee(_stderr, _log_f)


client = OpenAI()


def main():
    # ---- Scenario selection ----
    scenario_id = os.getenv("GENAI_DES_SCENARIO", "sample")
    constraint_store = ConstraintStore(scenario_id)
    scenario = constraint_store.get_scenario()

    eventlog_path = scenario["data_sources"]["eventlog_path"]
    blueprint_active_path = scenario["blueprints"]["active_path"]
    blueprint_utilization_path = scenario["blueprints"]["utilization_path"]
    buffers_info_specific = scenario["builder_inputs"]["buffers_info"]
    defect_info = scenario["builder_inputs"]["defect_info"]
    cpd_info = scenario["builder_inputs"]["cpd_info"]
    final_path = os.getenv(
        "GENAI_DES_RUN_DIR",
        scenario.get("artifacts", {}).get("default_run_dir", r".\runs\baseline")
    )
    proposal_constraints = constraint_store.load_proposal_constraints()

    if not eventlog_path:
        raise ValueError(
            f"Scenario '{scenario_id}' does not define a runnable eventlog_path yet."
        )

    print(f"Using scenario: {scenario_id}")
    print(f"Event log: {eventlog_path}")

    # ---- Load and preprocess event log ----
    df_raw = eventlog.load(eventlog_path)
    df_clean = eventlog.preprocess(df_raw)
    stations_md = metrics.compute(df_clean).to_string(index=False)
    sequence_text = eventlog.to_sequence_text(df_clean)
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

    # ---- Build baseline model ----
    builder = ModelBuilder(client)
    model_code = builder.build(
        blueprint_code=blueprint_code,
        stations_table_md=stations_md,
        sequence_text=sequence_text,
        buffers=buffers_info_specific,
        defects=defect_info,
        manual_note="Production stops Mon–Fri 13:00-13:30."
    )

    clean_initial_model = remove_code_wrappers(model_code)
    save_model(clean_initial_model, final_path, "initial_model.py")
    init_model_path = os.path.join(final_path, "initial_model.py")

    # ---- Manual review/edit of baseline model (always offered, as in the original workflow) ----
    manual = input("Do you want to manually edit the initial model before proceeding? (y/n): ").strip().lower()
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
    suggestions = optimizer.optimize(model_code=clean_initial_model)

    print(suggestions)

    if isinstance(suggestions, dict):
        raw_steps = (
            suggestions.get("instructions")
            or suggestions.get("improvements")
            or suggestions.get("suggestions")
            or []
        )
    elif isinstance(suggestions, list):
        raw_steps = suggestions
    else:
        raise ValueError("Unexpected format from optimizer")

    step_list = []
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
            step_list.append(text)

    # ---- Manual extra proposal (must also pass Gate 1) ----
    human_input = input(
        "Do you want to manually add one change to the model? "
        "If yes please answer with the change (leave blank to skip): "
    ).strip().lower()
    if human_input:
        print("Added human input.")
        step_list.append(human_input)

    # ---- Gate 1: Proposal Gate ----
    gate1 = ProposalGate(proposal_constraints)
    gate1_report = gate1.validate_step_list(step_list)
    save_gate_report(gate1_report, final_path, "gate1_proposal_report.json")

    print("Gate 1 report:")
    print(gate1_report)

    step_list = gate1_report["accepted"]

    if not step_list:
        print("Gate 1 rejected all proposals. No valid adaptation step remains.")
        print(results)
        evaluator = Evaluater(client)
        print(evaluator.evaluate(results))
        visualize_results(results)
        plt.show()
        return

    # ---- Gate 2: Model Gate (static, non-blocking) ----
    gate2 = ModelGate(
        known_equipment=proposal_constraints.get("known_equipment", []),
        known_supporting_objects=proposal_constraints.get("known_supporting_objects", []),
        require_energy_markers=False
    )

    # ---- Gate 3: Output Gate (static, non-blocking) ----
    gate3 = OutputGate(
        require_energy_metric=False,
        min_throughput_ratio=0.5,
        max_wip_ratio=2.0,
        max_energy_ratio=1.2
    )


    # ---- Legacy CPD agent (kept for comparison / debugging) ----
    cpdexpert = CPD(client)
    print(cpdexpert.evaluatecpd(step_list, cpd_info))

    # ---- Adapt accepted proposals + non-blocking Gate 2 checks ----
    for idx, step in enumerate(step_list, start=1):
        adaptor = Modeladaptor(client)
        adapted_model = adaptor.adapter(
            original_code=clean_initial_model,
            instruction=step,
            final_path=final_path,
            multi_agent_setting=False,
            index_model=idx
        )
        results.append(adapted_model)

        adapted_model_path = os.path.join(final_path, f"adapted_model_step{idx}.py")
        if os.path.exists(adapted_model_path):
            with open(adapted_model_path, "r", encoding="utf-8") as f:
                adapted_code = f.read()

            gate2_report = gate2.validate(adapted_code, step)
        else:
            gate2_report = {
                "gate": "Gate2",
                "conforms": False,
                "proposal_text": step,
                "targets": [],
                "violations": [
                    {
                        "gate": "Gate2",
                        "rule_id": "ADAPTED_MODEL_FILE_MISSING",
                        "message": f"Adapted model file not found: {adapted_model_path}"
                    }
                ]
            }

        save_gate_report(gate2_report, final_path, f"gate2_model_report_step{idx}.json")
        print(f"Gate 2 report for step {idx}:")
        print(gate2_report)

        gate3_report = gate3.validate(kpis_original, adapted_model)
        save_gate_report(gate3_report, final_path, f"gate3_output_report_step{idx}.json")
        print(f"Gate 3 report for step {idx}:")
        print(gate3_report)

    print(results)

    # ---- Evaluate all results ----
    evaluator = Evaluater(client)
    print(evaluator.evaluate(results))

    visualize_results(results)
    plt.show()


if __name__ == "__main__":
    main()