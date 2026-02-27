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

# --- Auto-save matplotlib figures to runs\<exp>\fig via env vars ---
def _patch_matplotlib_show_for_autosave():
    orig_show = plt.show

    def _safe_name(s: str) -> str:
        s = s.strip() if s else "figure"
        s = re.sub(r"[\\/:*?\"<>|]+", "_", s)          # windows illegal chars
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
    _log_f = open(_log_path, "w", encoding="utf-8", buffering=1)  # line-buffered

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

api_key=""
client = OpenAI()
file_path_eventlog = r".\data\eventlog_sample.csv"
file_path_blueprintmodel_active = r".\blueprints\Blueprint active.py"
file_path_blueprintmodel_util = r".\blueprints\Blueprint utilization.py"
final_path = os.getenv("GENAI_DES_RUN_DIR", r".\runs\baseline")
buffers_info_specific = "No buffers specified in this sample run."
defect_info = "No defects specified in this sample run."
cpd_info ="No CPD constraints specified in this sample run."

def main():
    df_raw = eventlog.load(file_path_eventlog)
    df_clean = eventlog.preprocess(df_raw)
    stations_md = metrics.compute(df_clean).to_string(index=False)
    sequence_text = eventlog.to_sequence_text(df_clean)
    print(stations_md)
    print("")
    print(sequence_text)

    # read-in the blueprint
    manual_bottleneck = input("Do you want to work with the utilization for bottleneck analysis (type 1) or the active period (type 2)? Enter 1 or 2 ").strip().lower()
    if manual_bottleneck == '1':
        with open(file_path_blueprintmodel_util, "r", encoding="utf-8") as f:
            blueprint_code = f.read()
    elif manual_bottleneck == '2':
        with open(file_path_blueprintmodel_active, "r", encoding="utf-8") as f:
            blueprint_code = f.read()
    else:
        raise IndexError

    builder = ModelBuilder(client)
    model_code = builder.build(
        blueprint_code=blueprint_code,
        stations_table_md=stations_md,
        sequence_text=sequence_text,
        buffers=buffers_info_specific,  
        defects=defect_info,  
        manual_note="Production stops Mon–Fri 13:00-13:30.")

    clean_initial_model = remove_code_wrappers(model_code)
    save_model(clean_initial_model,final_path, "initial_model.py")
    init_model_path = os.path.join(final_path,"initial_model.py" )

    # Manual adaptation
    manual = input("Do you want to manually edit the initial model before proceeding? (y/n): ").strip().lower()
    if manual == 'y':
        print(f" Please open and edit:\n  {init_model_path}\n When you're done, save it and press Enter.")
        input()  # wait for user confirmation
        # reload their edits
        with open(init_model_path, 'r', encoding='utf-8') as f:
            clean_initial_model = f.read()
        print("Loaded your manually adapted model.")

    kpis_original = retrieve_KPIs(clean_initial_model, "Original model")
    results = []
    results.append(kpis_original)
    print(kpis_original)

    optimizer = Modeloptimizer(client)
    suggestions = optimizer.optimize(
        model_code = clean_initial_model)

    print(suggestions)

    if isinstance(suggestions, dict):
        step_list = suggestions.get("instructions", [])
    elif isinstance(suggestions, list):
        step_list = suggestions
    else:
        raise ValueError("Unexpected format from agent_bottleneck")
    
    human_input = input("Do you want to manually add one change to the model? If yes please answer with the change (leave blank to skip): ").strip().lower()
    if human_input:
        print("Added human input.")
        step_list.append(human_input)
    
    cpdexpert = CPD(client)
    print(cpdexpert.evaluatecpd(step_list, cpd_info))
    
    for idx, step in enumerate(step_list, start=1):
        adaptor = Modeladaptor(client)
        adapted_model = adaptor.adapter(original_code = clean_initial_model, instruction=step, final_path=final_path, multi_agent_setting= False, index_model= idx)
        results.append(adapted_model)

    print(results)
    # Evaluate all results
    evaluator = Evaluater(client)
    print(evaluator.evaluate(results))

    visualize_results(results)
    plt.show()

if __name__ == "__main__":
    main()