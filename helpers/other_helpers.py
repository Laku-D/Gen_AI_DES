import os
from helpers.runner import run_python_code
import re
import matplotlib.pyplot as plt
import numpy as np

def save_model(model_content, save_path, filename):
    full_path = os.path.join(save_path, filename)
    with open(full_path, 'w', encoding='utf-8') as f:
        f.write(model_content)
    print(f"Model saved to {full_path}")
    return full_path

def retrieve_KPIs(code, modelinfo: str):
    original_output = run_python_code(code)
    original_output = original_output.splitlines()
    filtered_output2 = []
    header = f"----Results from model: {modelinfo}"
    filtered_output2.append(header)
    for line in original_output:
        if "=== Bottleneck Frequency over runs ===" in line:
            break
        else:
            filtered_output2.append(line)    
    return filtered_output2

def remove_code_wrappers(code):
    code = code.strip()
    if code.startswith("```python"):
        code = code[len("```python"):].strip()
    if code.endswith("```"):
        code = code[:-3].strip()
    return code

def visualize_results(results):
    # ---------- regex patterns ----------
    _RE_NAME   = re.compile(r'^----Results from model:\s*(.*)')
    _RE_TP     = re.compile(r'^Throughput\s*=\s*([\d.]+)')
    _RE_WIP    = re.compile(r'^WIP\s*=\s*([\d.]+)')
    _RE_ENERGY = re.compile(r'^Mean Energy Consumption per Part\s*=\s*([\d.]+)')

    def _extract_kpis(block):
        """Return (model_name, throughput, WIP, energy) from one text block."""
        name = tp = wip = energy = None
        for line in block:
            if (m := _RE_NAME.match(line)):
                name = m.group(1)
            elif (m := _RE_TP.match(line)):
                tp = float(m.group(1))
            elif (m := _RE_WIP.match(line)):
                wip = float(m.group(1))
            elif (m := _RE_ENERGY.match(line)):
                energy = float(m.group(1))
        if None in (name, tp, wip, energy):
            raise ValueError(f"Incomplete KPI set in block:\n{block}")
        return name, tp, wip, energy

    def _visualize_values_and_changes(blocks,
                                    *,
                                    baseline_index: int = 0,
                                    annotate: bool = True,
                                    figsize_per_bar: float = 1.6,
                                    font_size: int = 9,
                                    arrow: bool = True):
        names, tp, wip, en = zip(*(_extract_kpis(b) for b in blocks))
        kpi_specs = [
            ("Throughput (parts/hour)", tp,  "parts/hour"),
            ("Work-In-Process (parts)", wip, "parts"),
            ("Mean Energy per Part (kWh/part)", en, "kWh/part"),]

        figs = []
        for title, values, ylabel in kpi_specs:
            base = values[baseline_index]
            abs_delta = np.array(values) - base
            pct_delta = abs_delta / base * 100.0
            width = max(6, len(names) * figsize_per_bar)
            fig, ax = plt.subplots(figsize=(width, 7))
            bars = ax.bar(names, values, color="#4C72B0")
            # ------ annotations -------------------------------------------------
            if annotate:
                ylim = max(values) * 1.10  # a little head-room
                ax.set_ylim(top=ylim)
                for bar, val, d, p in zip(bars, values, abs_delta, pct_delta):
                    x = bar.get_x() + bar.get_width() / 2
                    y = bar.get_height()

                    if d > 0:
                        sign_arrow = "▲"
                    elif d < 0:
                        sign_arrow = "▼"
                    else: 
                        sign_arrow = "-"

                    if title == "Throughput (parts/hour)":
                        if d > 0:
                            colour = "#3cab5c"
                        elif d < 0: 
                            colour = "#c94c4c"
                        else:
                            colour = "#808080"
                    if title == "Work-In-Process (parts)" or title == "Mean Energy per Part (kWh/part)":
                        if d > 0:
                            colour = "#c94c4c"
                        elif d < 0: 
                            colour = "#3cab5c"
                        else:
                            colour = "#808080"

                    label = (
                        f"{val:.2f}\n"
                        f"{sign_arrow if arrow else ''}"
                        f"{d:+.2f} ({p:+.1f}%)"
                    )
                    ax.text(x, y, label,
                            ha="center", va="bottom",
                            fontsize=font_size,
                            color=colour,
                            fontweight="bold",
                            linespacing=1.3)
            # ------ styling ------------------------------------------------------
            ax.set(title=f"{title} – values & Δ vs baseline",
                ylabel=ylabel,
                xlabel="Model version")
            ax.tick_params(axis="x", rotation=45)
            for lbl in ax.get_xticklabels():
                lbl.set_ha("right")
            ax.margins(x=0.05)
            fig.tight_layout()
            figs.append(fig)
        return figs   # <-- give the caller access to the figure objects
    _visualize_values_and_changes(results)
