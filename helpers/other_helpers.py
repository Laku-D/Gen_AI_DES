import os
import re

import matplotlib.pyplot as plt
import numpy as np

from helpers.runner import run_python_code


def save_model(model_content, save_path, filename):
    full_path = os.path.join(save_path, filename)

    with open(full_path, "w", encoding="utf-8") as f:
        f.write(model_content)

    print(f"Model saved to {full_path}")
    return full_path


def retrieve_KPIs(code, modelinfo: str):
    output = run_python_code(code).splitlines()

    results = [f"----Results from model: {modelinfo}"]

    for line in output:
        if "=== Bottleneck Frequency over runs ===" in line:
            break
        results.append(line)

    return results


def remove_code_wrappers(code):
    text = code.strip()

    # Prefer fenced Python code if the model returned markdown.
    fence_match = re.search(
        r"```(?:python|py)?\s*(.*?)```",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )

    if fence_match:
        text = fence_match.group(1).strip()
    else:
        lines = text.splitlines()

        code_start = None
        code_start_re = re.compile(
            r"^\s*("
            r"#!|"
            r"import\s+|"
            r"from\s+|"
            r"class\s+|"
            r"def\s+|"
            r"[A-Z_][A-Z0-9_]*\s*="
            r")"
        )

        for index, line in enumerate(lines):
            if code_start_re.match(line):
                code_start = index
                break

        if code_start is not None:
            text = "\n".join(lines[code_start:]).strip()

    # Normalize common Unicode punctuation that sometimes appears in LLM output.
    # This prevents non-ASCII hyphen variants from breaking generated Python.
    replacements = {
        "\ufeff": "",
        "\u2010": "-",
        "\u2011": "-",
        "\u2012": "-",
        "\u2013": "-",
        "\u2014": "-",
        "\u2212": "-",
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
    }

    for old, new in replacements.items():
        text = text.replace(old, new)

    return text


def visualize_results(results):
    name_re = re.compile(r"^----Results from model:\s*(.*)")
    throughput_re = re.compile(r"^Throughput\s*=\s*([0-9]+(?:\.[0-9]+)?)")
    wip_re = re.compile(r"^WIP\s*=\s*([0-9]+(?:\.[0-9]+)?)")
    energy_re = re.compile(r"^Energy\s*=\s*([0-9]+(?:\.[0-9]+)?)")

    def extract_kpis(block):
        model_name = None
        throughput = None
        wip = None
        energy = None

        for line in block:
            line = line.strip()

            if match := name_re.match(line):
                model_name = match.group(1)

            elif match := throughput_re.match(line):
                throughput = float(match.group(1))

            elif match := wip_re.match(line):
                wip = float(match.group(1))

            elif match := energy_re.match(line):
                energy = float(match.group(1))

        if None in (model_name, throughput, wip, energy):
            raise ValueError(f"Incomplete KPI set in block:\n{block}")

        return model_name, throughput, wip, energy

    names, throughput_values, wip_values, energy_values = zip(
        *(extract_kpis(block) for block in results)
    )

    kpi_specs = [
        ("Throughput", throughput_values, "parts/hour", True),
        ("WIP", wip_values, "parts", False),
        ("Energy", energy_values, "kWh", False),
    ]

    for title, values, unit, higher_is_better in kpi_specs:
        baseline = values[0]
        absolute_delta = np.array(values) - baseline

        if baseline == 0:
            percentage_delta = np.zeros(len(values))
        else:
            percentage_delta = absolute_delta / baseline * 100.0

        width = max(6, len(names) * 1.6)
        fig, ax = plt.subplots(figsize=(width, 7))

        bars = ax.bar(names, values)

        y_max = max(values) if values else 1
        ax.set_ylim(top=y_max * 1.12 if y_max > 0 else 1)

        for bar, value, delta, pct in zip(
            bars,
            values,
            absolute_delta,
            percentage_delta,
        ):
            x = bar.get_x() + bar.get_width() / 2
            y = bar.get_height()

            if delta > 0:
                arrow = "▲"
            elif delta < 0:
                arrow = "▼"
            else:
                arrow = "-"

            label = f"{value:.2f}\n{arrow}{delta:+.2f} ({pct:+.1f}%)"

            ax.text(
                x,
                y,
                label,
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
                linespacing=1.3,
            )

        direction = "higher is better" if higher_is_better else "lower is better"

        ax.set(
            title=f"{title} ({direction})",
            xlabel="Model version",
            ylabel=unit,
        )

        ax.tick_params(axis="x", rotation=45)

        for label in ax.get_xticklabels():
            label.set_ha("right")

        ax.margins(x=0.05)
        fig.tight_layout()