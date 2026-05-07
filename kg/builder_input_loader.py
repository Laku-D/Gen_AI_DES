from __future__ import annotations

from pathlib import Path
from typing import Dict


def _read_text_file(path_str: str) -> str:
    path = Path(path_str)

    if not path.exists():
        raise FileNotFoundError(f"Builder input file not found: {path}")

    with path.open("r", encoding="utf-8") as f:
        return f.read()


def load_builder_text_inputs(scenario: dict) -> Dict[str, str]:
    builder_inputs = scenario.get("builder_inputs", {})
    cpd_info_path = builder_inputs.get("cpd_info_path", "")

    if not cpd_info_path:
        raise KeyError("Scenario builder_inputs is missing required key: cpd_info_path.")

    return {
        "cpd_info": _read_text_file(cpd_info_path),
    }