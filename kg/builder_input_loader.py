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
    """
    Unified builder-input text loader.

    Required scenario schema:
    scenario["builder_inputs"] = {
        "buffers_info_path": "...",
        "defect_info_path": "...",
        "cpd_info_path": "..."
    }
    """
    builder_inputs = scenario.get("builder_inputs", {})

    try:
        buffers_info_path = builder_inputs["buffers_info_path"]
        defect_info_path = builder_inputs["defect_info_path"]
        cpd_info_path = builder_inputs["cpd_info_path"]
    except KeyError as e:
        raise KeyError(
            f"Scenario builder_inputs is missing required key: {e}. "
            "Expected keys: buffers_info_path, defect_info_path, cpd_info_path."
        ) from e

    return {
        "buffers_info": _read_text_file(buffers_info_path),
        "defect_info": _read_text_file(defect_info_path),
        "cpd_info": _read_text_file(cpd_info_path),
    }