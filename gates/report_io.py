import json
import os
from typing import Any, Dict


def save_gate_report(report: Dict[str, Any], final_path: str, filename: str) -> str:
    """
    Save a gate report into:
        <final_path>/reports/<filename>

    Returns the saved full path.
    """
    reports_dir = os.path.join(final_path, "reports")
    os.makedirs(reports_dir, exist_ok=True)

    full_path = os.path.join(reports_dir, filename)

    with open(full_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(f"Gate report saved to {full_path}")
    return full_path