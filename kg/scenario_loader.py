import json
from pathlib import Path
from typing import Any, Dict


class ScenarioLoader:
    """
    v1:
    - Load scenario config from config/scenarios/<scenario_id>.json
    - Keep main.py independent from hard-coded sample/CFS paths
    """

    def __init__(self, scenarios_dir: str = r".\config\scenarios") -> None:
        self.scenarios_dir = Path(scenarios_dir)

    def _scenario_path(self, scenario_id: str) -> Path:
        return self.scenarios_dir / f"{scenario_id}.json"

    def load(self, scenario_id: str) -> Dict[str, Any]:
        path = self._scenario_path(scenario_id)
        if not path.exists():
            raise FileNotFoundError(f"Scenario file not found: {path}")
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)

    def list_available(self) -> list[str]:
        if not self.scenarios_dir.exists():
            return []
        return sorted([p.stem for p in self.scenarios_dir.glob("*.json")])