import json
from pathlib import Path
from typing import Any, Dict

from kg.scenario_loader import ScenarioLoader


class ConstraintStore:
    """
    v2:
    - Read scenario config first
    - Then resolve baseline / proposal gate profiles from scenario-defined paths
    - Keep JSON as current storage backend
    - Later can be extended to read Neo4j first, then fallback to JSON
    """

    def __init__(
        self,
        scenario_id: str,
        scenarios_dir: str = r".\config\scenarios"
    ) -> None:
        self.scenario_id = scenario_id
        self.scenario_loader = ScenarioLoader(scenarios_dir)
        self.scenario = self.scenario_loader.load(scenario_id)

    def _load_json(self, path_str: str) -> Dict[str, Any]:
        path = Path(path_str)
        if not path.exists():
            raise FileNotFoundError(f"Constraint file not found: {path}")
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)

    def load_baseline_constraints(self) -> Dict[str, Any]:
        path_str = self.scenario["gate_profiles"]["baseline_constraints_path"]
        return self._load_json(path_str)

    def load_proposal_constraints(self) -> Dict[str, Any]:
        path_str = self.scenario["gate_profiles"]["proposal_constraints_path"]
        return self._load_json(path_str)

    def get_scenario(self) -> Dict[str, Any]:
        return self.scenario