from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict


class ScenarioLoader:
    """
    Engineering-grade scenario config loader.

    Responsibilities:
    - load scenario config from config/scenarios/<scenario_id>.json
    - resolve repo-relative paths into absolute paths
    - validate required schema by input_mode and kg settings
    - return a normalized config dict ready for main.py / loaders

    Notes:
    - Relative paths in scenario JSON are interpreted relative to project root.
    - Inline builder text fields are preserved as-is.
    - Keys ending with _path / _dir / _paths are resolved recursively.
    """

    def __init__(
        self,
        scenarios_dir: str = r".\config\scenarios",
        project_root: str | Path | None = None,
    ) -> None:
        self.project_root = Path(project_root) if project_root else Path(__file__).resolve().parents[1]
        self.scenarios_dir = Path(scenarios_dir)
        if not self.scenarios_dir.is_absolute():
            self.scenarios_dir = (self.project_root / self.scenarios_dir).resolve()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def list_available(self) -> list[str]:
        if not self.scenarios_dir.exists():
            return []
        return sorted(p.stem for p in self.scenarios_dir.glob("*.json"))

    def load(self, scenario_id: str) -> Dict[str, Any]:
        path = self._scenario_path(scenario_id)
        if not path.exists():
            raise FileNotFoundError(f"Scenario file not found: {path}")

        with path.open("r", encoding="utf-8") as f:
            raw = json.load(f)

        scenario = self._normalize(raw=raw, scenario_id=scenario_id)
        self._validate(scenario)
        return scenario

    # ------------------------------------------------------------------
    # Internal: path helpers
    # ------------------------------------------------------------------
    def _scenario_path(self, scenario_id: str) -> Path:
        return self.scenarios_dir / f"{scenario_id}.json"

    def _resolve_repo_relative_path(self, value: str) -> str:
        p = Path(value)
        if p.is_absolute():
            return str(p)
        return str((self.project_root / p).resolve())

    def _resolve_paths_recursive(self, obj: Any) -> Any:
        if isinstance(obj, dict):
            resolved = {}
            for k, v in obj.items():
                if isinstance(v, str) and (k.endswith("_path") or k.endswith("_dir")):
                    resolved[k] = self._resolve_repo_relative_path(v)
                elif isinstance(v, list) and k.endswith("_paths"):
                    resolved[k] = [
                        self._resolve_repo_relative_path(x) if isinstance(x, str) else x
                        for x in v
                    ]
                else:
                    resolved[k] = self._resolve_paths_recursive(v)
            return resolved

        if isinstance(obj, list):
            return [self._resolve_paths_recursive(x) for x in obj]

        return obj

    # ------------------------------------------------------------------
    # Internal: normalization
    # ------------------------------------------------------------------
    def _normalize(self, raw: Dict[str, Any], scenario_id: str) -> Dict[str, Any]:
        if not isinstance(raw, dict):
            raise ValueError(f"Scenario '{scenario_id}' must load as a JSON object.")

        scenario = deepcopy(raw)
        scenario.setdefault("scenario_id", scenario_id)
        scenario.setdefault("builder_notes", [])
        scenario.setdefault("artifacts", {})
        scenario.setdefault("kg", {})
        scenario.setdefault("data_sources", {})
        scenario.setdefault("builder_inputs", {})
        scenario.setdefault("blueprints", {})

        # Default KG flags
        scenario["kg"].setdefault("enabled", False)
        scenario["kg"].setdefault("builder_grounding_enabled", False)

        # Resolve all *_path / *_dir recursively
        scenario = self._resolve_paths_recursive(scenario)

        return scenario

    # ------------------------------------------------------------------
    # Internal: validation
    # ------------------------------------------------------------------
    def _validate(self, scenario: Dict[str, Any]) -> None:
        scenario_id = scenario.get("scenario_id", "<unknown>")

        self._require_key(scenario, "input_mode", scenario_id)
        self._require_section_keys(
            scenario,
            section="blueprints",
            keys=["active_path", "utilization_path"],
            scenario_id=scenario_id,
        )

        input_mode = scenario["input_mode"]
        data_sources = scenario.get("data_sources", {})

        if input_mode == "eventlog":
            self._require_section_keys(
                scenario,
                section="data_sources",
                keys=["eventlog_path"],
                scenario_id=scenario_id,
            )

        elif input_mode == "hybrid_line":
            self._require_section_keys(
                scenario,
                section="data_sources",
                keys=["line_data_path", "press_eventlog_path"],
                scenario_id=scenario_id,
            )

        else:
            raise ValueError(
                f"Scenario '{scenario_id}' has unsupported input_mode='{input_mode}'. "
                "Supported values: 'eventlog', 'hybrid_line'."
            )

        # KG validation
        kg_cfg = scenario.get("kg", {})
        if kg_cfg.get("enabled", False):
            for key in ["data_graph_path", "ontology_path", "rules_path"]:
                if not kg_cfg.get(key):
                    raise ValueError(
                        f"Scenario '{scenario_id}' has kg.enabled=true but missing kg.{key}."
                    )

        if kg_cfg.get("builder_grounding_enabled", False):
            if not kg_cfg.get("enabled", False):
                raise ValueError(
                    f"Scenario '{scenario_id}' has builder_grounding_enabled=true but kg.enabled=false."
                )
            if not kg_cfg.get("data_graph_path"):
                raise ValueError(
                    f"Scenario '{scenario_id}' must define kg.data_graph_path when builder_grounding_enabled=true."
                )

        # Existence checks for critical file paths
        self._assert_exists(scenario["blueprints"]["active_path"], scenario_id, "blueprints.active_path")
        self._assert_exists(scenario["blueprints"]["utilization_path"], scenario_id, "blueprints.utilization_path")

        if input_mode == "eventlog":
            self._assert_exists(data_sources["eventlog_path"], scenario_id, "data_sources.eventlog_path")

        elif input_mode == "hybrid_line":
            self._assert_exists(data_sources["line_data_path"], scenario_id, "data_sources.line_data_path")
            self._assert_exists(data_sources["press_eventlog_path"], scenario_id, "data_sources.press_eventlog_path")

        if kg_cfg.get("enabled", False):
            self._assert_exists(kg_cfg["data_graph_path"], scenario_id, "kg.data_graph_path")
            self._assert_exists(kg_cfg["ontology_path"], scenario_id, "kg.ontology_path")
            self._assert_exists(kg_cfg["rules_path"], scenario_id, "kg.rules_path")

        # Optional builder_inputs *_path existence checks
        builder_inputs = scenario.get("builder_inputs", {})
        for k, v in builder_inputs.items():
            if isinstance(v, str) and k.endswith("_path") and v:
                self._assert_exists(v, scenario_id, f"builder_inputs.{k}")

    # ------------------------------------------------------------------
    # Internal: validation helpers
    # ------------------------------------------------------------------
    def _require_key(self, obj: Dict[str, Any], key: str, scenario_id: str) -> None:
        if key not in obj:
            raise ValueError(f"Scenario '{scenario_id}' is missing required key '{key}'.")

    def _require_section_keys(
        self,
        scenario: Dict[str, Any],
        section: str,
        keys: list[str],
        scenario_id: str,
    ) -> None:
        sec = scenario.get(section)
        if not isinstance(sec, dict):
            raise ValueError(f"Scenario '{scenario_id}' is missing required section '{section}'.")
        for key in keys:
            if key not in sec or sec[key] in (None, ""):
                raise ValueError(
                    f"Scenario '{scenario_id}' is missing required field '{section}.{key}'."
                )

    def _assert_exists(self, path_str: str, scenario_id: str, field_name: str) -> None:
        path = Path(path_str)
        if not path.exists():
            raise FileNotFoundError(
                f"Scenario '{scenario_id}' references missing path for '{field_name}': {path}"
            )