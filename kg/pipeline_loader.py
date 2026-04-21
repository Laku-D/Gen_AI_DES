from __future__ import annotations

from importlib import import_module
from pathlib import Path
from typing import Any, Callable, Dict


def _resolve_callable(spec: str) -> Callable[..., Any]:
    """
    Resolve a callable from a 'module.submodule:function_name' spec.
    """
    if not isinstance(spec, str) or ":" not in spec:
        raise ValueError(
            f"Invalid callable spec '{spec}'. Expected format 'module.submodule:function_name'."
        )

    module_name, func_name = spec.split(":", 1)
    module_name = module_name.strip()
    func_name = func_name.strip()

    if not module_name or not func_name:
        raise ValueError(
            f"Invalid callable spec '{spec}'. Module name or function name is empty."
        )

    module = import_module(module_name)

    try:
        fn = getattr(module, func_name)
    except AttributeError as exc:
        raise AttributeError(
            f"Callable '{func_name}' not found in module '{module_name}'."
        ) from exc

    if not callable(fn):
        raise TypeError(
            f"Resolved object '{spec}' is not callable."
        )

    return fn


def load_scenario_inputs_via_config(scenario: Dict[str, Any]) -> Dict[str, Any]:
    """
    Dispatch to the configured input loader using scenario['pipeline']['input_loader'].
    """
    pipeline_cfg = scenario.get("pipeline", {})
    spec = pipeline_cfg.get("input_loader", "")

    if not spec:
        raise ValueError(
            f"Scenario '{scenario.get('scenario_id', '<unknown>')}' is missing "
            f"'pipeline.input_loader'."
        )

    fn = _resolve_callable(spec)
    loaded = fn(scenario)

    if not isinstance(loaded, dict):
        raise TypeError(
            f"Input loader '{spec}' must return a dict, got {type(loaded).__name__}."
        )

    return loaded


def build_scenario_ir_via_config(scenario: Dict[str, Any]):
    """
    Dispatch to the configured IR extractor using scenario['pipeline']['ir_extractor'].
    """
    pipeline_cfg = scenario.get("pipeline", {})
    spec = pipeline_cfg.get("ir_extractor", "")

    if not spec:
        raise ValueError(
            f"Scenario '{scenario.get('scenario_id', '<unknown>')}' is missing "
            f"'pipeline.ir_extractor'."
        )

    fn = _resolve_callable(spec)
    ir = fn(scenario)

    # 避免在这里强依赖导入类型，只要求它有 validate 方法
    if not hasattr(ir, "validate") or not callable(ir.validate):
        raise TypeError(
            f"IR extractor '{spec}' did not return a valid ScenarioIR-like object."
        )

    return ir


def build_graph_path_for_run(final_path: str, scenario_id: str) -> str:
    """
    Standardize where the per-run scenario graph is stored.
    """
    return str((Path(final_path) / "kg" / f"{scenario_id}_graph.ttl").resolve())