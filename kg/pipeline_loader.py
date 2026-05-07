from __future__ import annotations

from importlib import import_module
from pathlib import Path
from typing import Any, Callable, Dict


REQUIRED_SCENARIO_IR_COLLECTIONS = (
    "flow_nodes",
    "resources",
    "flow_edges",
    "process_stages",
    "product_variants",
    "fulfillment_states",
    "demand_policies",
    "defect_policies",
    "production_calendar_policies",
    "source_refs",
)


def _resolve_callable(spec: str) -> Callable[..., Any]:
    """
    Resolve a callable from a 'module.submodule:function_name' spec.
    """
    if not isinstance(spec, str) or ":" not in spec:
        raise ValueError(
            f"Invalid callable spec '{spec}'. "
            "Expected format 'module.submodule:function_name'."
        )

    module_name, func_name = [part.strip() for part in spec.split(":", 1)]

    if not module_name or not func_name:
        raise ValueError(
            f"Invalid callable spec '{spec}'. "
            "Module name and function name must both be non-empty."
        )

    module = import_module(module_name)

    try:
        fn = getattr(module, func_name)
    except AttributeError as exc:
        raise AttributeError(
            f"Callable '{func_name}' not found in module '{module_name}'."
        ) from exc

    if not callable(fn):
        raise TypeError(f"Resolved object '{spec}' is not callable.")

    return fn


def load_scenario_inputs_via_config(scenario: Dict[str, Any]) -> Dict[str, Any]:
    """
    Dispatch to scenario['pipeline']['input_loader'].

    The input loader prepares non-KG text/table inputs for the model builder.
    It does not build RDF and does not mutate scenario['kg'].
    """
    spec = scenario.get("pipeline", {}).get("input_loader", "")

    if not spec:
        raise ValueError(
            f"Scenario '{scenario.get('scenario_id', '<unknown>')}' is missing "
            "'pipeline.input_loader'."
        )

    loaded = _resolve_callable(spec)(scenario)

    if not isinstance(loaded, dict):
        raise TypeError(
            f"Input loader '{spec}' must return a dict, got {type(loaded).__name__}."
        )

    return loaded


def build_scenario_ir_via_config(scenario: Dict[str, Any]):
    """
    Dispatch to scenario['pipeline']['ir_extractor'] and require ontology-v2 ScenarioIR.

    This is intentionally v2-only. No legacy validate(), nodes/edges/timetables,
    or hybrid schema fallback is accepted here.
    """
    spec = scenario.get("pipeline", {}).get("ir_extractor", "")

    if not spec:
        raise ValueError(
            f"Scenario '{scenario.get('scenario_id', '<unknown>')}' is missing "
            "'pipeline.ir_extractor'."
        )

    ir = _resolve_callable(spec)(scenario)
    _assert_ontology_v2_ir(ir, spec)

    return ir


def build_graph_path_for_run(final_path: str | Path, scenario_id: str) -> str:
    """
    Return the canonical run-local RDF graph path.

    Example:
        runs/<exp>/kg/cfs_line_graph.ttl
    """
    return str((Path(final_path) / "kg" / f"{scenario_id}_graph.ttl").resolve())


def build_run_graph_via_config(
    scenario: Dict[str, Any],
    final_path: str | Path,
) -> Dict[str, Any]:
    """
    Build the run-local RDF graph from the configured ontology-v2 IR pipeline.

    Responsibilities:
    - run the configured IR extractor
    - compile ScenarioIR into RDF
    - save the RDF graph under runs/<exp>/kg/<scenario_id>_graph.ttl
    - inject the generated path into scenario['kg']['data_graph_path']

    main.py should call this once per run before grounding summary, action-space
    compilation, gates, or any other KG consumer.
    """
    kg_cfg = scenario.setdefault("kg", {})

    if not kg_cfg.get("enabled", False):
        return {
            "enabled": False,
            "path": "",
            "triple_count": 0,
        }

    from kg.builders.rdf_graph_builder import RDFGraphBuilder

    scenario_id = str(scenario.get("scenario_id", "")).strip()

    if not scenario_id:
        raise ValueError("Scenario is missing required field 'scenario_id'.")

    ir = build_scenario_ir_via_config(scenario)

    graph_path = build_graph_path_for_run(
        final_path=final_path,
        scenario_id=scenario_id,
    )

    builder = RDFGraphBuilder(output_path=graph_path)
    graph = builder.build_from_ir(ir)
    saved_path = str(Path(builder.save()).resolve())

    kg_cfg["data_graph_path"] = saved_path

    return {
        "enabled": True,
        "path": saved_path,
        "triple_count": len(graph),
    }


def _assert_ontology_v2_ir(ir: Any, extractor_spec: str) -> None:
    if not hasattr(ir, "scenario_id"):
        raise TypeError(
            f"IR extractor '{extractor_spec}' did not return ontology-v2 ScenarioIR: "
            "missing 'scenario_id'."
        )

    missing = [
        name
        for name in REQUIRED_SCENARIO_IR_COLLECTIONS
        if not hasattr(ir, name)
    ]

    if missing:
        raise TypeError(
            f"IR extractor '{extractor_spec}' did not return ontology-v2 ScenarioIR: "
            f"missing collections {missing}."
        )

    non_lists = [
        name
        for name in REQUIRED_SCENARIO_IR_COLLECTIONS
        if not isinstance(getattr(ir, name), list)
    ]

    if non_lists:
        raise TypeError(
            f"IR extractor '{extractor_spec}' did not return ontology-v2 ScenarioIR: "
            f"collections must be lists, got non-list fields {non_lists}."
        )