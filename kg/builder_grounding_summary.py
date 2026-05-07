from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from rdflib import Graph, Literal, URIRef
from rdflib.namespace import RDF


KG = "http://example.org/kg#"
SCN = "http://example.org/cfs#"


def _local_name(uri: Any) -> str:
    if uri is None:
        return ""
    text = str(uri)
    if "#" in text:
        return text.rsplit("#", 1)[-1]
    if "/" in text:
        return text.rsplit("/", 1)[-1]
    return text


def _object_id(uri: Any) -> str:
    name = _local_name(uri)
    for prefix in ("Resource_", "Stage_", "Model_", "Policy_", "Fact_", "State_", "Variant_", "SOT_"):
        if name.startswith(prefix):
            return name[len(prefix):]
    return name


def _literal_str(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, Literal):
        return str(value)
    return str(value)


def _literal_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(str(value))
    except Exception:
        return float(default)


def _literal_bool(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    s = str(value).strip().lower()
    if s in {"true", "1"}:
        return True
    if s in {"false", "0"}:
        return False
    return default


def _minute_to_hhmm(minute: int) -> str:
    if minute <= 0:
        return "00:00"
    if minute >= 1440:
        return "24:00"
    return f"{minute // 60:02d}:{minute % 60:02d}"


def _join_short(items: Iterable[str], limit: int = 16) -> str:
    vals = [x for x in items if x]
    if len(vals) <= limit:
        return ", ".join(vals)
    return ", ".join(vals[:limit]) + f", ... (+{len(vals) - limit} more)"


def _sorted_unique(items: Iterable[str]) -> List[str]:
    return sorted({x for x in items if x})


def _pred(local: str) -> URIRef:
    return URIRef(KG + local)


def _get_objects(g: Graph, s: URIRef, p_local: str) -> List[Any]:
    return list(g.objects(s, _pred(p_local)))


def _get_first_object(g: Graph, s: Optional[URIRef], p_local: str) -> Optional[URIRef]:
    if s is None:
        return None
    for o in g.objects(s, _pred(p_local)):
        if isinstance(o, URIRef):
            return o
    return None


def _get_first_literal(g: Graph, s: Optional[URIRef], p_local: str) -> Optional[Literal]:
    if s is None:
        return None
    for o in g.objects(s, _pred(p_local)):
        if isinstance(o, Literal):
            return o
    return None


def _node_types(g: Graph, node: URIRef) -> List[str]:
    return _sorted_unique(_local_name(o) for o in g.objects(node, RDF.type) if isinstance(o, URIRef))


def _all_scn_nodes(g: Graph) -> List[URIRef]:
    nodes = {s for s, _, _ in g if isinstance(s, URIRef) and str(s).startswith(SCN)}
    return sorted(nodes, key=lambda x: _local_name(x))


def _parameter_name(g: Graph, fact: URIRef) -> str:
    return _local_name(_get_first_object(g, fact, "hasParameterType"))


def _parameter_value(g: Graph, fact: URIRef) -> str:
    for p in ("hasNumericValue", "hasBooleanValue", "hasStringValue"):
        v = _get_first_literal(g, fact, p)
        if v is not None:
            return _literal_str(v)
    return ""


def _parameter_unit(g: Graph, fact: URIRef) -> str:
    return _literal_str(_get_first_literal(g, fact, "hasParameterUnit"))


def _collect_model_facts(g: Graph, owner: URIRef) -> List[URIRef]:
    facts: List[URIRef] = []
    for fact in _get_objects(g, owner, "hasParameterFact"):
        if isinstance(fact, URIRef):
            facts.append(fact)
    for rel in ("hasProcessingTimeModel", "hasSetupTimeModel"):
        for child in _get_objects(g, owner, rel):
            if isinstance(child, URIRef):
                facts.extend(_collect_model_facts(g, child))
    return facts


def _resource_parameter_facts(g: Graph, resource: URIRef) -> List[Tuple[str, str, str, bool, str]]:
    out: List[Tuple[str, str, str, bool, str]] = []
    for rel in (
        "hasEnergyModel",
        "hasProcessBehaviorModel",
        "hasTransportBehaviorModel",
        "hasReliabilityModel",
        "hasInventoryModel",
    ):
        for model in _get_objects(g, resource, rel):
            if not isinstance(model, URIRef):
                continue
            for fact in _collect_model_facts(g, model):
                source = _local_name(_get_first_object(g, fact, "hasSourceOfTruth"))
                out.append((
                    _parameter_name(g, fact),
                    _parameter_value(g, fact),
                    _parameter_unit(g, fact),
                    _literal_bool(_get_first_literal(g, fact, "isLocked"), False),
                    source,
                ))
    return sorted(out, key=lambda x: x[0])


def _collect_parallel_stages(g: Graph) -> Dict[str, List[str]]:
    out: Dict[str, List[str]] = {}
    for stage in g.subjects(RDF.type, _pred("ProcessStage")):
        structures = {_local_name(o) for o in g.objects(stage, _pred("hasStageStructureType")) if isinstance(o, URIRef)}
        if "ParallelStage" not in structures:
            continue
        members = [_object_id(m) for m in _get_objects(g, stage, "hasStageMember") if isinstance(m, URIRef)]
        if members:
            out[_object_id(stage)] = sorted(set(members))
    return dict(sorted(out.items()))


def _collect_calendar_policies(g: Graph) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    users: Dict[str, List[str]] = {}
    for stage in g.subjects(RDF.type, _pred("ProcessStage")):
        for policy in _get_objects(g, stage, "hasProductionCalendarPolicy"):
            if isinstance(policy, URIRef):
                users.setdefault(_object_id(policy), []).append(_object_id(stage))
    for policy in g.subjects(RDF.type, _pred("ProductionCalendarPolicy")):
        entries: List[Tuple[str, int, int]] = []
        for entry in _get_objects(g, policy, "hasScheduleEntry"):
            if not isinstance(entry, URIRef):
                continue
            day = _literal_str(_get_first_literal(g, entry, "dayOfWeek"))
            start = int(_literal_float(_get_first_literal(g, entry, "startMinute"), 0))
            end = int(_literal_float(_get_first_literal(g, entry, "endMinute"), 0))
            is_open = _literal_bool(_get_first_literal(g, entry, "isOpenWindow"), True)
            if day and is_open:
                entries.append((day, start, end))
        day_order = {"Mon": 0, "Tue": 1, "Wed": 2, "Thu": 3, "Fri": 4, "Sat": 5, "Sun": 6}
        entries.sort(key=lambda x: (day_order.get(x[0], 99), x[1], x[2]))
        out[_object_id(policy)] = {"entries": entries, "users": sorted(set(users.get(_object_id(policy), [])))}
    return dict(sorted(out.items()))


def _collect_locked_parameter_facts(g: Graph) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    for resource in g.subjects(RDF.type, _pred("Resource")):
        owner = _object_id(resource)
        for name, value, unit, locked, source in _resource_parameter_facts(g, resource):
            if locked:
                rows.append({"owner": owner, "parameter": name, "value": value, "unit": unit, "source": source})
    for policy in g.subjects(RDF.type, _pred("DemandPolicy")):
        owner = _object_id(policy)
        for fact in _get_objects(g, policy, "hasParameterFact"):
            if not isinstance(fact, URIRef):
                continue
            if _literal_bool(_get_first_literal(g, fact, "isLocked"), False):
                rows.append({
                    "owner": owner,
                    "parameter": _parameter_name(g, fact),
                    "value": _parameter_value(g, fact),
                    "unit": _parameter_unit(g, fact),
                    "source": _local_name(_get_first_object(g, fact, "hasSourceOfTruth")),
                })
    rows.sort(key=lambda r: (r["owner"], r["parameter"]))
    return rows


def _collect_key_parameter_hints(g: Graph) -> List[str]:
    interesting = {
        "ProcessingTime",
        "SetupTime",
        "Availability",
        "MeanTimeToRepair",
        "TransportSpeed",
        "TransportLength",
        "StorageCapacity",
        "WorkingPower",
        "WaitingPower",
        "TransitionEnergyPerEvent",
    }
    lines: List[str] = []
    for resource in g.subjects(RDF.type, _pred("Resource")):
        facts = []
        for name, value, unit, _, _ in _resource_parameter_facts(g, resource):
            if name in interesting:
                facts.append(f"{name}={value}{(' ' + unit) if unit else ''}")
        if facts:
            lines.append(f"{_object_id(resource)}: " + ", ".join(sorted(facts)))
    return sorted(lines)


def _collect_energy_models(g: Graph) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for resource in g.subjects(RDF.type, _pred("Resource")):
        model = _get_first_object(g, resource, "hasEnergyModel")
        if model is None:
            continue
        model_types = [t for t in _node_types(g, model) if t != "EnergyModel"]
        out[_object_id(resource)] = model_types[0] if model_types else _object_id(model)
    return dict(sorted(out.items()))


def _collect_demand_semantics(g: Graph) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for node in g.subjects(RDF.type, _pred("DemandNode")):
        policy = _get_first_object(g, node, "hasDemandPolicy")
        fgi = _get_first_object(g, node, "fulfilledFrom")
        delivered_to = _get_first_object(g, node, "deliveredTo")
        state = _get_first_object(g, node, "updatesFulfillmentState")
        params: Dict[str, str] = {}
        variants: List[str] = []
        if policy is not None:
            variants = sorted(_object_id(v) for v in _get_objects(g, policy, "appliesToProductVariant") if isinstance(v, URIRef))
            for fact in _get_objects(g, policy, "hasParameterFact"):
                if isinstance(fact, URIRef):
                    params[_parameter_name(g, fact)] = _parameter_value(g, fact)
        rows.append({
            "demand_node": _object_id(node),
            "policy": _object_id(policy) if policy is not None else "",
            "fgi": _object_id(fgi) if fgi is not None else "",
            "delivered_to": _object_id(delivered_to) if delivered_to is not None else "",
            "fulfillment_state": _object_id(state) if state is not None else "",
            "variants": variants,
            "variation_min": params.get("DemandVariationMinFactor", ""),
            "variation_max": params.get("DemandVariationMaxFactor", ""),
            "backlog_allowed": params.get("BacklogAllowed", ""),
            "must_eventually_fulfill": params.get("MustEventuallyFulfill", ""),
        })
    return sorted(rows, key=lambda r: r["demand_node"])


def _collect_flow_hints(g: Graph) -> List[str]:
    lines: List[str] = []
    for node in g.subjects(RDF.type, _pred("FlowNode")):
        outgoing = [_object_id(o) for o in _get_objects(g, node, "feedsInto") if isinstance(o, URIRef)]
        if outgoing:
            lines.append(f"{_object_id(node)} => {', '.join(sorted(outgoing))}")
    return sorted(lines)


def _collect_multi_input_hints(g: Graph) -> List[str]:
    lines: List[str] = []
    for node in g.subjects(RDF.type, _pred("FlowNode")):
        inputs = [_object_id(o) for o in _get_objects(g, node, "fedBy") if isinstance(o, URIRef)]
        uniq = sorted(set(inputs))
        if len(uniq) >= 2:
            lines.append(f"{_object_id(node)} <= {', '.join(uniq)}")
    return sorted(lines)


def compile_builder_grounding_summary(
    data_graph_path: str | Path,
    ontology_path: str | Path | None = None,
    max_locked_parameter_lines: int = 12,
) -> str:
    path = Path(data_graph_path)
    if not path.exists():
        raise FileNotFoundError(f"Data graph not found: {path}")
    g = Graph()
    g.parse(str(path), format="turtle")

    lines: List[str] = ["Builder grounding contract:"]

    groups = _collect_parallel_stages(g)
    for stage_name, members in groups.items():
        lines.append(f"- Parallel stage {stage_name} has member resources: {', '.join(members)}.")
        lines.append(f"- Any stage-level structural or parameter change for {stage_name} must be applied consistently to all member resources.")

    calendars = _collect_calendar_policies(g)
    for policy_name, payload in calendars.items():
        entries = payload["entries"]
        if not entries:
            raise ValueError(f"Production calendar policy '{policy_name}' has no explicit schedule entries.")
        entry_text = "; ".join(f"{day} {_minute_to_hhmm(start)}-{_minute_to_hhmm(end)}" for day, start, end in entries)
        lines.append(f"- Production calendar {policy_name}: {entry_text}.")
        if payload["users"]:
            lines.append(f"- Stages using production calendar {policy_name}: {_join_short(payload['users'], limit=20)}.")
    if calendars:
        lines.append("- If a production calendar exists, implement weekday-based production-window logic explicitly in executable code.")

    for row in _collect_demand_semantics(g):
        parts = [f"demand node {row['demand_node']}"]
        for key, label in [
            ("policy", "policy"),
            ("fgi", "fulfilledFrom"),
            ("delivered_to", "deliveredTo"),
            ("fulfillment_state", "updatesFulfillmentState"),
        ]:
            if row[key]:
                parts.append(f"{label}={row[key]}")
        if row["variants"]:
            parts.append("variants=" + _join_short(row["variants"], limit=12))
        if row["variation_min"] or row["variation_max"]:
            parts.append(f"variation={row['variation_min']}-{row['variation_max']}")
        if row["backlog_allowed"]:
            parts.append(f"backlogAllowed={row['backlog_allowed']}")
        if row["must_eventually_fulfill"]:
            parts.append(f"mustEventuallyFulfill={row['must_eventually_fulfill']}")
        lines.append("- Demand semantics: " + ", ".join(parts) + ".")
    if _collect_demand_semantics(g):
        lines.append("- Implement explicit FGI, demand-arrival, backlog, and fulfillment logic from the demand node's fulfilledFrom inventory.")
        lines.append("- Represent finished-goods inventory as a simpy.Store that holds finished-part objects.")
        lines.append("- Fulfillment of demand must remove finished-part objects from FGI via Store.get().")
        lines.append("- Represent backlog as numeric bookkeeping state for unmet demand and KPI tracking.")

    flow_hints = _collect_flow_hints(g)
    if flow_hints:
        lines.append("- Graph-implied flow edges:")
        for line in flow_hints[:40]:
            lines.append(f"  - {line}")
        if len(flow_hints) > 40:
            lines.append(f"  - ... (+{len(flow_hints) - 40} more)")

    multi_inputs = _collect_multi_input_hints(g)
    if multi_inputs:
        lines.append("- Multi-input flow nodes requiring synchronization or explicit input handling:")
        for line in multi_inputs:
            lines.append(f"  - {line}")

    energy_models = _collect_energy_models(g)
    if energy_models:
        grouped: Dict[str, List[str]] = {}
        for obj, model in energy_models.items():
            grouped.setdefault(model, []).append(obj)
        for model, objs in sorted(grouped.items()):
            lines.append(f"- Energy model {model}: {_join_short(sorted(objs), limit=20)}.")

    key_parameters = _collect_key_parameter_hints(g)
    if key_parameters:
        lines.append("- Key model parameters from ontology v2 facts:")
        for item in key_parameters[:40]:
            lines.append(f"  - {item}")
        if len(key_parameters) > 40:
            lines.append(f"  - ... (+{len(key_parameters) - 40} more)")

    locked = _collect_locked_parameter_facts(g)
    if locked:
        lines.append("- Locked source-of-truth parameters:")
        for row in locked[:max_locked_parameter_lines]:
            val = f"={row['value']}" if row["value"] else ""
            unit = f" {row['unit']}" if row["unit"] else ""
            src = f" from {row['source']}" if row["source"] else ""
            lines.append(f"  - {row['owner']}.{row['parameter']}{val}{unit}{src}.")
        if len(locked) > max_locked_parameter_lines:
            lines.append(f"  - ... (+{len(locked) - max_locked_parameter_lines} more locked parameter facts)")

    lines.append("- ActivityNode / InventoryNode / EntryNode / ExitNode are not empty topology placeholders; each is realized by a Resource in the graph.")
    lines.append("- ProcessStage targets own stage semantics; Resource targets own behavior models; ParameterFact nodes remain attached to Model or Policy nodes, not directly to Resource nodes.")
    lines.append("- Preserve graph-implied routing, parallel-stage semantics, production-calendar semantics, demand-fulfillment semantics, and source-of-truth parameter constraints when generating or repairing executable simulation code.")
    return "\n".join(lines)
