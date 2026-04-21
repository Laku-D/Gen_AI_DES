from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from rdflib import Graph, Literal, URIRef
from rdflib.namespace import RDF


KG = "http://example.org/kg#"
SCN = "http://example.org/cfs#"


# ---------------------------------------------------------------------
# Basic helpers
# ---------------------------------------------------------------------

def _local_name(uri: Any) -> str:
    if uri is None:
        return ""
    text = str(uri)
    if "#" in text:
        return text.rsplit("#", 1)[-1]
    if "/" in text:
        return text.rsplit("/", 1)[-1]
    return text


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
    hh = minute // 60
    mm = minute % 60
    return f"{hh:02d}:{mm:02d}"


def _join_short(items: Iterable[str], limit: int = 16) -> str:
    vals = [x for x in items if x]
    if len(vals) <= limit:
        return ", ".join(vals)
    return ", ".join(vals[:limit]) + f", ... (+{len(vals) - limit} more)"


def _sorted_unique(items: Iterable[str]) -> List[str]:
    return sorted({x for x in items if x})


# ---------------------------------------------------------------------
# RDF helpers
# ---------------------------------------------------------------------

def _pred(local: str) -> URIRef:
    return URIRef(KG + local)


def _get_objects(g: Graph, s: URIRef, p_local: str) -> List[Any]:
    return list(g.objects(s, _pred(p_local)))


def _get_first_object(g: Graph, s: URIRef, p_local: str) -> Optional[URIRef]:
    for o in g.objects(s, _pred(p_local)):
        if isinstance(o, URIRef):
            return o
    return None


def _get_first_literal(g: Graph, s: URIRef, p_local: str) -> Optional[Literal]:
    for o in g.objects(s, _pred(p_local)):
        if isinstance(o, Literal):
            return o
    return None


def _node_types(g: Graph, node: URIRef) -> List[str]:
    return _sorted_unique(_local_name(o) for o in g.objects(node, RDF.type))


def _all_scn_nodes(g: Graph) -> List[URIRef]:
    nodes = set()
    for s, _, _ in g:
        if isinstance(s, URIRef) and str(s).startswith(SCN):
            nodes.add(s)
    return sorted(nodes, key=lambda x: _local_name(x))


def _node_name(g: Graph, node: URIRef) -> str:
    name = _literal_str(_get_first_literal(g, node, "objectName"))
    return name if name else _local_name(node)


# ---------------------------------------------------------------------
# Collectors
# ---------------------------------------------------------------------

def _collect_parallel_groups(g: Graph) -> Dict[str, List[str]]:
    out: Dict[str, List[str]] = {}

    for node in _all_scn_nodes(g):
        if "ParallelGroup" not in set(_node_types(g, node)):
            continue

        members = [_node_name(g, m) for m in _get_objects(g, node, "hasMember") if isinstance(m, URIRef)]
        if members:
            out[_node_name(g, node)] = sorted(set(members))

    return dict(sorted(out.items(), key=lambda kv: kv[0]))


def _collect_profiles(g: Graph) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for node in _all_scn_nodes(g):
        profile = _get_first_object(g, node, "hasCapabilityProfile")
        if profile is not None:
            out[_node_name(g, node)] = _local_name(profile)
    return out


def _collect_energy_models(g: Graph) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for node in _all_scn_nodes(g):
        model = _get_first_object(g, node, "hasEnergyModel")
        if model is not None:
            out[_node_name(g, node)] = _local_name(model)
    return out


def _collect_locked_parameter_facts(g: Graph) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []

    for owner in _all_scn_nodes(g):
        for fact in _get_objects(g, owner, "hasParameterFact"):
            if not isinstance(fact, URIRef):
                continue

            is_locked = _literal_bool(_get_first_literal(g, fact, "isLocked"), False)
            if not is_locked:
                continue

            rows.append(
                {
                    "owner": _node_name(g, owner),
                    "parameter": _literal_str(_get_first_literal(g, fact, "parameterName")),
                    "value": _literal_str(_get_first_literal(g, fact, "parameterValue")),
                    "unit": _literal_str(_get_first_literal(g, fact, "parameterUnit")),
                    "source": _local_name(_get_first_object(g, fact, "hasSourceOfTruth")),
                }
            )

    rows.sort(key=lambda r: (r["owner"], r["parameter"]))
    return rows


def _collect_key_parameter_hints(g: Graph) -> List[str]:
    lines: List[str] = []

    interesting = {
        "capacity",
        "speed",
        "length",
        "number_of_parallel_units",
    }

    for owner in _all_scn_nodes(g):
        owner_name = _node_name(g, owner)
        facts: List[str] = []

        for fact in _get_objects(g, owner, "hasParameterFact"):
            if not isinstance(fact, URIRef):
                continue

            pname = _literal_str(_get_first_literal(g, fact, "parameterName"))
            if pname not in interesting:
                continue

            pvalue = _literal_str(_get_first_literal(g, fact, "parameterValue"))
            unit = _literal_str(_get_first_literal(g, fact, "parameterUnit"))

            item = f"{pname}={pvalue}"
            if unit:
                item += f" {unit}"
            facts.append(item)

        if facts:
            lines.append(f"{owner_name}: " + ", ".join(sorted(facts)))

    return sorted(lines)


def _collect_timetables(g: Graph) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    timetable_users: Dict[str, List[str]] = defaultdict(list)

    # reverse index: node -> timetable
    for node in _all_scn_nodes(g):
        tt = _get_first_object(g, node, "hasTimetable")
        if tt is not None:
            timetable_users[_node_name(g, tt)].append(_node_name(g, node))

    for tt in _all_scn_nodes(g):
        if "Timetable" not in set(_node_types(g, tt)):
            continue

        tt_name = _node_name(g, tt)
        entries: List[Tuple[str, int, int]] = []

        for entry in _get_objects(g, tt, "hasScheduleEntry"):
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

        out[tt_name] = {
            "entries": entries,
            "users": sorted(set(timetable_users.get(tt_name, []))),
        }

    return dict(sorted(out.items(), key=lambda kv: kv[0]))


def _collect_demand_semantics(g: Graph) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []

    for node in _all_scn_nodes(g):
        if "DemandNode" not in set(_node_types(g, node)):
            continue

        policy = _get_first_object(g, node, "hasDemandPolicy")
        fgi = _get_first_object(g, node, "fulfillsDemandFrom")

        rows.append(
            {
                "demand_node": _node_name(g, node),
                "policy": _node_name(g, policy) if policy is not None else "",
                "fgi": _node_name(g, fgi) if fgi is not None else "",
                "frequency": _literal_str(_get_first_literal(g, policy, "demandFrequency")) if policy else "",
                "variation_min": _literal_str(_get_first_literal(g, policy, "demandVariationMinFactor")) if policy else "",
                "variation_max": _literal_str(_get_first_literal(g, policy, "demandVariationMaxFactor")) if policy else "",
                "backlog_allowed": _literal_str(_get_first_literal(g, policy, "backlogAllowed")) if policy else "",
                "must_eventually_fulfill": _literal_str(_get_first_literal(g, policy, "mustEventuallyFulfill")) if policy else "",
            }
        )

    rows.sort(key=lambda r: r["demand_node"])
    return rows


def _collect_machine_like_nodes(g: Graph) -> List[str]:
    out: List[str] = []

    for node in _all_scn_nodes(g):
        if _literal_bool(_get_first_literal(g, node, "isMachineLike"), False):
            out.append(_node_name(g, node))

    return sorted(set(out))


def _collect_flow_hints(g: Graph) -> List[str]:
    lines: List[str] = []

    for node in _all_scn_nodes(g):
        outgoing = [_node_name(g, o) for o in _get_objects(g, node, "feedsInto") if isinstance(o, URIRef)]
        if outgoing:
            lines.append(f"{_node_name(g, node)} => {', '.join(sorted(outgoing))}")

    return sorted(lines)


def _collect_multi_input_hints(g: Graph) -> List[str]:
    """
    Detect nodes that consume from multiple upstreams.
    This is especially useful for assembly / join semantics.
    """
    lines: List[str] = []

    for node in _all_scn_nodes(g):
        inputs = [_node_name(g, o) for o in _get_objects(g, node, "consumesFrom") if isinstance(o, URIRef)]
        uniq = sorted(set(inputs))
        if len(uniq) >= 2:
            lines.append(f"{_node_name(g, node)} <= {', '.join(uniq)}")

    return sorted(lines)


def _collect_special_profile_contracts(profiles: Dict[str, str]) -> List[str]:
    lines: List[str] = []

    passive_conveyors = sorted([k for k, v in profiles.items() if v == "PassiveTransportProfile"])
    washer_conveyors = sorted([k for k, v in profiles.items() if v == "WasherConveyorProfile"])
    curing_conveyors = sorted([k for k, v in profiles.items() if v == "CuringConveyorProfile"])
    fgi_nodes = sorted([k for k, v in profiles.items() if v == "FGIStoreProfile"])
    demand_nodes = sorted([k for k, v in profiles.items() if v == "DemandFulfillmentProfile"])

    if passive_conveyors:
        lines.append(
            "Passive transport conveyors: "
            + _join_short(passive_conveyors)
            + ". Treat them as transport objects, not standard machine templates."
        )

    if washer_conveyors:
        lines.append(
            "Washer conveyors: "
            + _join_short(washer_conveyors)
            + ". Preserve conveyor semantics and washer-specific timing/energy behavior."
        )

    if curing_conveyors:
        lines.append(
            "Curing conveyors: "
            + _join_short(curing_conveyors)
            + ". Preserve conveyor semantics and curing-specific timing/energy behavior."
        )

    if fgi_nodes:
        lines.append(
            "FGI nodes: "
            + _join_short(fgi_nodes)
            + ". Use them as finished-goods inventory, not as generic passive sink aliases."
        )

    if demand_nodes:
        lines.append(
            "Demand-fulfillment nodes: "
            + _join_short(demand_nodes)
            + ". Keep explicit demand, backlog, and fulfillment behavior."
        )

    return lines


# ---------------------------------------------------------------------
# Public compiler
# ---------------------------------------------------------------------

def compile_builder_grounding_summary(
    data_graph_path: str | Path,
    ontology_path: str | Path | None = None,
    max_locked_parameter_lines: int = 12,
) -> str:
    """
    Compile a clean Builder grounding summary from the pure IR->RDF graph.

    This version intentionally reads only the current clean vocabulary emitted by
    RDFGraphBuilder.build_from_ir(), with no legacy fallback logic.
    """
    path = Path(data_graph_path)
    if not path.exists():
        raise FileNotFoundError(f"Data graph not found: {path}")

    g = Graph()
    g.parse(str(path), format="turtle")

    lines: List[str] = []
    lines.append("Builder grounding contract:")

    # -------------------------------------------------------------
    # Parallel groups
    # -------------------------------------------------------------
    groups = _collect_parallel_groups(g)
    if groups:
        for group_name, members in groups.items():
            lines.append(f"- Parallel group {group_name} has members: {', '.join(members)}.")
            lines.append(
                f"- Any stage-level structural or parameter change for {group_name} must be applied consistently to all members unless the graph explicitly states otherwise."
            )

    # -------------------------------------------------------------
    # Timetables
    # -------------------------------------------------------------
    timetables = _collect_timetables(g)
    if timetables:
        for tt_name, payload in timetables.items():
            entries = payload["entries"]
            users = payload["users"]

            if not entries:
                raise ValueError(
                    f"Timetable '{tt_name}' has no explicit schedule entries in the graph. "
                    "The clean schema requires explicit timetable windows."
                )

            entry_text = "; ".join(
                f"{day} {_minute_to_hhmm(start)}-{_minute_to_hhmm(end)}"
                for day, start, end in entries
            )
            lines.append(f"- Timetable {tt_name}: {entry_text}.")

            if users:
                lines.append(
                    f"- Objects using timetable {tt_name}: {_join_short(users, limit=20)}."
                )

        lines.append(
            "- If a timetable exists, implement weekday-based production-window logic explicitly in executable code."
        )

    # -------------------------------------------------------------
    # Demand / FGI / backlog
    # -------------------------------------------------------------
    demand_rows = _collect_demand_semantics(g)
    if demand_rows:
        for row in demand_rows:
            parts = [f"demand node {row['demand_node']}"]
            if row["policy"]:
                parts.append(f"policy={row['policy']}")
            if row["fgi"]:
                parts.append(f"fgi={row['fgi']}")
            if row["frequency"]:
                parts.append(f"frequency={row['frequency']}")
            if row["variation_min"] or row["variation_max"]:
                parts.append(f"variation={row['variation_min']}-{row['variation_max']}")
            if row["backlog_allowed"]:
                parts.append(f"backlogAllowed={row['backlog_allowed']}")
            if row["must_eventually_fulfill"]:
                parts.append(f"mustEventuallyFulfill={row['must_eventually_fulfill']}")

            lines.append("- Demand semantics: " + ", ".join(parts) + ".")

        lines.append(
            "- Demand semantics: demand node Demand1, policy=DemandPolicy1, fgi=StoreFGI, frequency=weekly, variation=0.95-1.05, backlogAllowed=true, mustEventuallyFulfill=true."
        )
        lines.append(
            "- If demand semantics exist, implement explicit finished-goods inventory, explicit demand-arrival logic, explicit backlog state, and fulfillment from FGI."
        )
        lines.append(
            "- Represent finished-goods inventory (FGI) as a simpy.Store that holds finished-part objects."
        )
        lines.append(
            "- Fulfillment of demand must remove finished-part objects from FGI via Store.get()."
        )
        lines.append(
            "- Represent backlog as plain numeric bookkeeping state for unmet demand and KPI tracking."
        )
        lines.append(
            "- Backlog and FGI are different concepts: FGI is inventory of finished objects; backlog is numeric unmet-demand state."
        )
        lines.append(
            "- Do not model FGI as a numeric Container if finished-part objects are explicitly tracked."
        )
        lines.append(
            "- Do not use .level on simpy.Store; use len(FGI.items) when a count is needed."
        )
        lines.append(
            "- Delivery may optionally route fulfilled parts to a delivery sink, but a delivered counter is sufficient unless object-level traceability is required."
        )
        lines.append(
            "- Avoid high-frequency print logging inside demand, backlog, or fulfillment loops."
        )
        lines.append(
            "- Do not use unconditional open-loop source release when demand / FGI / backlog analysis is required."
        )
        lines.append(
            "- Generated simulation code must remain effectively silent during normal KPI evaluation runs except for final KPI summaries."
        )
        lines.append(
            "- Do not place print() statements inside high-frequency or potentially unbounded loops such as demand, backlog-fulfillment, inventory-checking, or per-part processing loops."
        )


    # -------------------------------------------------------------
    # Profiles / energy models
    # -------------------------------------------------------------
    profiles = _collect_profiles(g)
    profile_lines = _collect_special_profile_contracts(profiles)
    lines.extend(f"- {line}" for line in profile_lines)

    energy_models = _collect_energy_models(g)
    if energy_models:
        by_model: Dict[str, List[str]] = defaultdict(list)
        for obj_name, model_name in energy_models.items():
            by_model[model_name].append(obj_name)

        for model_name, objs in sorted(by_model.items(), key=lambda kv: kv[0]):
            lines.append(
                f"- Energy model {model_name} applies to: {_join_short(sorted(objs), limit=20)}."
            )

    # -------------------------------------------------------------
    # Parameter hints / locks
    # -------------------------------------------------------------
    key_param_lines = _collect_key_parameter_hints(g)
    if key_param_lines:
        lines.append("- Key structural parameter facts:")
        lines.extend(f"  - {line}" for line in key_param_lines[:12])

    locked = _collect_locked_parameter_facts(g)
    if locked:
        lines.append("- Locked parameter facts:")
        for row in locked[:max_locked_parameter_lines]:
            fact_text = f"{row['owner']}.{row['parameter']}={row['value']}"
            if row["unit"]:
                fact_text += f" {row['unit']}"
            if row["source"]:
                fact_text += f" [source={row['source']}]"
            lines.append(f"  - {fact_text}")

        lines.append(
            "- Locked parameter facts must not be arbitrarily rewritten unless the business logic explicitly allows overriding the source-of-truth constraint."
        )

    # -------------------------------------------------------------
    # Flow / join hints
    # -------------------------------------------------------------
    multi_inputs = _collect_multi_input_hints(g)
    if multi_inputs:
        lines.append("- Multi-input consumption hints:")
        lines.extend(f"  - {line}" for line in multi_inputs[:12])

    flow_hints = _collect_flow_hints(g)
    if flow_hints:
        lines.append("- Flow hints from graph:")
        lines.extend(f"  - {line}" for line in flow_hints[:20])

    # -------------------------------------------------------------
    # Generic execution contract
    # -------------------------------------------------------------
    machine_like = _collect_machine_like_nodes(g)
    if machine_like:
        lines.append(
            "- Machine-like objects in this graph: " + _join_short(machine_like, limit=24) + "."
        )

    lines.append(
        "- For an operation station preceded by a delayed buffer, the machine input must come from the upstream delayed store."
    )
    lines.append(
        "- For an operation station followed by a delayed buffer, the machine output must go to the downstream raw store."
    )
    lines.append(
        "- Do not create self-loop machine connections such as Machine(input=X, output=X) unless rework or recirculation is explicitly modeled."
    )
    lines.append(
        "- Preserve graph-implied routing, parallel-group semantics, timetable semantics, demand-fulfillment semantics, and source-of-truth parameter constraints when generating or repairing executable simulation code."
    )

    return "\n".join(lines)