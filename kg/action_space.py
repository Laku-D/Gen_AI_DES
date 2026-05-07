from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

from rdflib import Graph, Literal, Namespace, URIRef
from rdflib.namespace import RDF


KG = Namespace("http://example.org/kg#")


MODEL_EDGES = (
    KG.hasEnergyModel,
    KG.hasProcessBehaviorModel,
    KG.hasTransportBehaviorModel,
    KG.hasReliabilityModel,
    KG.hasInventoryModel,
)

CHILD_MODEL_EDGES = (
    KG.hasProcessingTimeModel,
    KG.hasSetupTimeModel,
)

CAPABILITY_BY_MODEL_EDGE = {
    KG.hasEnergyModel: "EnergyCapable",
    KG.hasProcessBehaviorModel: "ProcessCapable",
    KG.hasTransportBehaviorModel: "TransportCapable",
    KG.hasReliabilityModel: "ReliabilityCapable",
    KG.hasInventoryModel: "StorageCapable",
}


class ActionSpaceCompiler:
    """
    Ontology-v2 action-space compiler.

    Boundary:
    - source code is stable
    - input graph is generated per run
    - action_space.json is generated per run
    - no scenario-specific object names
    - no ontology-v1 fallback
    """

    def __init__(
        self,
        data_graph_path: str | Path,
        ontology_path: str | Path,
        rules_path: str | Path,
        output_path: Optional[str | Path] = None,
        strict: bool = True,
    ) -> None:
        self.data_graph_path = Path(data_graph_path).resolve()
        self.ontology_path = Path(ontology_path).resolve()
        self.rules_path = Path(rules_path).resolve()
        self.strict = strict

        self._assert_exists(self.data_graph_path, "data_graph_path")
        self._assert_exists(self.ontology_path, "ontology_path")
        self._assert_exists(self.rules_path, "rules_path")

        self.output_path = (
            Path(output_path).resolve()
            if output_path is not None
            else self._default_output_path()
        )

        self.graph = Graph()
        self.graph.parse(str(self.data_graph_path), format="turtle")

        self.rules_payload = self._load_rules()
        self._validate_rules()

        self.action_rules = self.rules_payload["action_rules"]
        self.stage_rules = self.rules_payload.get("scope_rules", {}).get("stage_scope_rules", {})
        self.parameter_locks = self.rules_payload.get("parameter_locks", {})
        self.notes = self.rules_payload.get("notes_for_compiler", {})

        self.resources = self._resource_index()
        self.targets = self._extract_targets()
        self.member_to_stage = self._member_to_stage_index()

        self._compiled: Optional[List[Dict[str, Any]]] = None
        self._skipped_rules: Dict[str, str] = {}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def compile(self) -> List[Dict[str, Any]]:
        if self._compiled is not None:
            return self._compiled

        actions: List[Dict[str, Any]] = []

        for action_type, rule in sorted(self.action_rules.items()):
            if not rule.get("enabled", True):
                self._skipped_rules[action_type] = "disabled"
                continue

            if not self._rule_supported(action_type, rule):
                continue

            for target in self._matching_targets(action_type, rule):
                actions.extend(self._compile_for_target(action_type, rule, target))

        self._compiled = self._dedupe(actions)
        return self._compiled

    def compile_as_dicts(self) -> List[Dict[str, Any]]:
        return self.compile()

    def summarize(self) -> Dict[str, Any]:
        actions = self.compile()

        return {
            "data_graph_path": str(self.data_graph_path),
            "ontology_path": str(self.ontology_path),
            "rules_path": str(self.rules_path),
            "target_count": len(self.targets),
            "total_actions": len(actions),
            "action_types": dict(sorted(Counter(a["action_type"] for a in actions).items())),
            "targets": dict(sorted(Counter(a["target"] for a in actions).items())),
            "parallel_stages": {
                stage_id: list(rule.get("members", []))
                for stage_id, rule in sorted(self.stage_rules.items())
            },
            "skipped_action_rules": dict(sorted(self._skipped_rules.items())),
        }

    def save_json(self, output_path: Optional[str | Path] = None) -> str:
        target = Path(output_path).resolve() if output_path else self.output_path
        target.parent.mkdir(parents=True, exist_ok=True)

        payload = {
            "summary": self.summarize(),
            "actions": self.compile(),
        }

        target.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        return str(target)

    # ------------------------------------------------------------------
    # Target extraction
    # ------------------------------------------------------------------

    def _extract_targets(self) -> Dict[str, Dict[str, Any]]:
        targets: Dict[str, Dict[str, Any]] = {}

        for stage in self.graph.subjects(RDF.type, KG.ProcessStage):
            target = self._stage_target(stage)
            targets[target["object_id"]] = target

        stage_members = {
            member
            for target in targets.values()
            for member in target["members"]
        }

        for resource in self.graph.subjects(RDF.type, KG.Resource):
            object_id = self._object_id(resource)

            if object_id in stage_members:
                continue

            target = self._resource_target(resource)
            targets[target["object_id"]] = target

        return dict(sorted(targets.items()))

    def _stage_target(self, stage: URIRef) -> Dict[str, Any]:
        object_id = self._object_id(stage)

        members = [
            self._object_id(member)
            for member in self.graph.objects(stage, KG.hasStageMember)
            if isinstance(member, URIRef)
        ]

        types = {"ProcessStage"}

        for obj in self.graph.objects(stage, KG.hasStageStructureType):
            if isinstance(obj, URIRef):
                types.add(self._local(obj))

        for obj in self.graph.objects(stage, KG.hasStageProcessType):
            if isinstance(obj, URIRef):
                types.add(self._local(obj))

        for member_id in members:
            resource = self.resources.get(member_id)
            if resource is not None:
                types.update(self._resource_capabilities(resource))

        return {
            "object_id": object_id,
            "types": sorted(types),
            "members": sorted(set(members)),
            "parameters": {},
        }

    def _resource_target(self, resource: URIRef) -> Dict[str, Any]:
        object_id = self._object_id(resource)
        types = {"Resource"}

        flow_node = self._first_object(resource, KG.realizesFlowNode)
        if flow_node is not None:
            for rdf_type in self.graph.objects(flow_node, RDF.type):
                if isinstance(rdf_type, URIRef):
                    types.add(self._local(rdf_type))

        types.update(self._resource_capabilities(resource))

        return {
            "object_id": object_id,
            "types": sorted(types),
            "members": [],
            "parameters": self._resource_parameters(resource, object_id),
        }

    def _resource_capabilities(self, resource: URIRef) -> set[str]:
        out: set[str] = set()

        for edge, capability in CAPABILITY_BY_MODEL_EDGE.items():
            if self._first_object(resource, edge) is not None:
                out.add(capability)

        return out

    def _resource_index(self) -> Dict[str, URIRef]:
        return {
            self._object_id(resource): resource
            for resource in self.graph.subjects(RDF.type, KG.Resource)
            if isinstance(resource, URIRef)
        }

    def _member_to_stage_index(self) -> Dict[str, str]:
        out: Dict[str, str] = {}

        for target in self.targets.values():
            if "ProcessStage" not in target["types"]:
                continue
            for member in target["members"]:
                out[member] = target["object_id"]

        for stage_id, rule in self.stage_rules.items():
            for member in rule.get("members", []):
                out[str(member)] = str(stage_id)

        return out

    # ------------------------------------------------------------------
    # Parameter extraction
    # ------------------------------------------------------------------

    def _resource_parameters(self, resource: URIRef, object_id: str) -> Dict[str, Dict[str, Any]]:
        params: Dict[str, Dict[str, Any]] = {}

        for edge in MODEL_EDGES:
            for model in self.graph.objects(resource, edge):
                if isinstance(model, URIRef):
                    params.update(self._model_parameters(model, object_id))

        return params

    def _model_parameters(self, model: URIRef, object_id: str) -> Dict[str, Dict[str, Any]]:
        params: Dict[str, Dict[str, Any]] = {}

        for fact in self.graph.objects(model, KG.hasParameterFact):
            if isinstance(fact, URIRef):
                param = self._parameter_fact(fact, object_id)
                if param is not None:
                    params[param["name"]] = param

        for edge in CHILD_MODEL_EDGES:
            for child in self.graph.objects(model, edge):
                if isinstance(child, URIRef):
                    params.update(self._model_parameters(child, object_id))

        return params

    def _parameter_fact(self, fact: URIRef, object_id: str) -> Optional[Dict[str, Any]]:
        parameter_type = self._first_object(fact, KG.hasParameterType)
        name = self._local(parameter_type)

        if not name:
            return None

        value = (
            self._first_literal(fact, KG.hasNumericValue)
            or self._first_literal(fact, KG.hasBooleanValue)
            or self._first_literal(fact, KG.hasStringValue)
        )

        locked_parameters = set(
            self.parameter_locks.get(object_id, {}).get("locked_parameters", [])
        )

        source = self._first_object(fact, KG.hasSourceOfTruth)

        return {
            "name": name,
            "value": self._to_float(value),
            "unit": self._literal_str(self._first_literal(fact, KG.hasParameterUnit)),
            "locked": self._to_bool(self._first_literal(fact, KG.isLocked)) or name in locked_parameters,
            "source_of_truth": self._local(source),
        }

    # ------------------------------------------------------------------
    # Rule matching
    # ------------------------------------------------------------------

    def _matching_targets(self, action_type: str, rule: Dict[str, Any]) -> List[Dict[str, Any]]:
        return [
            target
            for target in self.targets.values()
            if self._target_matches(action_type, rule, target)
        ]

    def _target_matches(self, action_type: str, rule: Dict[str, Any], target: Dict[str, Any]) -> bool:
        if rule.get("allowed_targets"):
            if target["object_id"] not in set(rule["allowed_targets"]):
                return False

        if rule.get("allowed_target_types"):
            if not set(rule["allowed_target_types"]) & set(target["types"]):
                return False

        stage_rule = self.stage_rules.get(target["object_id"])
        if stage_rule is not None:
            allowed = set(stage_rule.get("allowed_stage_level_actions", []))
            if action_type not in allowed:
                return False

        parent_stage = self.member_to_stage.get(target["object_id"])
        if parent_stage is not None:
            parent_rule = self.stage_rules.get(parent_stage, {})
            disallowed = set(parent_rule.get("disallowed_member_isolated_actions", []))
            if action_type in disallowed:
                if self.notes.get("disallow_member_isolated_actions_when_stage_scope_rule_exists", True):
                    return False

        return True

    def _rule_supported(self, action_type: str, rule: Dict[str, Any]) -> bool:
        support = str(rule.get("compiler_support", "")).strip()

        if not support or support in {"parameter_action", "parameter_fact_action"}:
            return True

        if support in {"compound_policy_action", "topology_extension_action"}:
            if rule.get("implementation_contract"):
                return True
            self._skipped_rules[action_type] = f"unsupported compiler_support '{support}' without implementation_contract"
            return False

        self._skipped_rules[action_type] = f"unsupported compiler_support '{support}'"
        return False

    # ------------------------------------------------------------------
    # Action compilation
    # ------------------------------------------------------------------

    def _compile_for_target(
        self,
        action_type: str,
        rule: Dict[str, Any],
        target: Dict[str, Any],
    ) -> List[Dict[str, Any]]:
        if rule.get("parameter_mapping"):
            return self._compile_parameter_actions(action_type, rule, target)

        if rule.get("decision_variables"):
            action = self._compile_decision_action(action_type, rule, target)
            return [action] if action else []

        self._skipped_rules.setdefault(
            action_type,
            "no parameter_mapping or decision_variables",
        )
        return []

    def _compile_parameter_actions(
        self,
        action_type: str,
        rule: Dict[str, Any],
        target: Dict[str, Any],
    ) -> List[Dict[str, Any]]:
        actions: List[Dict[str, Any]] = []

        for parameter in rule.get("parameter_mapping", []):
            resolution = self._resolve_parameter(target, parameter)

            if resolution is None:
                continue

            fact = resolution["fact"]

            if fact["locked"]:
                continue

            actions.append(
                {
                    "action_id": f"{action_type}__{target['object_id']}__{parameter}",
                    "action_type": action_type,
                    "target": target["object_id"],
                    "target_type": self._primary_type(target),
                    "parameter": parameter,
                    "value_domain": self._value_domain(rule, parameter, fact),
                    "expanded_targets": resolution["expanded_targets"],
                    "preconditions": [],
                    "hard_constraints": self._hard_constraints(rule, resolution),
                    "repair_hints": list(rule.get("objective_hints", [])),
                    "rationale": list(rule.get("examples", [])),
                    "implementation_contract": dict(rule.get("implementation_contract", {}) or {}),
                }
            )

        return actions

    def _compile_decision_action(
        self,
        action_type: str,
        rule: Dict[str, Any],
        target: Dict[str, Any],
    ) -> Optional[Dict[str, Any]]:
        contract = dict(rule.get("implementation_contract", {}) or {})

        if not contract:
            return None

        return {
            "action_id": f"{action_type}__{target['object_id']}__decision_bundle",
            "action_type": action_type,
            "target": target["object_id"],
            "target_type": self._primary_type(target),
            "parameter": "decision_bundle",
            "value_domain": {
                "type": "compound_decision",
                "decision_variables": list(rule.get("decision_variables", [])),
            },
            "expanded_targets": list(target["members"]),
            "preconditions": [],
            "hard_constraints": list(rule.get("hard_constraints", [])),
            "repair_hints": list(rule.get("objective_hints", [])),
            "rationale": list(rule.get("examples", [])),
            "implementation_contract": contract,
        }

    def _resolve_parameter(self, target: Dict[str, Any], parameter: str) -> Optional[Dict[str, Any]]:
        direct = target["parameters"].get(parameter)

        if direct is not None:
            return {
                "mode": "direct",
                "fact": direct,
                "expanded_targets": [],
            }

        if not target["members"]:
            return None

        member_facts = []

        for member_id in target["members"]:
            resource = self.resources.get(member_id)

            if resource is None:
                return None

            params = self._resource_parameters(resource, member_id)
            fact = params.get(parameter)

            if fact is None:
                return None

            member_facts.append(fact)

        if not member_facts:
            return None

        return {
            "mode": "stage_member_parameter",
            "fact": {
                "name": parameter,
                "value": member_facts[0]["value"],
                "unit": member_facts[0]["unit"],
                "locked": any(f["locked"] for f in member_facts),
                "source_of_truth": member_facts[0]["source_of_truth"],
            },
            "expanded_targets": list(target["members"]),
        }

    # ------------------------------------------------------------------
    # Output helpers
    # ------------------------------------------------------------------

    def _value_domain(self, rule: Dict[str, Any], parameter: str, fact: Dict[str, Any]) -> Dict[str, Any]:
        current_value = fact.get("value")

        if rule.get("max_relative_increase") is not None:
            max_delta = float(rule["max_relative_increase"])
            return {
                "type": "relative_change",
                "direction": "increase",
                "current_value": current_value,
                "min": 0.0,
                "max": max_delta,
                "suggested_values": self._relative_suggestions(max_delta),
            }

        if rule.get("max_relative_decrease") is not None:
            max_delta = float(rule["max_relative_decrease"])
            return {
                "type": "relative_change",
                "direction": "decrease",
                "current_value": current_value,
                "min": 0.0,
                "max": max_delta,
                "suggested_values": self._relative_suggestions(max_delta),
            }

        if parameter == "StorageCapacity":
            current = int(round(current_value or 1))
            return {
                "type": "integer_range",
                "current_value": current,
                "min": current + 1,
                "max": current + max(5, math.ceil(current * 0.5)),
                "suggested_values": [current + 1, current + 2, current + 5],
            }

        return {
            "type": "unspecified",
            "current_value": current_value,
        }

    def _hard_constraints(self, rule: Dict[str, Any], resolution: Dict[str, Any]) -> List[str]:
        constraints = list(rule.get("hard_constraints", []))

        if resolution["mode"] == "stage_member_parameter":
            extra = "Stage-level parameter actions must be applied consistently to all expanded member resources."
            if extra not in constraints:
                constraints.append(extra)

        return constraints

    def _relative_suggestions(self, max_delta: float) -> List[float]:
        return sorted({
            round(max_delta * 0.25, 4),
            round(max_delta * 0.5, 4),
            round(max_delta, 4),
        })

    def _primary_type(self, target: Dict[str, Any]) -> str:
        order = [
            "ParallelStage",
            "AtomicStage",
            "OperationProcess",
            "AssemblyProcess",
            "TransportProcess",
            "InventoryNode",
            "EntryNode",
            "ExitNode",
            "DemandNode",
            "ProcessStage",
            "Resource",
        ]

        types = set(target["types"])

        for item in order:
            if item in types:
                return item

        return target["types"][0] if target["types"] else "Unknown"

    def _dedupe(self, actions: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        by_id = {action["action_id"]: action for action in actions}
        return [by_id[key] for key in sorted(by_id)]

    # ------------------------------------------------------------------
    # IO / RDF helpers
    # ------------------------------------------------------------------

    def _default_output_path(self) -> Path:
        name = self.rules_path.stem
        if name.endswith("_rules"):
            name = name[:-6] + "_action_space"
        else:
            name = name + "_action_space"

        return (self.project_root / "models" / f"{name}.json").resolve()

    @property
    def project_root(self) -> Path:
        return Path(__file__).resolve().parents[1]

    def _load_rules(self) -> Dict[str, Any]:
        return json.loads(self.rules_path.read_text(encoding="utf-8"))

    def _validate_rules(self) -> None:
        if str(self.rules_payload.get("schema_version", "")) != "2.0":
            raise ValueError("Action rules must use schema_version '2.0'.")

        if not isinstance(self.rules_payload.get("action_rules"), dict):
            raise TypeError("Action rules file must contain object field 'action_rules'.")

    def _assert_exists(self, path: Path, label: str) -> None:
        if not path.exists():
            raise FileNotFoundError(f"Missing {label}: {path}")

    def _first_object(self, subject: URIRef, predicate: URIRef) -> Optional[URIRef]:
        for obj in self.graph.objects(subject, predicate):
            if isinstance(obj, URIRef):
                return obj
        return None

    def _first_literal(self, subject: URIRef, predicate: URIRef) -> Optional[Literal]:
        for obj in self.graph.objects(subject, predicate):
            if isinstance(obj, Literal):
                return obj
        return None

    def _object_id(self, uri: URIRef) -> str:
        name = self._local(uri)

        for prefix in (
            "Resource_",
            "Stage_",
            "Model_",
            "Policy_",
            "Fact_",
            "Variant_",
            "State_",
        ):
            if name.startswith(prefix):
                return name[len(prefix):]

        return name

    def _local(self, value: Any) -> str:
        if value is None:
            return ""

        text = str(value)

        if "#" in text:
            return text.rsplit("#", 1)[-1]

        if "/" in text:
            return text.rsplit("/", 1)[-1]

        return text

    def _literal_str(self, value: Any) -> str:
        return "" if value is None else str(value)

    def _to_float(self, value: Any) -> Optional[float]:
        if value is None:
            return None

        try:
            return float(str(value))
        except Exception:
            return None

    def _to_bool(self, value: Any) -> bool:
        if value is None:
            return False

        text = str(value).strip().lower()
        return text in {"true", "1", "yes", "y"}