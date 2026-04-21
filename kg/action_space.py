from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from rdflib import Graph, Literal, URIRef
from rdflib.namespace import RDF


KG = "http://example.org/kg#"


# ---------------------------------------------------------------------
# Data views
# ---------------------------------------------------------------------


@dataclass(slots=True)
class ParameterFactView:
    name: str
    value: Optional[float]
    unit: str = ""
    locked_in_graph: bool = False
    locked_by_rule: bool = False
    source_of_truth: str = ""

    @property
    def is_locked(self) -> bool:
        return self.locked_in_graph or self.locked_by_rule


@dataclass(slots=True)
class TargetView:
    object_id: str
    rdf_types: List[str]
    effective_types: List[str]
    capability_profiles: List[str]
    is_machine_like: bool
    parameters: Dict[str, ParameterFactView] = field(default_factory=dict)
    members: List[str] = field(default_factory=list)

    @property
    def primary_type(self) -> str:
        preferred_order = [
            "ParallelStage",
            "FinishedGoodsInventory",
            "Buffer",
            "Assembly",
            "Operation",
            "Conveyor",
            "DemandNode",
            "Source",
            "Sink",
            "Store",
            "ParallelGroup",
            "Timetable",
            "ScheduleEntry",
        ]
        type_set = set(self.effective_types)
        for t in preferred_order:
            if t in type_set:
                return t
        return self.effective_types[0] if self.effective_types else "Unknown"

    def has_profile(self, profile: str) -> bool:
        return profile in self.capability_profiles

    def has_parameter(self, parameter_name: str) -> bool:
        return parameter_name in self.parameters

    def parameter_is_locked(self, parameter_name: str) -> bool:
        fact = self.parameters.get(parameter_name)
        return bool(fact and fact.is_locked)


@dataclass(slots=True)
class StageScopeRule:
    stage_id: str
    stage_type: str
    members: List[str]
    must_apply_to_all_members: bool
    allowed_stage_level_actions: List[str]
    disallowed_member_isolated_actions: List[str]
    reason: str = ""


@dataclass(slots=True)
class ActionRule:
    action_type: str
    enabled: bool
    scope: str
    allowed_target_types: List[str]
    allowed_targets: List[str]
    supported_profiles: List[str]
    parameter_mapping: List[str]
    max_relative_increase: Optional[float]
    max_relative_decrease: Optional[float]
    decision_variables: List[str]
    compiler_support: str
    hard_constraints: List[str]
    examples: List[str]
    objective_hints: List[str]
    implementation_contract: Dict[str, Any]


@dataclass(slots=True)
class CompiledAction:
    action_id: str
    action_type: str
    target: str
    target_type: str
    parameter: Optional[str]
    value_domain: Dict[str, Any]
    expanded_targets: List[str]
    preconditions: List[str]
    hard_constraints: List[str]
    repair_hints: List[str]
    rationale: List[str]
    implementation_contract: Dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "action_id": self.action_id,
            "action_type": self.action_type,
            "target": self.target,
            "target_type": self.target_type,
            "parameter": self.parameter,
            "value_domain": self.value_domain,
            "expanded_targets": self.expanded_targets,
            "preconditions": self.preconditions,
            "hard_constraints": self.hard_constraints,
            "repair_hints": self.repair_hints,
            "rationale": self.rationale,
            "implementation_contract": self.implementation_contract,
        }


# ---------------------------------------------------------------------
# Compiler
# ---------------------------------------------------------------------


class ActionSpaceCompiler:
    """
    Canonical KG action compiler for rules schema_version == 2.0.

    Inputs:
      - RDF graph generated from ScenarioIR
      - ontology path (currently validated for existence; semantic enforcement can expand later)
      - rules path (must follow canonical v2.0 schema)

    Core principles:
      1. Graph + rules are the source of truth.
      2. Candidate actions must be executable parameter-level or implementation-contracted actions.
      3. Policy slogans without implementation contract are skipped.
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

        self.project_root = Path(__file__).resolve().parents[1]
        self.output_path = (
            Path(output_path).resolve()
            if output_path is not None
            else self._default_output_path()
        )

        self._validate_input_paths()

        self.graph = Graph()
        self.graph.parse(str(self.data_graph_path), format="turtle")

        self.rules_payload = self._load_rules_file()
        self._validate_rules_schema(self.rules_payload)

        self.stage_scope_rules = self._parse_stage_scope_rules(self.rules_payload)
        self.rule_parameter_locks = self._parse_parameter_locks(self.rules_payload)
        self.target_overrides = self._parse_target_overrides(self.rules_payload)
        self.notes_for_compiler = dict(self.rules_payload.get("notes_for_compiler", {}))
        self.rules = self._parse_action_rules(self.rules_payload)

        self.targets = self._extract_targets_from_graph()
        self.member_to_stage = self._build_member_to_stage_map()

        self._compiled_actions: Optional[List[CompiledAction]] = None
        self._skipped_action_rules: Dict[str, str] = {}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def compile(self) -> List[CompiledAction]:
        if self._compiled_actions is not None:
            return self._compiled_actions

        actions: List[CompiledAction] = []

        for rule in self.rules:
            if not rule.enabled:
                self._skipped_action_rules[rule.action_type] = "disabled"
                continue

            if not self._rule_is_supported(rule):
                continue

            matched_targets = self._select_targets_for_rule(rule)
            for target in matched_targets:
                compiled = self._compile_rule_for_target(rule, target)
                actions.extend(compiled)

        self._compiled_actions = self._deduplicate_actions(actions)
        return self._compiled_actions

    def compile_as_dicts(self) -> List[Dict[str, Any]]:
        return [a.as_dict() for a in self.compile()]

    def summarize(self) -> Dict[str, Any]:
        actions = self.compile()

        action_type_counts = Counter(a.action_type for a in actions)
        target_counts = Counter(a.target for a in actions)

        parallel_stages = {
            stage_id: list(rule.members)
            for stage_id, rule in sorted(self.stage_scope_rules.items(), key=lambda kv: kv[0])
        }

        return {
            "data_graph_path": str(self.data_graph_path),
            "ontology_path": str(self.ontology_path),
            "rules_path": str(self.rules_path),
            "total_actions": len(actions),
            "action_types": dict(sorted(action_type_counts.items(), key=lambda kv: kv[0])),
            "targets": dict(sorted(target_counts.items(), key=lambda kv: kv[0])),
            "parallel_stages": parallel_stages,
            "skipped_action_rules": dict(sorted(self._skipped_action_rules.items(), key=lambda kv: kv[0])),
        }

    def save_json(self, output_path: Optional[str | Path] = None) -> str:
        target = Path(output_path).resolve() if output_path is not None else self.output_path
        target.parent.mkdir(parents=True, exist_ok=True)

        payload = {
            "summary": self.summarize(),
            "actions": self.compile_as_dicts(),
        }

        target.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        return str(target)

    # ------------------------------------------------------------------
    # Init helpers
    # ------------------------------------------------------------------
    def _default_output_path(self) -> Path:
        rules_stem = self.rules_path.stem
        if rules_stem.endswith("_rules"):
            name = rules_stem[:-6] + "_action_space.json"
        else:
            name = rules_stem + "_action_space.json"
        return (self.project_root / "models" / name).resolve()

    def _validate_input_paths(self) -> None:
        for p, label in [
            (self.data_graph_path, "data_graph_path"),
            (self.ontology_path, "ontology_path"),
            (self.rules_path, "rules_path"),
        ]:
            if not p.exists():
                raise FileNotFoundError(f"Missing {label}: {p}")

    def _load_rules_file(self) -> Dict[str, Any]:
        try:
            payload = json.loads(self.rules_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON in rules file: {self.rules_path}") from exc

        if not isinstance(payload, dict):
            raise TypeError("Rules file root must be a JSON object.")
        return payload

    def _validate_rules_schema(self, payload: Dict[str, Any]) -> None:
        schema_version = str(payload.get("schema_version", "")).strip()
        if schema_version != "2.0":
            raise ValueError(
                f"Unsupported rules schema_version '{schema_version}'. "
                f"This compiler only accepts canonical schema_version '2.0'."
            )

        action_rules = payload.get("action_rules")
        if not isinstance(action_rules, dict):
            raise TypeError(
                "Canonical rules file must contain 'action_rules' as a JSON object (dict)."
            )

    # ------------------------------------------------------------------
    # Rules parsing
    # ------------------------------------------------------------------
    def _parse_stage_scope_rules(self, payload: Dict[str, Any]) -> Dict[str, StageScopeRule]:
        out: Dict[str, StageScopeRule] = {}

        scope_rules = payload.get("scope_rules", {})
        stage_scope_rules = scope_rules.get("stage_scope_rules", {})

        if not isinstance(stage_scope_rules, dict):
            raise TypeError("'scope_rules.stage_scope_rules' must be a dict.")

        for stage_id, item in stage_scope_rules.items():
            if not isinstance(item, dict):
                raise TypeError(f"Stage scope rule '{stage_id}' must be a JSON object.")

            out[str(stage_id)] = StageScopeRule(
                stage_id=str(stage_id),
                stage_type=str(item.get("stage_type", "ParallelStage")),
                members=[str(x) for x in item.get("members", [])],
                must_apply_to_all_members=bool(item.get("must_apply_to_all_members", False)),
                allowed_stage_level_actions=[str(x) for x in item.get("allowed_stage_level_actions", [])],
                disallowed_member_isolated_actions=[str(x) for x in item.get("disallowed_member_isolated_actions", [])],
                reason=str(item.get("reason", "")),
            )

        return out

    def _parse_parameter_locks(self, payload: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
        raw = payload.get("parameter_locks", {})
        if not isinstance(raw, dict):
            raise TypeError("'parameter_locks' must be a dict.")
        return raw

    def _parse_target_overrides(self, payload: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
        raw = payload.get("target_overrides", {})
        if not isinstance(raw, dict):
            raise TypeError("'target_overrides' must be a dict.")
        return raw

    def _parse_action_rules(self, payload: Dict[str, Any]) -> List[ActionRule]:
        raw_rules = payload["action_rules"]
        parsed: List[ActionRule] = []

        for action_type, item in raw_rules.items():
            if not isinstance(item, dict):
                raise TypeError(f"Action rule '{action_type}' must be a JSON object.")

            parsed.append(
                ActionRule(
                    action_type=str(action_type),
                    enabled=bool(item.get("enabled", True)),
                    scope=str(item.get("scope", "")),
                    allowed_target_types=[str(x) for x in item.get("allowed_target_types", [])],
                    allowed_targets=[str(x) for x in item.get("allowed_targets", [])],
                    supported_profiles=[str(x) for x in item.get("supported_profiles", [])],
                    parameter_mapping=[str(x) for x in item.get("parameter_mapping", [])],
                    max_relative_increase=self._safe_float(item.get("max_relative_increase"), None),
                    max_relative_decrease=self._safe_float(item.get("max_relative_decrease"), None),
                    decision_variables=[str(x) for x in item.get("decision_variables", [])],
                    compiler_support=str(item.get("compiler_support", "")).strip(),
                    hard_constraints=[str(x) for x in item.get("hard_constraints", [])],
                    examples=[str(x) for x in item.get("examples", [])],
                    objective_hints=[str(x) for x in item.get("objective_hints", [])],
                    implementation_contract=dict(item.get("implementation_contract", {}) or {}),
                )
            )

        parsed.sort(key=lambda r: r.action_type)
        return parsed

    # ------------------------------------------------------------------
    # Graph extraction
    # ------------------------------------------------------------------
    def _extract_targets_from_graph(self) -> Dict[str, TargetView]:
        targets: Dict[str, TargetView] = {}

        for node in self._all_subject_nodes():
            object_id = self._object_name(node)
            rdf_types = self._rdf_types(node)

            # skip internal helper nodes
            if not object_id:
                continue
            if "ParameterFact" in rdf_types:
                continue
            if "ScheduleEntry" in rdf_types:
                continue
            if "DemandPolicy" in rdf_types:
                continue
            if "SourceOfTruth" in rdf_types:
                continue

            capability_profiles = self._capability_profiles(node)
            is_machine_like = self._literal_bool(
                self._get_first_literal(node, "isMachineLike"),
                False,
            )

            params = self._parameter_facts(node, object_id)
            members = self._members(node)

            effective_types = list(rdf_types)

            # Alias ParallelGroup + ParallelStageProfile -> ParallelStage
            if "ParallelGroup" in rdf_types and "ParallelStageProfile" in capability_profiles:
                if "ParallelStage" not in effective_types:
                    effective_types.append("ParallelStage")

            # FGI is also a store-like object semantically
            if "FinishedGoodsInventory" in rdf_types and "Store" not in effective_types:
                effective_types.append("Store")

            targets[object_id] = TargetView(
                object_id=object_id,
                rdf_types=sorted(set(rdf_types)),
                effective_types=sorted(set(effective_types)),
                capability_profiles=sorted(set(capability_profiles)),
                is_machine_like=is_machine_like,
                parameters=params,
                members=members,
            )

        return targets

    def _all_subject_nodes(self) -> List[URIRef]:
        subjects = set()
        for s, _, _ in self.graph:
            if isinstance(s, URIRef):
                subjects.add(s)
        return sorted(subjects, key=lambda x: self._local_name(x))

    def _rdf_types(self, node: URIRef) -> List[str]:
        return sorted(
            {
                self._local_name(obj)
                for obj in self.graph.objects(node, RDF.type)
                if isinstance(obj, URIRef)
            }
        )

    def _capability_profiles(self, node: URIRef) -> List[str]:
        return sorted(
            {
                self._local_name(obj)
                for obj in self.graph.objects(node, self._pred("hasCapabilityProfile"))
                if isinstance(obj, URIRef)
            }
        )

    def _parameter_facts(self, node: URIRef, object_id: str) -> Dict[str, ParameterFactView]:
        out: Dict[str, ParameterFactView] = {}
        locked_by_rule_set = set(
            self.rule_parameter_locks.get(object_id, {}).get("locked_parameters", [])
        )

        for fact in self.graph.objects(node, self._pred("hasParameterFact")):
            if not isinstance(fact, URIRef):
                continue

            pname = self._literal_str(self._get_first_literal(fact, "parameterName"))
            if not pname:
                continue

            pvalue = self._get_first_literal(fact, "parameterValue")
            unit = self._literal_str(self._get_first_literal(fact, "parameterUnit"))
            locked_in_graph = self._literal_bool(self._get_first_literal(fact, "isLocked"), False)
            source_obj = self._get_first_object(fact, "hasSourceOfTruth")

            out[pname] = ParameterFactView(
                name=pname,
                value=self._safe_float(pvalue, None),
                unit=unit,
                locked_in_graph=locked_in_graph,
                locked_by_rule=(pname in locked_by_rule_set),
                source_of_truth=self._local_name(source_obj) if source_obj is not None else "",
            )

        return out

    def _members(self, node: URIRef) -> List[str]:
        members = []
        for obj in self.graph.objects(node, self._pred("hasMember")):
            if isinstance(obj, URIRef):
                members.append(self._object_name(obj))
        return sorted(set(members))

    def _build_member_to_stage_map(self) -> Dict[str, str]:
        out: Dict[str, str] = {}
        for stage_id, stage_rule in self.stage_scope_rules.items():
            for member in stage_rule.members:
                out[member] = stage_id
        return out

    # ------------------------------------------------------------------
    # Rule gating
    # ------------------------------------------------------------------
    def _rule_is_supported(self, rule: ActionRule) -> bool:
        """
        Skip unsupported action semantics early.
        """
        support = rule.compiler_support.strip()

        if not support:
            return True

        if support in {"parameter_fact_action", "parameter_action"}:
            return True

        # Policy / compound actions need explicit implementation contract.
        if support in {"compound_policy_action", "topology_extension_action"}:
            if rule.implementation_contract:
                return True

            self._skipped_action_rules[rule.action_type] = (
                f"unsupported compiler_support '{support}' without implementation_contract"
            )
            return False

        self._skipped_action_rules[rule.action_type] = f"unsupported compiler_support '{support}'"
        return False

    def _select_targets_for_rule(self, rule: ActionRule) -> List[TargetView]:
        matched: List[TargetView] = []

        for target in self.targets.values():
            if not self._target_matches_rule(rule, target):
                continue
            matched.append(target)

        matched.sort(key=lambda t: t.object_id)
        return matched

    def _target_matches_rule(self, rule: ActionRule, target: TargetView) -> bool:
        # explicit target allowlist
        if rule.allowed_targets:
            if target.object_id not in rule.allowed_targets:
                return False

        # target type filter
        if rule.allowed_target_types:
            target_types = set(target.effective_types)
            if not any(t in target_types for t in rule.allowed_target_types):
                return False

        # profile filter
        if rule.supported_profiles:
            if not any(p in target.capability_profiles for p in rule.supported_profiles):
                return False

        # stage/member scope rule enforcement
        stage_rule = self.stage_scope_rules.get(target.object_id)
        if stage_rule is not None:
            if rule.action_type not in stage_rule.allowed_stage_level_actions:
                return False

        parent_stage_id = self.member_to_stage.get(target.object_id)
        if parent_stage_id is not None:
            parent_stage_rule = self.stage_scope_rules[parent_stage_id]
            if rule.action_type in parent_stage_rule.disallowed_member_isolated_actions:
                if self.notes_for_compiler.get(
                    "disallow_member_isolated_actions_when_stage_scope_rule_exists",
                    True,
                ):
                    return False

        # target override: if preferred_actions exists and special role says only expose subset,
        # we treat it as a soft allowlist only for clearly restricted cases.
        override = self.target_overrides.get(target.object_id, {})
        preferred_actions = override.get("preferred_actions", [])
        special_roles = override.get("special_roles", [])

        if preferred_actions and "passive_transport_conveyor" in special_roles:
            if rule.action_type not in preferred_actions:
                return False

        return True

    # ------------------------------------------------------------------
    # Compilation
    # ------------------------------------------------------------------
    def _compile_rule_for_target(self, rule: ActionRule, target: TargetView) -> List[CompiledAction]:
        # parameter-based actions
        if rule.parameter_mapping:
            return self._compile_parameter_based_actions(rule, target)

        # decision-variable / policy actions
        if rule.decision_variables:
            action = self._compile_decision_variable_action(rule, target)
            return [action] if action is not None else []

        # nothing concrete to compile
        self._skipped_action_rules.setdefault(
            rule.action_type,
            "no parameter_mapping or decision_variables available for compilation",
        )
        return []

    def _compile_parameter_based_actions(self, rule: ActionRule, target: TargetView) -> List[CompiledAction]:
        actions: List[CompiledAction] = []

        for parameter_name in rule.parameter_mapping:
            resolution = self._resolve_parameter_for_target(target, parameter_name)

            if resolution is None:
                continue

            mode = resolution["mode"]
            expanded_targets = resolution["expanded_targets"]
            fact = resolution["fact"]

            if fact is not None and fact.is_locked:
                continue

            value_domain = self._build_value_domain(rule, target, parameter_name, fact)

            hard_constraints = list(rule.hard_constraints)
            rationale = list(rule.examples)
            repair_hints = list(rule.objective_hints)

            if mode == "stage_member_parameter":
                default_constraint = (
                    "For ParallelStage targets, all member machines must be changed consistently."
                )
                if default_constraint not in hard_constraints:
                    hard_constraints.append(default_constraint)

            action = CompiledAction(
                action_id=self._build_action_id(rule.action_type, target.object_id, parameter_name),
                action_type=rule.action_type,
                target=target.object_id,
                target_type=target.primary_type,
                parameter=parameter_name,
                value_domain=value_domain,
                expanded_targets=expanded_targets,
                preconditions=[],
                hard_constraints=hard_constraints,
                repair_hints=repair_hints,
                rationale=rationale,
                implementation_contract=dict(rule.implementation_contract),
            )
            actions.append(action)

        return actions

    def _compile_decision_variable_action(self, rule: ActionRule, target: TargetView) -> Optional[CompiledAction]:
        # Engineering rule:
        # decision-variable actions are only allowed with explicit implementation contract.
        if not rule.implementation_contract:
            return None

        value_domain = {
            "type": "compound_decision",
            "decision_variables": list(rule.decision_variables),
        }

        action = CompiledAction(
            action_id=self._build_action_id(rule.action_type, target.object_id, "decision_bundle"),
            action_type=rule.action_type,
            target=target.object_id,
            target_type=target.primary_type,
            parameter="decision_bundle",
            value_domain=value_domain,
            expanded_targets=list(target.members) if target.primary_type == "ParallelStage" else [],
            preconditions=[],
            hard_constraints=list(rule.hard_constraints),
            repair_hints=list(rule.objective_hints),
            rationale=list(rule.examples),
            implementation_contract=dict(rule.implementation_contract),
        )
        return action

    def _resolve_parameter_for_target(
        self,
        target: TargetView,
        parameter_name: str,
    ) -> Optional[Dict[str, Any]]:
        """
        Return one of:
          - direct target parameter
          - stage-level parameter on ParallelStage via member parameters
        """
        # direct parameter on the target itself
        direct_fact = target.parameters.get(parameter_name)
        if direct_fact is not None:
            return {
                "mode": "direct",
                "expanded_targets": [],
                "fact": direct_fact,
            }

        # stage-level: resolve via members if target is a stage and members all expose the parameter
        if target.primary_type == "ParallelStage" and target.members:
            member_facts: List[ParameterFactView] = []

            for member_id in target.members:
                member_target = self.targets.get(member_id)
                if member_target is None:
                    return None
                fact = member_target.parameters.get(parameter_name)
                if fact is None:
                    return None
                member_facts.append(fact)

            if not member_facts:
                return None

            # If any member fact is locked, the stage-level parameter should be treated as locked.
            synthetic_fact = ParameterFactView(
                name=parameter_name,
                value=member_facts[0].value,
                unit=member_facts[0].unit,
                locked_in_graph=any(f.locked_in_graph for f in member_facts),
                locked_by_rule=any(f.locked_by_rule for f in member_facts),
                source_of_truth=member_facts[0].source_of_truth,
            )

            return {
                "mode": "stage_member_parameter",
                "expanded_targets": list(target.members),
                "fact": synthetic_fact,
            }

        return None

    def _build_value_domain(
        self,
        rule: ActionRule,
        target: TargetView,
        parameter_name: str,
        fact: Optional[ParameterFactView],
    ) -> Dict[str, Any]:
        current_value = fact.value if fact is not None else None

        if rule.max_relative_increase is not None:
            max_inc = float(rule.max_relative_increase)
            return {
                "type": "relative_change",
                "direction": "increase",
                "min": 0.0,
                "max": max_inc,
                "suggested_values": self._relative_suggestions(max_inc),
            }

        if rule.max_relative_decrease is not None:
            max_dec = float(rule.max_relative_decrease)
            return {
                "type": "relative_change",
                "direction": "decrease",
                "min": 0.0,
                "max": max_dec,
                "suggested_values": self._relative_suggestions(max_dec),
            }

        # Heuristics for integer structural parameters
        if parameter_name == "capacity":
            return self._capacity_value_domain(current_value)

        if parameter_name == "number_of_parallel_units":
            return self._parallel_units_value_domain(current_value)

        # Fallback: leave domain open but explicit
        return {
            "type": "unspecified",
            "current_value": current_value,
            "notes": [
                "No explicit numeric domain was specified in the canonical rules file."
            ],
        }

    def _capacity_value_domain(self, current_value: Optional[float]) -> Dict[str, Any]:
        cur = int(round(current_value)) if current_value is not None else 1
        cur = max(cur, 1)

        if cur <= 5:
            max_val = cur + 5
            candidates = [cur + 1, cur + 2, cur + 3, cur + 5]
        elif cur <= 20:
            max_val = cur + max(10, int(math.ceil(cur * 0.5)))
            candidates = [cur + 2, cur + 5, cur + 10]
        else:
            max_val = cur + max(20, int(math.ceil(cur * 0.25)))
            candidates = [cur + 5, cur + 10, cur + 20]

        candidates = sorted({x for x in candidates if x <= max_val})
        return {
            "type": "integer_range",
            "min": cur + 1,
            "max": max_val,
            "suggested_values": candidates,
        }

    def _parallel_units_value_domain(self, current_value: Optional[float]) -> Dict[str, Any]:
        cur = int(round(current_value)) if current_value is not None else 1
        cur = max(cur, 1)

        suggested = [cur + 1]
        return {
            "type": "integer_range",
            "min": cur + 1,
            "max": cur + 2,
            "suggested_values": suggested,
        }

    def _relative_suggestions(self, max_delta: float) -> List[float]:
        if max_delta <= 0:
            return []
        suggestions = sorted({
            round(max_delta * 0.25, 4),
            round(max_delta * 0.5, 4),
            round(max_delta, 4),
        })
        return [x for x in suggestions if x > 0]

    def _build_action_id(self, action_type: str, target: str, parameter: Optional[str]) -> str:
        if parameter:
            return f"{action_type}__{target}__{parameter}"
        return f"{action_type}__{target}"

    def _deduplicate_actions(self, actions: List[CompiledAction]) -> List[CompiledAction]:
        out: Dict[str, CompiledAction] = {}
        for action in actions:
            out[action.action_id] = action
        return [out[k] for k in sorted(out.keys())]

    # ------------------------------------------------------------------
    # RDF helpers
    # ------------------------------------------------------------------
    def _pred(self, local: str) -> URIRef:
        return URIRef(KG + local)

    def _get_first_literal(self, subject: URIRef, predicate_local: str) -> Optional[Literal]:
        for obj in self.graph.objects(subject, self._pred(predicate_local)):
            if isinstance(obj, Literal):
                return obj
        return None

    def _get_first_object(self, subject: URIRef, predicate_local: str) -> Optional[URIRef]:
        for obj in self.graph.objects(subject, self._pred(predicate_local)):
            if isinstance(obj, URIRef):
                return obj
        return None

    def _object_name(self, node: URIRef) -> str:
        lit = self._get_first_literal(node, "objectName")
        if lit is not None:
            return str(lit)
        return self._local_name(node)

    def _local_name(self, uri: Any) -> str:
        if uri is None:
            return ""
        text = str(uri)
        if "#" in text:
            return text.rsplit("#", 1)[-1]
        if "/" in text:
            return text.rsplit("/", 1)[-1]
        return text

    def _literal_str(self, value: Any) -> str:
        if value is None:
            return ""
        if isinstance(value, Literal):
            return str(value)
        return str(value)

    def _safe_float(self, value: Any, default: Optional[float]) -> Optional[float]:
        if value is None:
            return default
        try:
            return float(str(value))
        except Exception:
            return default

    def _literal_bool(self, value: Any, default: bool = False) -> bool:
        if value is None:
            return default
        s = str(value).strip().lower()
        if s in {"true", "1"}:
            return True
        if s in {"false", "0"}:
            return False
        return default