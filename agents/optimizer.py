from openai import OpenAI
import json
import re
from helpers.runner import run_python_code


class Modeloptimizer:
    def __init__(self, client: OpenAI):
        self.client = client

    def optimize(self, model_code: str, action_space=None):
        """
        Nils-style optimizer with KG action-space grounding.

        Flow:
        1. Run the current model_code.
        2. Extract lines after "=== Bottleneck Frequency over runs ===".
        3. Parse bottleneck target ids.
        4. Deterministically filter KG-derived action space by bottleneck targets.
        5. Ask the LLM to select exactly 3 executable actions from the filtered candidates.
        """
        print("\nOptimizer activated:")
        print("\nLooking for bottlenecks:")

        bottlenecks = self._extract_bottlenecks(model_code)
        print(f"\nBottlenecks: {bottlenecks}")

        bottleneck_targets = self._parse_bottleneck_targets(bottlenecks, top_n=3)

        action_space_obj = self._load_action_space(action_space)
        candidate_payload = self._filter_action_space_by_bottlenecks(
            action_space=action_space_obj,
            bottleneck_targets=bottleneck_targets,
        )
        compact_candidate_payload = self._compact_candidate_actions(candidate_payload)

        print("\nOptimizer candidate action summary:")
        print(json.dumps(
            {
                "bottleneck_targets": compact_candidate_payload["bottleneck_targets"],
                "expanded_target_set": compact_candidate_payload["expanded_target_set"],
                "candidate_count": compact_candidate_payload["candidate_count"],
            },
            indent=2,
            ensure_ascii=False,
        ))

        if compact_candidate_payload["candidate_count"] == 0:
            raise ValueError(
                "No candidate actions found for bottleneck targets. "
                f"bottleneck_targets={bottleneck_targets}"
            )

        print("\nLooking for solutions:")
        suggestions = self._suggest_improvements(
            results_bottleneck="\n".join(bottlenecks),
            candidate_payload=compact_candidate_payload,
        )

        return self._normalize_output(suggestions)

    def _suggest_improvements(
        self,
        results_bottleneck,
        candidate_payload,
        model="gpt-4o",
        response_format={"type": "json_object"},
    ):
        candidate_actions_text = json.dumps(
            candidate_payload,
            ensure_ascii=False,
            indent=2,
            default=str,
        )

        prompt = (
            "You are the Optimizer agent in a KG-constrained DES adaptation system.\n\n"
            "The simulation model has already been executed. "
            "The bottleneck analysis output is provided below.\n\n"
            "Your task is to select exactly 3 executable improvement actions from the provided candidate actions.\n"
            "The candidate actions were deterministically filtered from the KG-derived action space using the detected bottleneck targets.\n\n"
            "Rules:\n"
            "1. Select only actions that exist in candidate_actions.\n"
            "2. Do not invent targets, parameters, action types, or value ranges.\n"
            "3. Prefer actions directly targeting the bottleneck targets.\n"
            "4. If multiple actions target the same bottleneck, choose the action most likely to improve throughput or reduce bottleneck utilization.\n"
            "5. Respect value_domain, hard_constraints, expanded_targets, and repair_hints.\n"
            "6. The generated_instruction must be self-contained and directly implementable by CPD and the Adapter.\n"
            "   It must include the target id, parameter name, current value when available, chosen value or relative change, and scope boundary.\n"
            "7. selected_actions metadata is used for terminal display, logging, audit, and Adapter grounding only.\n"
            "   The natural-language generated_instruction remains the primary downstream instruction.\n"
            "8. Do not change the Required KPI/output contract.\n"
            "9. Do not add ontology-observable reporting to the final output.\n\n"
            "Return only valid JSON in exactly this schema:\n"
            "{\n"
            '  "selected_actions": [\n'
            "    {\n"
            '      "action_id": "action id from candidate_actions",\n'
            '      "action_type": "action type from candidate_actions",\n'
            '      "target": "target from candidate_actions",\n'
            '      "target_type": "target_type from candidate_actions",\n'
            '      "parameter": "parameter from candidate_actions",\n'
            '      "chosen_value": "chosen value or relative change within value_domain",\n'
            '      "expanded_targets": [],\n'
            '      "hard_constraints": [],\n'
            '      "repair_hints": [],\n'
            '      "generated_instruction": "self-contained natural-language instruction including target, parameter, current value when available, chosen value or relative change, and scope boundary",\n'
            '      "justification": "short rationale based on bottleneck lines and candidate action"\n'
            "    }\n"
            "  ]\n"
            "}\n\n"
            "Bottleneck analysis lines:\n"
            f"{results_bottleneck}\n\n"
            "Filtered KG-derived candidate actions:\n"
            f"```json\n{candidate_actions_text}\n```"
        )

        resp = self.client.chat.completions.create(
            model=model,
            response_format=response_format,
            messages=[{"role": "user", "content": prompt}],
        )

        try:
            return json.loads(resp.choices[0].message.content.strip())
        except Exception:
            raise

    def _extract_bottlenecks(self, model_code):
        output_bottleneck = run_python_code(model_code)
        all_output = output_bottleneck.splitlines()
        start_collecting = False
        filtered_output = []

        for line in all_output:
            stripped = line.strip()

            if start_collecting:
                if stripped.startswith("==="):
                    break
                if stripped:
                    filtered_output.append(stripped)

            if "=== Bottleneck Frequency over runs ===" in stripped:
                start_collecting = True
                continue

        return filtered_output
    
    def _parse_bottleneck_targets(self, bottleneck_lines, top_n=3):
        targets = []

        for line in bottleneck_lines:
            text = str(line).strip()
            if not text:
                continue

            match = re.match(r"^([A-Za-z0-9_]+)\s*:\s*\d+\s+times", text)
            if match:
                targets.append(match.group(1))

            if len(targets) >= top_n:
                break

        return targets

    def _load_action_space(self, action_space):
        if action_space is None:
            return {}

        if isinstance(action_space, (dict, list)):
            return action_space

        if isinstance(action_space, str):
            try:
                with open(action_space, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                return {"raw_action_space": action_space}

        return {"raw_action_space": str(action_space)}
    
    def _filter_action_space_by_bottlenecks(self, action_space, bottleneck_targets):
        actions = action_space.get("actions", []) if isinstance(action_space, dict) else []
        summary = action_space.get("summary", {}) if isinstance(action_space, dict) else {}

        target_set = set(bottleneck_targets)

        parallel_stages = summary.get("parallel_stages", {}) or {}

        for group_id, members in parallel_stages.items():
            member_set = set(members or [])

            if group_id in target_set:
                target_set.update(member_set)

            if target_set.intersection(member_set):
                target_set.add(group_id)
                target_set.update(member_set)

        candidate_actions = []

        for action in actions:
            if not isinstance(action, dict):
                continue

            target = action.get("target")
            expanded_targets = action.get("expanded_targets", []) or []

            if target in target_set:
                candidate_actions.append(action)
                continue

            if set(expanded_targets).intersection(target_set):
                candidate_actions.append(action)
                continue

        return {
            "bottleneck_targets": bottleneck_targets,
            "expanded_target_set": sorted(target_set),
            "candidate_count": len(candidate_actions),
            "candidate_actions": candidate_actions,
        }
    
    def _compact_candidate_actions(self, candidate_payload):
        compact_actions = []

        for action in candidate_payload.get("candidate_actions", []):
            value_domain = action.get("value_domain", {})
            compact_actions.append(
                {
                    "action_id": action.get("action_id"),
                    "action_type": action.get("action_type"),
                    "target": action.get("target"),
                    "target_type": action.get("target_type"),
                    "parameter": action.get("parameter"),
                    "current_value": (
                        value_domain.get("current_value")
                        if isinstance(value_domain, dict)
                        else action.get("current_value")
                    ),
                    "value_domain": value_domain,
                    "expanded_targets": action.get("expanded_targets", []),
                    "hard_constraints": action.get("hard_constraints", []),
                    "repair_hints": action.get("repair_hints", []),
                }
            )

        return {
            "bottleneck_targets": candidate_payload.get("bottleneck_targets", []),
            "expanded_target_set": candidate_payload.get("expanded_target_set", []),
            "candidate_count": len(compact_actions),
            "candidate_actions": compact_actions,
        }

    def _normalize_output(self, suggestions):
        """
        Keep Nils-style downstream flow:
        - instructions continue to CPD and Adapter.
        - selected_actions are kept only for terminal display, logging, and audit.
        """
        if not isinstance(suggestions, dict):
            return {
                "instructions": [],
                "selected_actions": [],
            }

        selected_actions = suggestions.get("selected_actions", [])
        if not isinstance(selected_actions, list):
            selected_actions = []

        normalized_actions = []
        instructions = []

        for action in selected_actions[:3]:
            if not isinstance(action, dict):
                continue

            instruction = (
                action.get("generated_instruction")
                or action.get("instruction")
                or self._instruction_from_action(action)
            )

            if not instruction:
                continue

            action["generated_instruction"] = instruction
            normalized_actions.append(action)
            instructions.append(instruction)

        # Fallback for older schemas.
        if not instructions:
            raw_instructions = suggestions.get("instructions", [])
            if isinstance(raw_instructions, list):
                instructions = [
                    str(item).strip()
                    for item in raw_instructions
                    if str(item).strip()
                ][:3]

        return {
            "instructions": instructions[:3],
            "selected_actions": normalized_actions[:3],
        }
    
    def _instruction_from_action(self, action):
        target = action.get("target", "the selected target")
        action_type = action.get("action_type", "modify")
        parameter = action.get("parameter", "the selected parameter")
        range_text = self._range_text(action)

        if action_type == "increase_transport_speed":
            return f"Increase the transport speed of {target} within the allowed range ({range_text})."
        if action_type == "increase_buffer_capacity":
            return f"Increase the buffer capacity of {target} within the allowed range ({range_text})."
        if action_type == "decrease_processing_time":
            return f"Decrease the processing time of {target} within the allowed range ({range_text})."
        if action_type == "increase_availability":
            return f"Increase the availability of {target} within the allowed range ({range_text})."
        if action_type == "decrease_down_time":
            return f"Decrease the mean time to repair of {target} within the allowed range ({range_text})."
        if action_type == "decrease_power_level":
            return f"Decrease the power parameter {parameter} of {target} within the allowed range ({range_text})."

        return f"Modify {parameter} of {target} according to action {action_type} within the allowed range ({range_text})."

    def _range_text(self, action):
        value_domain = action.get("value_domain", {})
        if not isinstance(value_domain, dict):
            return str(value_domain)

        parts = []
        if "direction" in value_domain:
            parts.append(f"direction={value_domain['direction']}")
        if "current_value" in value_domain:
            parts.append(f"current={value_domain['current_value']}")
        if "min" in value_domain:
            parts.append(f"min={value_domain['min']}")
        if "max" in value_domain:
            parts.append(f"max={value_domain['max']}")
        if "suggested_values" in value_domain:
            parts.append(f"suggested_values={value_domain['suggested_values']}")

        return ", ".join(parts) if parts else json.dumps(value_domain, ensure_ascii=False, default=str)
