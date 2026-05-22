from openai import OpenAI
import json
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
        3. Ask the LLM to choose executable natural-language modification suggestions
           from the KG-derived action space and include the executable range.
        """
        print("\nOptimizer activated:")
        print("\nLooking for bottlenecks:")
        bottlenecks = self._extract_bottlenecks(model_code)
        print(f"\nBottlenecks: {bottlenecks}")

        print("\nLooking for solutions:")
        suggestions = self._suggest_improvements(
            model_code=model_code,
            results_bottleneck="\n".join(bottlenecks),
            action_space=action_space,
        )
        return self._normalize_output(suggestions)

    def _suggest_improvements(
        self,
        model_code,
        results_bottleneck,
        action_space=None,
        model="gpt-4o",
        response_format={"type": "json_object"},
    ):
        action_space_obj = self._load_action_space(action_space)
        action_space_text = json.dumps(action_space_obj, ensure_ascii=False, indent=2, default=str)

        prompt = (
            "Please propose exactly 3 specific implementable natural-language modification suggestions "
            "to improve the simulation model.\n\n"
            "You must follow this process:\n"
            "1. Use the model output bottleneck lines to identify relevant bottleneck targets.\n"
            "2. Search the provided KG-derived action space for executable actions related to those bottlenecks.\n"
            "3. Select only actions that exist in the action space. Do not invent targets, parameters, action types, or ranges.\n"
            "4. For each suggestion, include the executable range or allowed relative change from the action space.\n"
            "5. The final instruction must be a concise natural-language instruction that the Adapter can implement.\n\n"
            "Do not change the Required KPI/output contract. "
            "Do not add ontology-observable reporting to the final output.\n\n"
            "Return only valid JSON in exactly this schema:\n"
            "{\n"
            '  "instructions": [\n'
            '    "Natural-language instruction 1",\n'
            '    "Natural-language instruction 2",\n'
            '    "Natural-language instruction 3"\n'
            "  ],\n"
            '  "proposal_records": [\n'
            "    {\n"
            '      "instruction": "Natural-language instruction 1",\n'
            '      "action_id": "action id from action_space",\n'
            '      "action_type": "action type from action_space",\n'
            '      "target": "target from action_space",\n'
            '      "parameter": "parameter from action_space",\n'
            '      "executable_range": "plain-language allowed range from action_space",\n'
            '      "rationale": "short rationale based on bottleneck lines"\n'
            "    }\n"
            "  ]\n"
            "}\n\n"
            f"Here is my Python code:\n\n```python\n{model_code}\n```\n\n"
            f"Here are the results of the bottleneck analysis:\n\n{results_bottleneck}\n\n"
            f"Here is the KG-derived action space:\n\n```json\n{action_space_text}\n```"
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

    def _normalize_output(self, suggestions):
        """
        Keep the optimizer close to Nils by returning natural-language instructions,
        while also providing proposal_records for the current KG-grounded main.py.
        """
        if not isinstance(suggestions, dict):
            return {
                "instructions": [],
                "proposal_records": [],
            }

        records = suggestions.get("proposal_records")
        instructions = suggestions.get("instructions")

        if records is None and "selected_actions" in suggestions:
            records = []
            for action in suggestions.get("selected_actions", []):
                instruction = self._instruction_from_action(action)
                records.append({
                    "instruction": instruction,
                    "action_id": action.get("action_id"),
                    "action_type": action.get("action_type"),
                    "target": action.get("target"),
                    "parameter": action.get("parameter"),
                    "executable_range": self._range_text(action),
                    "rationale": "Selected from KG-derived action space.",
                    "action": action,
                })

        if records is None:
            records = []

        if instructions is None:
            instructions = []
            for record in records:
                instruction = record.get("instruction")
                if instruction:
                    instructions.append(instruction)

        # Keep exactly up to 3 entries, preserving order.
        records = records[:3]
        instructions = instructions[:3]

        # Ensure every record has an instruction field.
        normalized_records = []
        for record in records:
            if not isinstance(record, dict):
                continue
            if not record.get("instruction"):
                record["instruction"] = self._instruction_from_action(record)
            normalized_records.append(record)

        return {
            "instructions": instructions,
            "proposal_records": normalized_records,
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
