from openai import OpenAI
import json
from helpers.runner import run_python_code


class Modeloptimizer:
    def __init__(self, client: OpenAI):
        self.client = client

    def optimize(self, model_code: str, action_space=None):                     # 修改：比 Nils 原版多一个可选 action_space
        print("\nOptimizer activated:")
        print("\nLooking for bottlenecks:")

        bottlenecks = self._extract_bottlenecks(model_code)
        print(f"\nBottlenecks: {bottlenecks}")

        if action_space:                                                        # 新增：如果 main 传入 KG-derived action_space，就使用 KG 约束模式
            print("\nSelecting actions from KG-derived action space:")
            return self._suggest_improvements_from_action_space(
                bottlenecks=bottlenecks,
                action_space=action_space,
            )

        print("\nLooking for solutions:")
        suggestions = self._suggest_improvements(                               # 保留：Nils 原版自由生成建议模式
            model_code,
            "\n".join(bottlenecks),
        )
        return suggestions

    def _suggest_improvements(
        self,
        model_code,
        results_bottleneck,
        model="gpt-4o",
        response_format={"type": "json_object"},
    ):
        prompt = (
            "Please name 3 specific implementable instructions to improve the system. "
            "These should be short and concise statements, e.g. Increase the buffer size of X to 40. "
            "They should be easily implementable with the existing model. "
            f"Here is my Python code:\n\n```python\n{model_code}\n```\n\n"
            f"Here are the results of the bottleneck analysis:\n\n{results_bottleneck}\n"
            "Only answer with the instructions in a json format."
        )

        resp = self.client.chat.completions.create(
            model=model,
            response_format=response_format,
            messages=[{"role": "user", "content": prompt}],
        )

        try:
            operator_output = resp.choices[0].message.content.strip()
            instructions_json = json.loads(operator_output)
            return instructions_json
        except Exception:
            raise

    def _suggest_improvements_from_action_space(                                # 新增：KG 模式，只允许从 action_space 中选 action
        self,
        bottlenecks,
        action_space,
        model="gpt-4o",
        response_format={"type": "json_object"},
    ):
        actions = action_space.get("actions", [])

        if not actions:
            raise ValueError("No valid actions found in action_space.")

        compact_actions = []

        for action in actions:
            compact_actions.append(
                {
                    "action_id": action.get("action_id"),
                    "action_type": action.get("action_type"),
                    "target": action.get("target"),
                    "target_type": action.get("target_type"),
                    "parameter": action.get("parameter"),
                    "value_domain": action.get("value_domain", {}),
                    "expanded_targets": action.get("expanded_targets", []),
                    "hard_constraints": action.get("hard_constraints", []),
                    "repair_hints": action.get("repair_hints", []),
                }
            )

        prompt = (
            "Please select 3 specific implementable improvement actions from the provided KG-derived action space. "
            "Use the bottleneck analysis to prioritize actions. "
            "You must only select actions from the provided list. "
            "Do not invent new actions, targets, parameters, or constraints.\n\n"
            f"Bottleneck analysis:\n\n{chr(10).join(bottlenecks)}\n\n"
            f"Candidate actions:\n\n{json.dumps(compact_actions, ensure_ascii=False, indent=2)}\n\n"
            "Only answer in valid JSON with this format:\n"
            "{\n"
            '  "selected_actions": [\n'
            "    {\n"
            '      "action_id": "...",\n'
            '      "chosen_value": null,\n'
            '      "justification": "...",\n'
            '      "generated_instruction": "..."\n'
            "    }\n"
            "  ],\n"
            '  "instructions": ["..."]\n'
            "}"
        )

        resp = self.client.chat.completions.create(
            model=model,
            response_format=response_format,
            messages=[{"role": "user", "content": prompt}],
        )

        try:
            operator_output = resp.choices[0].message.content.strip()
            selected_json = json.loads(operator_output)
        except Exception:
            raise

        action_by_id = {
            action["action_id"]: action
            for action in actions
            if action.get("action_id")
        }

        selected_actions = []
        instructions = []

        for selected in selected_json.get("selected_actions", []):
            action_id = selected.get("action_id")

            if action_id not in action_by_id:
                continue

            base_action = dict(action_by_id[action_id])
            chosen_value = selected.get("chosen_value")

            if chosen_value is None:
                chosen_value = self._default_chosen_value(base_action.get("value_domain", {}))

            generated_instruction = selected.get("generated_instruction") or self._generic_instruction(
                base_action,
                chosen_value,
            )

            base_action["chosen_value"] = chosen_value
            base_action["justification"] = selected.get("justification", "")
            base_action["generated_instruction"] = generated_instruction

            selected_actions.append(base_action)
            instructions.append(generated_instruction)

        if not selected_actions:
            raise ValueError("Optimizer did not select any valid action from action_space.")

        return {
            "selected_actions": selected_actions,
            "instructions": instructions,
        }

    def _default_chosen_value(self, value_domain):                              # 新增：LLM 没填 chosen_value 时，从 action 的 value_domain 里取一个默认值
        suggested_values = value_domain.get("suggested_values", [])

        if suggested_values:
            return suggested_values[len(suggested_values) // 2]

        if value_domain.get("type") == "integer_range":
            return value_domain.get("min")

        return None

    def _generic_instruction(self, action, chosen_value=None):                  # 新增：如果 LLM 没生成自然语言 instruction，就用 action 字段拼一个
        action_id = action.get("action_id", "")
        action_type = action.get("action_type", "")
        target = action.get("target", "")
        parameter = action.get("parameter", "")

        if chosen_value is None:
            return (
                f"Apply action '{action_id}' of type '{action_type}' "
                f"to target '{target}' for parameter '{parameter}'."
            )

        return (
            f"Apply action '{action_id}' of type '{action_type}' "
            f"to target '{target}' for parameter '{parameter}' "
            f"with chosen_value={chosen_value}."
        )

    def _extract_bottlenecks(self, model_code):
        output_bottleneck = run_python_code(model_code)
        all_output = output_bottleneck.splitlines()

        start_collecting = False
        filtered_output = []

        for line in all_output:
            if start_collecting:
                filtered_output.append(line)

            if "=== Bottleneck Frequency over runs ===" in line:
                start_collecting = True
                continue

        return filtered_output