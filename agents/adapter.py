from __future__ import annotations

import json
from typing import Any, Dict, Optional

from openai import OpenAI

from helpers.other_helpers import retrieve_KPIs, save_model, remove_code_wrappers


class Modeladaptor:
    def __init__(self, client: OpenAI):
        self.client = client

    def adapter(
        self,
        original_code: str,
        instruction: Optional[str] = None,
        proposal_record: Optional[Dict[str, Any]] = None,
        final_path: str = "",
        multi_agent_setting: bool = False,
        index_model: int = 0,
    ):
        """
        Adapt a simulation model according to either:
        1) a plain instruction, or
        2) a structured proposal_record from the KG-derived action space.

        The adapter does not define action semantics itself.
        Action meaning, target, parameter, value, constraints, and repair hints
        must come from the provided instruction and proposal_record.
        """
        resolved_instruction = self._resolve_instruction(
            instruction=instruction,
            proposal_record=proposal_record,
        )

        print("\nAdapting process:")

        if not multi_agent_setting:
            print(f"Step {index_model} Worker activated:")
            adapted_code = self._modify_code(
                original_code=original_code,
                instruction=resolved_instruction,
                proposal_record=proposal_record,
            )

        else:
            print(f"Step {index_model} Instructor activated:")

            instructions = self._operator_analyze_instruction(
                instruction=resolved_instruction,
                original_code=original_code,
                proposal_record=proposal_record,
            )

            steps = instructions.get("steps", [resolved_instruction])

            current_code = original_code

            for step in steps:
                print("Worker activated:")

                adapted_code_piece = self._modify_code(
                    original_code=current_code,
                    instruction=step,
                    proposal_record=proposal_record,
                )

                current_code = remove_code_wrappers(adapted_code_piece)

            print("Inspector activated:")
            adapted_code = self._inspector(current_code)

        clean_code = remove_code_wrappers(adapted_code)

        filename = f"adapted_model_step{index_model}.py"
        save_model(clean_code, final_path, filename)

        modelinfo = f"Adapted model version {index_model}"
        return retrieve_KPIs(clean_code, str(modelinfo))

    # ------------------------------------------------------------------
    # Instruction and proposal handling
    # ------------------------------------------------------------------
    def _resolve_instruction(
        self,
        instruction: Optional[str],
        proposal_record: Optional[Dict[str, Any]],
    ) -> str:
        if instruction and str(instruction).strip():
            return str(instruction).strip()

        if proposal_record:
            for key in ("generated_instruction", "instruction", "description"):
                value = proposal_record.get(key)
                if value and str(value).strip():
                    return str(value).strip()

            return self._generic_instruction_from_record(proposal_record)

        raise ValueError(
            "Neither instruction nor proposal_record was provided to Modeladaptor."
        )

    def _generic_instruction_from_record(
        self,
        proposal_record: Dict[str, Any],
    ) -> str:
        action_id = proposal_record.get("action_id", "")
        action_type = proposal_record.get("action_type", "")
        target = proposal_record.get("target", "")
        parameter = proposal_record.get("parameter", "")
        chosen_value = proposal_record.get("chosen_value", None)

        if chosen_value is None:
            return (
                "Apply the selected structured proposal to the simulation model. "
                f"action_id={action_id}, action_type={action_type}, "
                f"target={target}, parameter={parameter}."
            )

        return (
            "Apply the selected structured proposal to the simulation model. "
            f"action_id={action_id}, action_type={action_type}, "
            f"target={target}, parameter={parameter}, chosen_value={chosen_value}."
        )

    def _proposal_context_block(
        self,
        proposal_record: Optional[Dict[str, Any]],
    ) -> str:
        if not proposal_record:
            return "No structured proposal record was provided."

        compact = {
            "source": proposal_record.get("source"),
            "action_id": proposal_record.get("action_id"),
            "action_type": proposal_record.get("action_type"),
            "target": proposal_record.get("target"),
            "target_type": proposal_record.get("target_type"),
            "parameter": proposal_record.get("parameter"),
            "chosen_value": proposal_record.get("chosen_value"),
            "value_domain": proposal_record.get("value_domain", {}),
            "expanded_targets": proposal_record.get("expanded_targets", []),
            "hard_constraints": proposal_record.get("hard_constraints", []),
            "repair_hints": proposal_record.get("repair_hints", []),
            "implementation_contract": proposal_record.get("implementation_contract", {}),
            "justification": proposal_record.get("justification", ""),
        }

        return json.dumps(compact, ensure_ascii=False, indent=2)

    def _requires_joint_application(
        self,
        proposal_record: Optional[Dict[str, Any]],
    ) -> bool:
        if not proposal_record:
            return False

        expanded_targets = proposal_record.get("expanded_targets", []) or []
        implementation_contract = proposal_record.get("implementation_contract", {}) or {}

        if expanded_targets:
            return True

        if implementation_contract:
            return True

        return False

    # ------------------------------------------------------------------
    # Multi-agent decomposition
    # ------------------------------------------------------------------
    def _operator_analyze_instruction(
        self,
        instruction: str,
        original_code: str,
        proposal_record: Optional[Dict[str, Any]] = None,
        model: str = "gpt-4o",
        response_format: Dict[str, str] = {"type": "json_object"},
    ):
        if self._requires_joint_application(proposal_record):
            return {"steps": [instruction]}

        prompt = (
            "You are an operator agent that analyzes a code modification task. "
            "Consider the instruction, the Python code, and the structured proposal record if provided. "
            "Your goal is to decide whether the instruction is compound and should be split into sequential steps. "
            "If the structured proposal record contains consistency requirements, expanded targets, hard constraints, "
            "or repair hints that must be applied together, do not split it into partial edits. "
            "Each step must remain specific and implementable. "
            "Only output valid JSON with a 'steps' list.\n\n"
            f"Here is my Python code:\n\n```python\n{original_code}\n```\n\n"
            f"Instruction:\n{instruction}\n\n"
            f"Structured proposal record:\n{self._proposal_context_block(proposal_record)}"
        )

        resp = self.client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            response_format=response_format,
        )

        operator_output = resp.choices[0].message.content.strip()

        try:
            instructions_json = json.loads(operator_output)
            if isinstance(instructions_json.get("steps"), list):
                return instructions_json
            return {"steps": [instruction]}

        except Exception:
            return {"steps": [instruction]}

    # ------------------------------------------------------------------
    # Code inspection
    # ------------------------------------------------------------------
    def _inspector(
        self,
        code: str,
        model: str = "o3-mini",
    ):
        prompt = (
            "Please evaluate if the following Python code is correct. "
            "If it is correct, do nothing. If it is incorrect, please adapt it so that it runs correctly. "
            "Only answer with the code.\n\n"
            f"```python\n{code}\n```"
        )

        resp = self.client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
        )

        return resp.choices[0].message.content

    # ------------------------------------------------------------------
    # Code modification
    # ------------------------------------------------------------------
    def _modify_code(
        self,
        original_code: str,
        instruction: str,
        proposal_record: Optional[Dict[str, Any]] = None,
        model: str = "o3-mini",
    ):
        prompt = (
            f"Here is my Python code:\n\n```python\n{original_code}\n```\n\n"
            f"Modify it according to this instruction:\n\n{instruction}\n\n"
            "Structured proposal record, if provided:\n"
            f"{self._proposal_context_block(proposal_record)}\n\n"
            "Requirements:\n"
            "- Use the structured proposal record as the source of truth when it is provided.\n"
            "- Apply only the requested change.\n"
            "- Respect target, target_type, parameter, chosen_value, value_domain, expanded_targets, hard_constraints, repair_hints, and implementation_contract if present.\n"
            "- Preserve unrelated code and behavior.\n"
            "- Do not invent additional changes.\n"
            "- Do not implement a partial edit if the proposal requires consistency across multiple targets.\n"
            "- If the requested change cannot be implemented safely and completely, return the original code unchanged.\n"
            "Only answer with the code."
        )

        resp = self.client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
        )

        return resp.choices[0].message.content