from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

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
        Structured-first adapter.

        Priority:
        1) proposal_record (source of truth)
        2) instruction (human-readable rendering)

        The adapter returns KPI results of the adapted model, as before.
        """
        resolved_instruction = self._resolve_instruction(instruction, proposal_record)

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
    # Internal helpers
    # ------------------------------------------------------------------
    def _resolve_instruction(
        self,
        instruction: Optional[str],
        proposal_record: Optional[Dict[str, Any]],
    ) -> str:
        if instruction and str(instruction).strip():
            return str(instruction).strip()

        if proposal_record:
            return self._render_instruction_from_record(proposal_record)

        raise ValueError("Neither instruction nor proposal_record was provided to Modeladaptor.")

    def _render_instruction_from_record(self, proposal_record: Dict[str, Any]) -> str:
        action_type = proposal_record.get("action_type")
        target = proposal_record.get("target")
        parameter = proposal_record.get("parameter")
        chosen_value = proposal_record.get("chosen_value")
        expanded_targets = proposal_record.get("expanded_targets", []) or []

        if action_type == "increase_availability":
            pct = self._format_percent(chosen_value)
            if expanded_targets:
                return f"Increase the availability of {target} by {pct} consistently for members {expanded_targets}."
            return f"Increase the availability of {target} by {pct}."

        if action_type == "decrease_down_time":
            pct = self._format_percent(chosen_value)
            if expanded_targets:
                return f"Decrease the MTTR of {target} by {pct} consistently for members {expanded_targets}."
            return f"Decrease the MTTR of {target} by {pct}."

        if action_type == "decrease_processing_time":
            pct = self._format_percent(chosen_value)
            if expanded_targets:
                return f"Decrease the process_time of {target} by {pct} consistently for members {expanded_targets}."
            return f"Decrease the process_time of {target} by {pct}."

        if action_type == "increase_transport_speed":
            pct = self._format_percent(chosen_value)
            return f"Increase the speed of {target} by {pct}."

        if action_type == "decrease_setup_time":
            pct = self._format_percent(chosen_value)
            if expanded_targets:
                return f"Decrease the setup_time of {target} by {pct} consistently for members {expanded_targets}."
            return f"Decrease the setup_time of {target} by {pct}."

        if action_type == "decrease_power_level":
            pct = self._format_percent(chosen_value)
            if expanded_targets:
                return f"Decrease {parameter} of {target} by {pct} consistently for members {expanded_targets}."
            return f"Decrease {parameter} of {target} by {pct}."

        if action_type == "increase_buffer_capacity":
            return f"Increase the capacity of {target} to {chosen_value}."

        if action_type == "add_parallel_operation":
            return (
                f"Add one additional parallel unit to stage {target}; "
                f"the requested number_of_parallel_units becomes {chosen_value}. "
                f"Preserve routing order and downstream merge validity."
            )

        if action_type == "washer_sub_batch_release":
            return (
                f"Apply washer sub-batch release control at {target} by tuning "
                f"buffer capacity, reorder point, and sub_batch_size."
            )

        return f"Modify the model according to proposal_record: {json.dumps(proposal_record, ensure_ascii=False)}"

    def _format_percent(self, value: Any) -> str:
        try:
            if value is None:
                return "the specified percentage"
            return f"{float(value) * 100:.1f}%"
        except Exception:
            return "the specified percentage"

    def _proposal_context_block(self, proposal_record: Optional[Dict[str, Any]]) -> str:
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
            "expanded_targets": proposal_record.get("expanded_targets", []),
            "hard_constraints": proposal_record.get("hard_constraints", []),
            "repair_hints": proposal_record.get("repair_hints", []),
            "justification": proposal_record.get("justification", ""),
        }
        return json.dumps(compact, ensure_ascii=False, indent=2)

    def _is_structural_action(self, proposal_record: Optional[Dict[str, Any]]) -> bool:
        if not proposal_record:
            return False
        return proposal_record.get("action_type") in {"add_parallel_operation"}

    def _operator_analyze_instruction(
        self,
        instruction: str,
        original_code: str,
        proposal_record: Optional[Dict[str, Any]] = None,
        model: str = "gpt-4o",
        response_format: Dict[str, str] = {"type": "json_object"},
    ):
        # 对 stage-level / structural proposal，不允许分析器随意拆分成局部动作
        if proposal_record:
            target_type = proposal_record.get("target_type")
            action_type = proposal_record.get("action_type")
            if target_type == "ParallelStage" or action_type in {"add_parallel_operation"}:
                return {"steps": [instruction]}

        prompt = (
            "You are an operator agent that analyzes a code modification task. "
            "Consider the following instruction and the provided Python code. "
            "Your goal is to decide if the instruction is compound and, if so, split it into sequential steps. "
            "However, do not split stage-level consistency requirements into partial member-level edits. "
            "If a structured proposal record is provided, treat it as the source of truth. "
            "Only output valid JSON.\n\n"
            f"Here is my Python code:\n\n```python\n{original_code}\n```\n\n"
            f"Instruction: {instruction}\n\n"
            f"Structured proposal record:\n{self._proposal_context_block(proposal_record)}"
        )

        resp = self.client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            response_format=response_format
        )

        operator_output = resp.choices[0].message.content.strip()
        try:
            instructions_json = json.loads(operator_output)
            return instructions_json
        except Exception:
            return {"steps": [instruction]}

    def _inspector(
        self,
        code: str,
        model: str = "o3-mini"
    ):
        prompt = (
            "Please evaluate if the following Python code is correct. "
            "If it is correct, do nothing. If it is incorrect, please adapt it so that it runs correctly. "
            "Only answer with the code.\n\n"
            f"```python\n{code}\n```"
        )
        resp = self.client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}]
        )
        return resp.choices[0].message.content

    def _modify_code(
        self,
        original_code: str,
        instruction: str,
        proposal_record: Optional[Dict[str, Any]] = None,
        model: str = "o3-mini"
    ):
        proposal_context = self._proposal_context_block(proposal_record)

        stage_consistency_block = ""
        structural_block = ""

        if proposal_record:
            target_type = proposal_record.get("target_type")
            expanded_targets = proposal_record.get("expanded_targets", []) or []
            action_type = proposal_record.get("action_type")
            chosen_value = proposal_record.get("chosen_value")
            parameter = proposal_record.get("parameter")
            target = proposal_record.get("target")

            if target_type == "ParallelStage" and expanded_targets:
                stage_consistency_block = (
                    "\nStage-level consistency requirement:\n"
                    f"- This proposal targets stage {target}.\n"
                    f"- The following members must be handled consistently: {expanded_targets}\n"
                    "- Do not silently modify only a subset of these members.\n"
                    "- If you cannot implement the change consistently for all listed members, return the original code unchanged.\n"
                )

            if action_type == "add_parallel_operation":
                structural_block = (
                    "\nStructural action requirement:\n"
                    f"- Requested action: add_parallel_operation on {target}\n"
                    f"- Requested resulting number_of_parallel_units: {chosen_value}\n"
                    "- Only implement this if you can safely and fully add the new unit, preserve routing order, "
                    "and preserve downstream merge correctness.\n"
                    "- If you cannot implement the structural change safely and completely, return the original code unchanged.\n"
                )

            if action_type in {
                "increase_availability",
                "decrease_down_time",
                "decrease_processing_time",
                "increase_transport_speed",
                "decrease_setup_time",
                "decrease_power_level",
                "increase_buffer_capacity",
            }:
                structural_block += (
                    "\nParameter modification requirement:\n"
                    f"- Target: {target}\n"
                    f"- Parameter: {parameter}\n"
                    f"- Chosen value: {chosen_value}\n"
                    "- Apply the change in the code where the relevant parameter is actually defined.\n"
                    "- Keep all unrelated logic unchanged.\n"
                )

        prompt = (
            f"Here is my Python code:\n\n```python\n{original_code}\n```\n\n"
            f"Modify it according to this instruction:\n\n{instruction}\n\n"
            "Structured proposal record (source of truth if provided):\n"
            f"{proposal_context}\n"
            f"{stage_consistency_block}"
            f"{structural_block}"
            "\nGeneral requirements:\n"
            "- Keep the code executable.\n"
            "- Preserve all unrelated functionality.\n"
            "- Do not invent a partial implementation for a stage-level action.\n"
            "- If the requested change cannot be implemented safely and completely, return the original code unchanged.\n"
            "Only answer with the code."
        )

        resp = self.client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}]
        )
        return resp.choices[0].message.content