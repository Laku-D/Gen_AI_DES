from openai import OpenAI
import json
from helpers.other_helpers import retrieve_KPIs, save_model, remove_code_wrappers


class Modeladaptor:
    def __init__(self, client: OpenAI):
        self.client = client

    def adapter(
        self,
        original_code,
        instruction,
        final_path,
        multi_agent_setting: bool,
        index_model=0,
        proposal_record=None,                                                   # 新增：可选 KG/action-space proposal metadata
    ):
        print("\nAdapting process:")

        if not multi_agent_setting:
            print(f"Step {index_model} Worker activated:")
            adapted_code = self._modify_code(
                original_code,
                instruction,
                proposal_record=proposal_record,                                # 新增：把结构化 proposal 传给 Worker
            )

        if multi_agent_setting:
            print(f"Step {index_model} Instructor activated:")

            instructions = self._operator_analyze_instruction(
                instruction,
                original_code,
                proposal_record=proposal_record,                                # 新增：Instructor 也能看到 proposal 约束
            )

            steps = instructions.get("steps", [instruction])

            current_code = original_code

            for step in steps:
                print("Worker activated:")
                current_code = self._modify_code(
                    current_code,
                    step,
                    proposal_record=proposal_record,                            # 新增：每一步都保留 proposal 约束
                )
                current_code = remove_code_wrappers(current_code)               # 新增：避免 code fence 传入下一轮修改

            print("Inspector activated:")
            adapted_code = self._inspector(current_code)

        clean_code = remove_code_wrappers(adapted_code)

        filename = f"adapted_model_step{index_model}.py"
        save_model(clean_code, final_path, filename)

        modelinfo = f"Adapted model version {index_model}"

        return retrieve_KPIs(clean_code, str(modelinfo))

    def _proposal_context_block(self, proposal_record):
        if not proposal_record:
            return "No structured proposal record was provided."

        compact = {
            "action_id": proposal_record.get("action_id"),
            "action_type": proposal_record.get("action_type"),
            "target": proposal_record.get("target"),
            "target_type": proposal_record.get("target_type"),
            "parameter": proposal_record.get("parameter"),
            "chosen_value": proposal_record.get("chosen_value"),
            "expanded_targets": proposal_record.get("expanded_targets", []),
            "hard_constraints": proposal_record.get("hard_constraints", []),
        }

        return json.dumps(compact, ensure_ascii=False, indent=2)

    def _operator_analyze_instruction(
        self,
        instruction,
        original_code,
        proposal_record=None,
        model: str = "gpt-4o",
        response_format={"type": "json_object"},
    ):
        # 新增：如果 action-space 表明这是 stage-level / multi-target 修改，就不要拆分。
        # 例如 PG70 的动作必须同时作用于 OP70_1、OP70_2、OP70_3。
        if proposal_record and proposal_record.get("expanded_targets"):
            return {"steps": [instruction]}

        prompt = (
            "You are an operator agent that analyzes a code modification task. "
            "Consider the following instruction, the provided Python code, and the structured proposal record if provided. "
            "Your goal is to decide if the instruction is compound and, if so, split it into sequential steps. "
            "Do not split a change if the structured proposal record indicates that multiple targets must be changed consistently. "
            "Only output valid JSON with a 'steps' list.\n\n"
            f"Here is my Python code:\n\n```python\n{original_code}\n```\n\n"
            f"Instruction: {instruction}\n\n"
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

    def _inspector(self, code, model: str = "o3-mini"):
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

    def _modify_code(
        self,
        original_code,
        instruction,
        proposal_record=None,
        model: str = "o3-mini",
    ):
        prompt = (
            f"Here is my Python code:\n\n```python\n{original_code}\n```\n\n"
            f"Modify it according to this instruction:\n\n{instruction}\n\n"
            f"Structured proposal record:\n{self._proposal_context_block(proposal_record)}\n\n"
            "Use the structured proposal record as grounding if it is provided. "
            "Respect the target, parameter, chosen value, expanded targets, and hard constraints. "
            "Apply only the requested change and preserve unrelated code. "
            "Only answer with the code."
        )

        resp = self.client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
        )

        return resp.choices[0].message.content