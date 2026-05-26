from openai import OpenAI
import json
from helpers.other_helpers import retrieve_KPIs, save_model, remove_code_wrappers


ADAPTER_RULES = """
Rules for modifying the simulation model:
- Make the smallest local edit required by the instruction. Do not rewrite the model.
- All parameters are keyword arguments in class instantiations:
  proc_time_s, availability_pct, mttr_s, working_kw, waiting_kw,
  transition_kj, capacity (for simpy.Store).
  Find the matching argument and change its value directly.
- For ParallelStage actions the instruction will name every member variable
  (e.g. OP70_1, OP70_2, OP70_3). Apply the change to all named instances.
- Do not change topology, imports, store connections, demand logic, or KPI contract.
- Do not restructure run_simulation().
"""


class Modeladaptor:
    def __init__(self, client: OpenAI):
        self.client = client

    def adapter(
        self,
        original_code: str,
        instruction: str,
        final_path: str,
        multi_agent_setting: bool,
        index_model: int = 0,
    ):
        print("\nAdapting process:")

        if not multi_agent_setting:
            print(f"Step {index_model} Worker activated:")
            adapted_code = self._modify_code(original_code, instruction)

        else:
            print(f"Step {index_model} Instructor activated:")
            steps = self._split_instruction(instruction, original_code)

            current_code = original_code
            for step in steps:
                print("Worker activated:")
                current_code = self._modify_code(current_code, step)

            print("Inspector activated:")
            adapted_code = self._inspector(current_code)

        clean_code = remove_code_wrappers(adapted_code)
        save_model(clean_code, final_path, f"adapted_model_step{index_model}.py")

        return retrieve_KPIs(clean_code, f"Adapted model version {index_model}")

    # ── private ──────────────────────────────────────────────────────────────

    def _split_instruction(
        self,
        instruction: str,
        original_code: str,
        model: str = "gpt-4o",
        response_format={"type": "json_object"},
    ) -> list[str]:
        prompt = (
            "You are an operator agent. Decide whether the instruction contains "
            "multiple independent local numeric edits. If yes, split into sequential steps. "
            "Each step must be a short natural-language edit instruction — not code.\n\n"
            f"{ADAPTER_RULES}\n"
            "Return only valid JSON: {\"steps\": [\"step 1\", \"step 2\"]}\n\n"
            f"Instruction:\n{instruction}\n\n"
            f"Current model:\n```python\n{original_code}\n```"
        )
        resp = self.client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            response_format=response_format,
        )
        try:
            return json.loads(resp.choices[0].message.content.strip()).get("steps", [instruction])
        except Exception:
            return [instruction]

    def _modify_code(
        self,
        original_code: str,
        instruction: str,
        model: str = "o3-mini",
    ) -> str:
        prompt = (
            "Modify the Python simulation model according to the instruction "
            "by making the smallest local edit only.\n\n"
            f"{ADAPTER_RULES}\n"
            "Return the complete Python code only. No markdown fences, no explanation.\n\n"
            f"Instruction:\n{instruction}\n\n"
            f"Model:\n```python\n{original_code}\n```"
        )
        resp = self.client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
        )
        return resp.choices[0].message.content

    def _inspector(
        self,
        code: str,
        model: str = "o3-mini",
    ) -> str:
        prompt = (
            "Check that the adapted Python simulation model is correct and runnable.\n\n"
            f"{ADAPTER_RULES}\n"
            "Verify:\n"
            "- The intended parameter change was applied to the correct variable(s).\n"
            "- For ParallelStage actions, the change was applied to every named member.\n"
            "- No topology, imports, demand logic, or KPI contract was altered.\n"
            "- The code is valid Python.\n\n"
            "If correct, return unchanged. If not, fix it. "
            "Return the complete Python code only. No markdown fences, no explanation.\n\n"
            f"```python\n{code}\n```"
        )
        resp = self.client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
        )
        return resp.choices[0].message.content
