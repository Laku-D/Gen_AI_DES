from openai import OpenAI
import json

from helpers.other_helpers import retrieve_KPIs, save_model, remove_code_wrappers


RDF_BLUEPRINT_RUNTIME_CONTRACT = """
RDF-only blueprint runtime contract:

The adapted model must preserve the KPI and output interface from the RDF-only utilization blueprint.

Do not remove or rename:
- run_simulation(seed)
- build_kpis(...)
- compute_throughput(...)
- start_wip_sampling(...)
- compute_average_wip(...)
- compute_total_energy_kwh(...)
- print_required_outputs(mean_kpis, bottleneck_counter)
- rank_bottlenecks_by_utilization(stage_metrics)
- the main replication loop
- the exact marker: === Bottleneck Frequency over runs ===

The adapted model must still print parseable lines for:
- Produced Parts =
- Throughput =
- WIP =
- Energy =
- Defects =

If Backlog exists in the original model, preserve Backlog output.

The adaptation instruction may change only the selected target, parameter, or behavior.
It must not rewrite, remove, or replace the reporting interface.
"""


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
        proposal_record=None,
    ):
        print("\nAdapting process:")

        if not multi_agent_setting:
            print(f"Step {index_model} Worker activated:")
            adapted_code = self._modify_code(
                original_code,
                instruction,
                proposal_record=proposal_record,
            )

        if multi_agent_setting:
            print(f"Step {index_model} Instructor activated:")

            instructions = self._operator_analyze_instruction(
                instruction,
                original_code,
                proposal_record=proposal_record,
            )

            steps = instructions.get("steps", [instruction])

            current_code = original_code

            for step in steps:
                print("Worker activated:")
                current_code = self._modify_code(
                    current_code,
                    step,
                    proposal_record=proposal_record,
                )
                current_code = remove_code_wrappers(current_code)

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
        if proposal_record and proposal_record.get("expanded_targets"):
            return {"steps": [instruction]}

        prompt = (
            "You are an operator agent that analyzes a code modification task. "
            "Consider the following instruction, the provided Python code, and the structured proposal record if provided. "
            "Your goal is to decide if the instruction is compound and, if so, split it into sequential steps. "
            "Do not split a change if the structured proposal record indicates that multiple targets must be changed consistently. "
            "Do not create steps that modify KPI calculation, output formatting, or the main replication loop unless the proposal record explicitly targets them. "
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
            f"{RDF_BLUEPRINT_RUNTIME_CONTRACT}\n\n"
            "Use the structured proposal record as grounding if it is provided. "
            "Respect the target, parameter, chosen value, expanded targets, and hard constraints. "
            "Use proposal_record as the authoritative adaptation target when action_id, target, parameter, chosen_value, or expanded_targets are available. "
            "Apply only the requested change and preserve unrelated code. "
            "Do not rewrite the KPI calculation, main replication loop, or output interface. "
            "Only answer with the code."
        )

        resp = self.client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
        )

        return resp.choices[0].message.content

    def _inspector(self, code, model: str = "o3-mini"):
        prompt = (
            "Please evaluate if the following Python code is correct and preserves the RDF-only blueprint runtime contract. "
            "If it is correct, do nothing. If it is incorrect, please adapt it so that it runs correctly. "
            "The code must preserve KPI helper functions, the main replication loop, parseable KPI output, and the bottleneck marker. "
            "Do not remove or rename run_simulation(), build_kpis(), compute_throughput(), start_wip_sampling(), compute_average_wip(), compute_total_energy_kwh(), print_required_outputs(), or rank_bottlenecks_by_utilization(). "
            "The adapted model must still print Produced Parts, Throughput, WIP, Energy, Defects, and the exact marker === Bottleneck Frequency over runs ===. "
            "Only answer with the code.\n\n"
            f"{RDF_BLUEPRINT_RUNTIME_CONTRACT}\n\n"
            f"```python\n{code}\n```"
        )

        resp = self.client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
        )

        return resp.choices[0].message.content