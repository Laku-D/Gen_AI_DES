from openai import OpenAI
import json
from helpers.other_helpers import retrieve_KPIs, save_model, remove_code_wrappers

ADAPTER_LOCAL_EDIT_RULES = """
    Adapter local-edit rules:

    The adapter must make the smallest local numeric edit required by the instruction.

    Hard boundaries:
    - Do not rewrite the model from scratch.
    - Do not restructure run_simulation().
    - Do not change material-flow topology.
    - Do not move, duplicate, rename, or introduce helper function definitions.
    - Do not change demand, FGI, SinkParts, SinkDefects, WIP, EnergyTracker, CountingSink, ReliabilityController, or final output format unless explicitly instructed.
    - Do not add Ontology Observables reporting.
    - Do not change the Required KPI/output contract.

    Reliability adaptation semantics:

    Baseline initialization may derive mtbf_s once from availability_pct and baseline mttr_s.

    After baseline initialization, mtbf_s and mttr_s are independent runtime variables.

    For decrease_down_time / MeanTimeToRepair actions:
    - Modify only the target-specific mttr_s variable.
    - Keep mtbf_s unchanged.
    - Keep availability_pct unchanged.
    - Do not recompute mtbf_s.
    - Do not modify unrelated targets.

    Correct example:
        OP10_mttr_s = OP10_baseline_mttr_s
    becomes:
        OP10_mttr_s = OP10_baseline_mttr_s * 0.8

    For increase_availability actions:
    - Modify only the target-specific mtbf_s variable.
    - Keep mttr_s unchanged.
    - Keep availability_pct unchanged.
    - Do not recompute mttr_s.
    - Do not modify unrelated targets.

    Correct example:
        OP10_mtbf_s = availability_to_mtbf_s(OP10_baseline_availability_pct, OP10_baseline_mttr_s)
    becomes:
        OP10_mtbf_s = availability_to_mtbf_s(OP10_baseline_availability_pct, OP10_baseline_mttr_s) * 1.10

    Other action semantics:

    For increase_transport_speed actions:
    - Modify only the target's existing transport speed or speed-derived delay.
    - If the model represents transport as delay = length / speed, a 10% speed increase means delay should be divided by 1.10.
    - Do not change unrelated transport stages.

    For decrease_processing_time actions:
    - Modify only the target's processing_time value.

    For increase_buffer_capacity actions:
    - Modify only the target buffer's simpy.Store capacity value.

    For decrease_power_level actions:
    - Modify only the target's working_power or waiting_power value.

    Python ordering safety:
    - If a helper function already exists, preserve its original position.
    - Never call env.process(helper(...)) before def helper(...) if helper is local inside run_simulation().
    - Never duplicate transfer helper functions.
    - Never duplicate env.process(...) registrations for the same transfer helper.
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
            adapted_code = self._modify_code(original_code, instruction, proposal_record)

        else:
            print(f"Step {index_model} Instructor activated:")
            instructions = self._operator_analyze_instruction(instruction, original_code, proposal_record)
            steps = instructions.get("steps", [instruction])

            current_code = original_code
            for step in steps:
                print("Worker activated:")
                current_code = self._modify_code(current_code, step, proposal_record)

            print("Inspector activated:")
            adapted_code = self._inspector(current_code)

        clean_code = remove_code_wrappers(adapted_code)

        filename = f"adapted_model_step{index_model}.py"
        save_model(clean_code, final_path, filename)
        modelinfo = f"Adapted model version {index_model}"

        return retrieve_KPIs(clean_code, str(modelinfo))

    def _operator_analyze_instruction(
        self,
        instruction,
        original_code,
        proposal_record=None,
        model: str = "gpt-4o",
        response_format={"type": "json_object"},
    ):
        proposal_text = ""
        if proposal_record:
            proposal_text = f"\n\nKG proposal metadata:\n{json.dumps(proposal_record, ensure_ascii=False, indent=2, default=str)}"

        prompt = (
            "You are an operator agent that analyzes a model adaptation instruction. "
            "Your job is to decide whether the instruction contains multiple independent local numeric edits. "
            "If yes, split it into sequential natural-language edit instructions. "
            "Each step must be a short instruction, not code.\n\n"

            "Do not ask the worker to rewrite the model. "
            "Do not ask the worker to change topology, helper functions, queues, process chains, KPI reporting, WIP logic, EnergyTracker, CountingSink, ReliabilityController, demand, FGI, or SinkParts/SinkDefects.\n\n"

            f"{ADAPTER_LOCAL_EDIT_RULES}\n"
            f"{proposal_text}\n\n"

            "Return only valid JSON in this schema:\n"
            "{\"steps\": [\"step 1 instruction\", \"step 2 instruction\"]}\n\n"

            f"Instruction:\n{instruction}\n\n"
            f"Current Python model:\n```python\n{original_code}\n```"
        )

        resp = self.client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            response_format=response_format,
        )

        try:
            return json.loads(resp.choices[0].message.content.strip())
        except Exception:
            return {"steps": [instruction]}

    def _inspector(self, code, model: str = "o3-mini"):
        prompt = (
            "Inspect and repair the adapted Python simulation model. "
            "Return the complete corrected Python code only. Do not include markdown fences or explanations.\n\n"

            f"{ADAPTER_LOCAL_EDIT_RULES}\n\n"

            "Adapter-specific repair checks:\n"
            "- The code must run as a Python script.\n"
            "- Do not change the Required KPI/output contract.\n"
            "- Do not add Ontology Observables reporting.\n"
            "- Preserve demand/FGI numerical settlement semantics.\n"
            "- Preserve SinkParts and SinkDefects CountingSink semantics.\n"
            "- Preserve WIP sampling logic.\n"
            "- Preserve EnergyTracker logic.\n"
            "- Preserve ReliabilityController logic.\n\n"

            "Reliability repair checks:\n"
            "- decrease_down_time must modify only the target mttr_s value.\n"
            "- decrease_down_time must not modify mtbf_s.\n"
            "- decrease_down_time must not modify availability_pct.\n"
            "- decrease_down_time must not recompute mtbf_s.\n"
            "- increase_availability must modify only the target mtbf_s value.\n"
            "- increase_availability must not modify mttr_s.\n"
            "- increase_availability must not modify availability_pct.\n"
            "- increase_availability must not recompute mttr_s.\n"
            "- Do not create ReliabilityController in the adapter if the baseline model did not already contain one.\n\n"

            "Python ordering repair checks:\n"
            "- If env.process(helper(...)) appears before def helper(...) inside run_simulation(), move the helper definition before its first use.\n"
            "- If a local helper function is defined twice, keep one definition and one process registration only.\n"
            "- Do not duplicate transfer_op30_to_B2, transfer_op50_to_B5, or similar transfer helpers.\n"
            "- Do not duplicate env.process(...) calls for the same transfer helper.\n\n"

            "KPI repair checks:\n"
            "- WIP must not be reset to 0.0.\n"
            "- Energy must not be reset to build_energy_observables() with default zero values.\n"
            "- Defects must not be reset to 0.0.\n"
            "- Produced Parts must not be set equal to DeliveredQuantity.\n\n"

            f"Adapted Python model:\n```python\n{code}\n```"
        )

        resp = self.client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
        )
        return resp.choices[0].message.content

    def _modify_code(self, original_code, instruction, proposal_record=None, model: str = "o3-mini"):
        proposal_text = ""
        if proposal_record:
            proposal_text = f"\n\nKG proposal metadata:\n{json.dumps(proposal_record, ensure_ascii=False, indent=2, default=str)}"

        prompt = (
            "You are a code adaptation worker. "
            "Modify the Python simulation model according to the instruction by making the smallest local numeric edit only.\n\n"

            f"{ADAPTER_LOCAL_EDIT_RULES}\n"
            f"{proposal_text}\n\n"

            "Additional execution requirements:\n"
            "- Return the complete Python code only.\n"
            "- Do not include markdown fences.\n"
            "- Do not include explanations.\n"
            "- Preserve all imports, helper functions, run_simulation structure, final output printing, and existing process topology unless the instruction explicitly requires a local numeric parameter change.\n\n"

            "If no executable target-specific parameter exists in the code, leave the code unchanged and add a Python comment near the relevant section explaining that the requested parameter is not represented. "
            "Do not invent new reliability logic inside the adapter.\n\n"

            f"Instruction:\n{instruction}\n\n"
            f"Current Python model:\n```python\n{original_code}\n```"
        )

        resp = self.client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
        )
        return resp.choices[0].message.content
