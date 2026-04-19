import re
from typing import Any, Dict, List


class ProposalGate:
    """
    Gate 1 / Proposal Gate (v1)

    Responsibility boundary:
    - Validate whether a proposal is acceptable at the semantic/constraint level
    - Do NOT validate adapted code
    - Do NOT validate runtime outputs
    """

    def __init__(
        self,
        constraints: Dict[str, Any],
        known_equipment: List[str] | None = None,
        known_supporting_objects: List[str] | None = None
    ) -> None:
        self.constraints = constraints
        self.known_equipment = (
            known_equipment
            if known_equipment is not None
            else constraints.get("known_equipment", [])
        )
        self.known_supporting_objects = (
            known_supporting_objects
            if known_supporting_objects is not None
            else constraints.get("known_supporting_objects", [])
        )

    def _extract_numbers(self, text: str) -> List[float]:
        return [float(x) for x in re.findall(r"[-+]?\d*\.\d+|[-+]?\d+", text)]

    def _mentions_known_target(self, text: str) -> bool:
        for obj in self.known_equipment + self.known_supporting_objects:
            if obj in text:
                return True
        return False

    def validate_step_list(self, step_list: List[str]) -> Dict[str, Any]:
        accepted = []
        rejected = []
        violations = []

        rules = self.constraints.get("parameter_rules", {})
        max_capacity = rules.get("max_buffer_capacity", None)
        min_process_time = rules.get("min_process_time_s", 0.0)
        min_power = rules.get("min_power_kw", 0.0)

        fixed_equipment = set(self.constraints.get("fixed_equipment", []))
        fixed_supporting_objects = set(self.constraints.get("fixed_supporting_objects", []))

        for step in step_list:
            step_violations = []
            lower = step.lower()
            nums = self._extract_numbers(step)

            # 1) proposal must map to a known equipment or supporting object
            if not self._mentions_known_target(step):
                step_violations.append({
                    "gate": "Gate1",
                    "rule_id": "UNKNOWN_TARGET",
                    "message": f"Cannot map proposal to known equipment/supporting object: {step}"
                })

            # 2) fixed object protection
            for obj in fixed_equipment.union(fixed_supporting_objects):
                if obj in step:
                    step_violations.append({
                        "gate": "Gate1",
                        "rule_id": "FIXED_TARGET_MODIFICATION",
                        "message": f"Proposal attempts to modify fixed target '{obj}': {step}"
                    })

            # 3) buffer/capacity upper bound
            if ("capacity" in lower or "buffer" in lower) and nums and max_capacity is not None:
                if max(nums) > max_capacity:
                    step_violations.append({
                        "gate": "Gate1",
                        "rule_id": "BUFFER_CAPACITY_EXCEEDED",
                        "message": f"Proposal exceeds max capacity {max_capacity}: {step}"
                    })

            # 4) process time lower bound
            if ("process_time" in lower or "process time" in lower) and nums:
                if nums[-1] <= min_process_time:
                    step_violations.append({
                        "gate": "Gate1",
                        "rule_id": "INVALID_PROCESS_TIME",
                        "message": f"Proposal process time <= {min_process_time}: {step}"
                    })

            # 5) power lower bound
            if "power" in lower and nums:
                if nums[-1] < min_power:
                    step_violations.append({
                        "gate": "Gate1",
                        "rule_id": "INVALID_POWER",
                        "message": f"Proposal power < {min_power}: {step}"
                    })

            if step_violations:
                rejected.append(step)
                violations.extend(step_violations)
            else:
                accepted.append(step)

        conforms = len(rejected) == 0

        return {
            "gate": "Gate1",
            "conforms": conforms,
            "accepted": accepted,
            "rejected": rejected,
            "violations": violations
        }