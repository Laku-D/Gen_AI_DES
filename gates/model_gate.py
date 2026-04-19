import re
from typing import Dict, List


class ModelGate:
    """
    Gate 2 / Model Gate (static, non-blocking v1)

    Responsibility boundary:
    - Validate whether an accepted proposal has been reflected in adapted code
    - Do NOT validate runtime KPI behavior
    - Do NOT require object inventory
    """

    def __init__(
        self,
        known_equipment: List[str],
        known_supporting_objects: List[str],
        require_energy_markers: bool = False
    ) -> None:
        self.known_equipment = known_equipment
        self.known_supporting_objects = known_supporting_objects
        self.require_energy_markers = require_energy_markers

    def _extract_numbers(self, text: str) -> List[float]:
        return [float(x) for x in re.findall(r"[-+]?\d*\.\d+|[-+]?\d+", text)]

    def _extract_targets(self, proposal_text: str) -> List[str]:
        targets = []
        for obj in self.known_equipment + self.known_supporting_objects:
            if obj in proposal_text:
                targets.append(obj)
        return targets

    def _number_appears_in_code(self, model_code: str, value: float) -> bool:
        candidates = {
            str(value),
            f"{value:.1f}",
            f"{value:.2f}",
            f"{value:.3f}",
        }
        if float(value).is_integer():
            candidates.add(str(int(value)))
        return any(c in model_code for c in candidates)

    def validate(self, model_code: str, proposal_text: str) -> Dict[str, object]:
        violations = []

        lower = proposal_text.lower()
        targets = self._extract_targets(proposal_text)
        nums = self._extract_numbers(proposal_text)

        if not targets:
            violations.append({
                "gate": "Gate2",
                "rule_id": "NO_TARGET_MAPPING",
                "message": f"Could not map proposal to a known target: {proposal_text}"
            })

        for t in targets:
            if t not in model_code:
                violations.append({
                    "gate": "Gate2",
                    "rule_id": "TARGET_NOT_IN_CODE",
                    "message": f"Target '{t}' from proposal not found in adapted model code."
                })

        if ("process_time" in lower or "process time" in lower) and "process_time" not in model_code:
            violations.append({
                "gate": "Gate2",
                "rule_id": "PROCESS_TIME_KEYWORD_MISSING",
                "message": "Proposal refers to process_time, but 'process_time' was not found in adapted code."
            })

        if ("capacity" in lower or "buffer" in lower) and "capacity" not in model_code:
            violations.append({
                "gate": "Gate2",
                "rule_id": "CAPACITY_KEYWORD_MISSING",
                "message": "Proposal refers to capacity/buffer, but 'capacity' was not found in adapted code."
            })

        if "power" in lower and "power" not in model_code:
            violations.append({
                "gate": "Gate2",
                "rule_id": "POWER_KEYWORD_MISSING",
                "message": "Proposal refers to power, but 'power' was not found in adapted code."
            })

        if nums:
            if not any(self._number_appears_in_code(model_code, n) for n in nums):
                violations.append({
                    "gate": "Gate2",
                    "rule_id": "NUMERIC_TRACE_MISSING",
                    "message": f"No numeric value from proposal could be found in adapted code: {proposal_text}"
                })

        if self.require_energy_markers:
            required_markers = [
                "machine_energy",
                "working_energy_consumption",
                "waiting_energy_consumption"
            ]
            for marker in required_markers:
                if marker not in model_code:
                    violations.append({
                        "gate": "Gate2",
                        "rule_id": "MISSING_ENERGY_MARKER",
                        "message": f"Required energy-model marker '{marker}' not found in adapted code."
                    })

        conforms = len(violations) == 0

        return {
            "gate": "Gate2",
            "conforms": conforms,
            "proposal_text": proposal_text,
            "targets": targets,
            "violations": violations
        }