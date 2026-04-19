import re
from typing import Dict, List, Optional


class OutputGate:
    """
    Gate 3 / Output Gate (static, non-blocking v1)

    Responsibility boundary:
    - Validate whether simulation outputs are structurally complete and numerically sane
    - Optionally compare adapted KPIs against baseline KPIs
    - Do NOT require KG
    - Do NOT block the pipeline in v1
    """

    def __init__(
        self,
        require_energy_metric: bool = False,
        min_throughput_ratio: float = 0.5,
        max_wip_ratio: float = 2.0,
        max_energy_ratio: float = 1.2
    ) -> None:
        self.require_energy_metric = require_energy_metric
        self.min_throughput_ratio = min_throughput_ratio
        self.max_wip_ratio = max_wip_ratio
        self.max_energy_ratio = max_energy_ratio

    def _extract_metric(self, kpi_block: List[str], metric_name: str) -> Optional[float]:
        pattern = re.compile(rf"^{re.escape(metric_name)}\s*=\s*([-+]?\d*\.?\d+)", re.IGNORECASE)
        for line in kpi_block:
            m = pattern.search(line.strip())
            if m:
                return float(m.group(1))
        return None

    def validate(self, baseline_kpis: List[str], adapted_kpis: List[str]) -> Dict[str, object]:
        violations = []

        required_metrics = ["Throughput", "WIP"]
        if self.require_energy_metric:
            required_metrics.append("Mean Energy Consumption per Part")

        baseline = {}
        adapted = {}

        # 1) Required KPI presence
        for metric in required_metrics:
            baseline_val = self._extract_metric(baseline_kpis, metric)
            adapted_val = self._extract_metric(adapted_kpis, metric)

            baseline[metric] = baseline_val
            adapted[metric] = adapted_val

            if baseline_val is None:
                violations.append({
                    "gate": "Gate3",
                    "rule_id": "MISSING_BASELINE_METRIC",
                    "message": f"Baseline KPI '{metric}' not found."
                })

            if adapted_val is None:
                violations.append({
                    "gate": "Gate3",
                    "rule_id": "MISSING_ADAPTED_METRIC",
                    "message": f"Adapted KPI '{metric}' not found."
                })

        # 2) Basic numeric sanity
        for metric_name, value in adapted.items():
            if value is None:
                continue
            if value < 0:
                violations.append({
                    "gate": "Gate3",
                    "rule_id": "NEGATIVE_METRIC",
                    "message": f"Adapted KPI '{metric_name}' is negative: {value}"
                })

        throughput = adapted.get("Throughput")
        wip = adapted.get("WIP")
        energy = adapted.get("Mean Energy Consumption per Part")

        if throughput is not None and throughput <= 0:
            violations.append({
                "gate": "Gate3",
                "rule_id": "NON_POSITIVE_THROUGHPUT",
                "message": f"Adapted throughput is non-positive: {throughput}"
            })

        if wip is not None and wip < 0:
            violations.append({
                "gate": "Gate3",
                "rule_id": "NEGATIVE_WIP",
                "message": f"Adapted WIP is negative: {wip}"
            })

        # 3) Static comparison against baseline
        b_throughput = baseline.get("Throughput")
        b_wip = baseline.get("WIP")
        b_energy = baseline.get("Mean Energy Consumption per Part")

        if b_throughput is not None and throughput is not None and b_throughput > 0:
            if throughput < self.min_throughput_ratio * b_throughput:
                violations.append({
                    "gate": "Gate3",
                    "rule_id": "THROUGHPUT_COLLAPSE",
                    "message": (
                        f"Adapted throughput {throughput} is below "
                        f"{self.min_throughput_ratio:.2f}x baseline throughput {b_throughput}."
                    )
                })

        if b_wip is not None and wip is not None and b_wip >= 0:
            baseline_ref = max(b_wip, 1.0)
            if wip > self.max_wip_ratio * baseline_ref:
                violations.append({
                    "gate": "Gate3",
                    "rule_id": "WIP_BLOWUP",
                    "message": (
                        f"Adapted WIP {wip} exceeds "
                        f"{self.max_wip_ratio:.2f}x baseline WIP {b_wip}."
                    )
                })

        if self.require_energy_metric and b_energy is not None and energy is not None and b_energy > 0:
            if energy > self.max_energy_ratio * b_energy:
                violations.append({
                    "gate": "Gate3",
                    "rule_id": "ENERGY_REGRESSION",
                    "message": (
                        f"Adapted energy per part {energy} exceeds "
                        f"{self.max_energy_ratio:.2f}x baseline energy {b_energy}."
                    )
                })

        conforms = len(violations) == 0

        return {
            "gate": "Gate3",
            "conforms": conforms,
            "baseline_metrics": baseline,
            "adapted_metrics": adapted,
            "violations": violations
        }