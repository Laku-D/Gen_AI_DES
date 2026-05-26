"""
optimizer.py — Two-pass KG-grounded constrained optimization

Pass 1 (Reasoning)  : LLM diagnoses bottleneck root causes and proposes
                      target / parameter / action_type freely over all resources.
Pass 2 (Validation) : System validates each proposal against action_space,
                      attaches value_domain, retries with feedback (max 2 rounds).
Pass 3 (Instruction): LLM generates one self-contained instruction per validated proposal.
"""

from __future__ import annotations

import json
import re
from openai import OpenAI
from helpers.runner import run_python_code


class Modeloptimizer:
    def __init__(self, client: OpenAI):
        self.client = client

    def optimize(self, model_code: str, action_space=None):
        print("\nOptimizer activated:")
        print("\nLooking for bottlenecks:")

        bottlenecks      = self._extract_bottlenecks(model_code)
        print(f"\nBottlenecks: {bottlenecks}")

        action_space_obj = self._load_action_space(action_space)

        print("\nReasoning about root causes:")
        proposals = self._reason_about_bottlenecks(
            model_code=model_code,
            bottleneck_lines="\n".join(bottlenecks),
            action_space_obj=action_space_obj,
        )

        print("\nValidating proposals against action space:")
        valid, feedback = self._validate_proposals(proposals, action_space_obj)

        retries = 0
        while len(valid) < 3 and feedback and retries < 2:
            print(f"\nRetrying {len(feedback)} invalid proposal(s) "
                  f"(attempt {retries + 1}):")
            extra = self._revise_proposals(
                model_code=model_code,
                bottleneck_lines="\n".join(bottlenecks),
                feedback=feedback,
                n_needed=3 - len(valid),
                action_space_obj=action_space_obj,
            )
            new_valid, feedback = self._validate_proposals(extra, action_space_obj)
            valid.extend(new_valid)
            retries += 1

        print(f"\nGenerating instructions for {len(valid[:3])} validated proposal(s):")
        suggestions = self._generate_instructions(valid[:3], "\n".join(bottlenecks))
        return self._normalize_output(suggestions)

    # ── Pass 1: Reasoning ─────────────────────────────────────────────────────

    def _reason_about_bottlenecks(
        self,
        model_code: str,
        bottleneck_lines: str,
        action_space_obj: dict,
        model: str = "gpt-4o",
    ) -> list[dict]:
        """
        Nils-inspired: LLM receives the full simulation model code so it can
        read the current topology, buffer capacities, and parameter values
        directly — enabling genuine starvation / blockage diagnosis.
        Action space overview adds the KG-derived constraint layer.
        """
        resource_overview = self._build_resource_overview(
            action_space_obj.get("actions", [])
        )

        prompt = (
            "You are the Optimizer agent in a manufacturing DES simulation system.\n\n"
            "Bottleneck frequency ranking:\n"
            f"{bottleneck_lines}\n\n"
            "Current simulation model:\n"
            f"```python\n{model_code}\n```\n\n"
            "From the following KG-derived available improvements, select exactly 3 "
            "specific implementable actions to improve the system:\n"
            f"{resource_overview}\n\n"
            "Return only valid JSON:\n"
            "{\n"
            '  "proposals": [\n'
            "    {\n"
            '      "target_id":  "...",\n'
            '      "action_type": "...",\n'
            '      "parameter":  "...",\n'
            '      "reasoning":  "brief explanation"\n'
            "    }\n"
            "  ]\n"
            "}"
        )

        resp = self.client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            response_format={"type": "json_object"},
        )
        return json.loads(resp.choices[0].message.content.strip()).get("proposals", [])

    # ── Pass 2: Validation + retry ────────────────────────────────────────────

    def _validate_proposals(
        self,
        proposals: list[dict],
        action_space_obj: dict,
    ) -> tuple[list[dict], list[dict]]:
        """
        Validate each proposal against the action space.
        Returns (valid_with_domains, invalid_with_reasons).
        """
        all_actions  = action_space_obj.get("actions", [])
        valid:   list[dict] = []
        invalid: list[dict] = []
        seen_ids: set[str]  = set()

        for p in proposals:
            matched = self._find_matching_action(p, all_actions)
            if matched and matched["action_id"] not in seen_ids:
                seen_ids.add(matched["action_id"])
                valid.append({
                    **p,
                    "matched_action":         matched,
                    "value_domain":           matched.get("value_domain", {}),
                    "expanded_targets":       matched.get("expanded_targets", []),
                    "implementation_contract": matched.get("implementation_contract", {}),
                })
            else:
                reason = (
                    "Duplicate action already selected."
                    if matched else self._invalid_reason(p, all_actions)
                )
                invalid.append({"proposal": p, "reason": reason})

        return valid, invalid

    def _revise_proposals(
        self,
        model_code: str,
        bottleneck_lines: str,
        feedback: list[dict],
        n_needed: int,
        action_space_obj: dict,
        model: str = "gpt-4o",
    ) -> list[dict]:
        """Ask LLM for n_needed replacement proposals, given reasons for rejection."""
        resource_overview = self._build_resource_overview(
            action_space_obj.get("actions", [])
        )
        feedback_text = "\n".join(
            f"  - ({p['proposal']['target_id']}, "
            f"{p['proposal']['parameter']}): {p['reason']}"
            for p in feedback
        )

        prompt = (
            "You are the Optimizer agent in a manufacturing DES simulation system.\n\n"
            "The following proposal(s) were rejected — do not select them again:\n"
            f"{feedback_text}\n\n"
            "Bottleneck frequency ranking:\n"
            f"{bottleneck_lines}\n\n"
            "Current simulation model:\n"
            f"```python\n{model_code}\n```\n\n"
            f"From the following KG-derived available improvements, select exactly "
            f"{n_needed} replacement action(s) avoiding the rejected ones:\n"
            f"{resource_overview}\n\n"
            "Return only valid JSON:\n"
            "{\n"
            '  "proposals": [\n'
            "    {\n"
            '      "target_id":  "...",\n'
            '      "action_type": "...",\n'
            '      "parameter":  "...",\n'
            '      "reasoning":  "brief explanation"\n'
            "    }\n"
            "  ]\n"
            "}"
        )

        resp = self.client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            response_format={"type": "json_object"},
        )
        return json.loads(resp.choices[0].message.content.strip()).get("proposals", [])

    # ── Pass 3: Instruction generation ───────────────────────────────────────

    def _generate_instructions(
        self,
        validated: list[dict],
        bottleneck_lines: str,
        model: str = "gpt-4o",
    ) -> dict:
        """
        For each validated proposal, LLM generates a self-contained
        natural-language instruction for the Adapter.
        """
        proposals_text = json.dumps(
            [
                {
                    "target_id":              p["target_id"],
                    "action_type":            p["action_type"],
                    "parameter":              p["parameter"],
                    "value_domain":           p["value_domain"],
                    "expanded_targets":       p["expanded_targets"],
                    "reasoning":              p.get("reasoning", ""),
                    "implementation_contract": p.get("implementation_contract") or {},
                }
                for p in validated
            ],
            indent=2,
            ensure_ascii=False,
        )

        prompt = (
            "Generate one self-contained natural-language instruction per proposal below.\n\n"
            "Each instruction must include:\n"
            "- The exact Python variable name(s) from expanded_targets "
            "(never the stage group id alone)\n"
            "- The exact keyword argument and new value (within value_domain bounds)\n"
            "- The current value and the chosen new value\n"
            "- For parallel stages: name every member variable explicitly\n\n"
            "Keyword argument rules:\n"
            "- Default: proc_time_s / availability_pct / mttr_s / working_kw / waiting_kw / capacity\n"
            "- If implementation_contract is present and non-empty:\n"
            "  * Use contract['python_parameter'] as the keyword argument (e.g. transit_s)\n"
            "  * Apply contract['formula'] to compute the new value; "
            "read current_transit_s from the model code (transit_s=... in the Transport instantiation)\n"
            "  * Do NOT use the KG parameter name (e.g. TransportSpeed) as the Python kwarg\n\n"
            "Return only valid JSON:\n"
            '{"selected_actions": [{"action_id": "...", "action_type": "...", '
            '"target": "...", "parameter": "...", "chosen_value": "...", '
            '"generated_instruction": "...", "justification": "..."}]}\n\n'
            f"Validated proposals:\n{proposals_text}\n\n"
            f"Bottleneck context:\n{bottleneck_lines}"
        )

        resp = self.client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            response_format={"type": "json_object"},
        )
        return json.loads(resp.choices[0].message.content.strip())

    # ── Bottleneck extraction ─────────────────────────────────────────────────

    def _extract_bottlenecks(self, model_code: str) -> list[str]:
        output = run_python_code(model_code)
        collecting = False
        result: list[str] = []
        for line in output.splitlines():
            if "=== Bottleneck Frequency over runs ===" in line:
                collecting = True
                continue
            if collecting:
                result.append(line)
        return result

    # ── Action-space helpers ──────────────────────────────────────────────────

    def _load_action_space(self, action_space) -> dict:
        if action_space is None:
            return {}
        if isinstance(action_space, (dict, list)):
            return action_space
        if isinstance(action_space, str):
            try:
                with open(action_space, encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                return {}
        return {}

    def _build_resource_overview(self, all_actions: list[dict]) -> str:
        """Compact target → available actions map shown to the LLM in Pass 1."""
        overview: dict[str, set[str]] = {}
        for a in all_actions:
            t = a.get("target", "")
            overview.setdefault(t, set()).add(
                f"{a['action_type']}({a['parameter']})"
            )
        lines = [
            f"  {t}: {', '.join(sorted(params))}"
            for t, params in sorted(overview.items())
        ]
        return "\n".join(lines)

    def _find_matching_action(
        self, proposal: dict, all_actions: list[dict]
    ) -> dict | None:
        """
        Find an action matching (target_id, action_type, parameter).
        Matches both stage-group targets and individual member IDs.
        """
        target      = proposal.get("target_id", "")
        action_type = proposal.get("action_type", "")
        parameter   = proposal.get("parameter", "")

        for a in all_actions:
            if (a.get("action_type") == action_type
                    and a.get("parameter") == parameter
                    and (a.get("target") == target
                         or target in (a.get("expanded_targets") or []))):
                return a
        return None

    def _invalid_reason(self, proposal: dict, all_actions: list[dict]) -> str:
        """Explain why a proposal could not be matched."""
        target      = proposal.get("target_id", "")
        action_type = proposal.get("action_type", "")
        parameter   = proposal.get("parameter", "")

        all_targets = {a["target"] for a in all_actions}
        all_members = {
            m for a in all_actions for m in (a.get("expanded_targets") or [])
        }

        if target not in all_targets and target not in all_members:
            return (
                f"'{target}' is not a valid target in the action space "
                f"(it may be locked or the id may be incorrect)."
            )

        target_actions = [
            a for a in all_actions
            if a["target"] == target
            or target in (a.get("expanded_targets") or [])
        ]
        available = ", ".join(
            f"{a['action_type']}({a['parameter']})" for a in target_actions
        )
        return (
            f"({action_type}, {parameter}) is not available for '{target}'. "
            f"Available: {available}."
        )

    # ── Output normalisation ──────────────────────────────────────────────────

    def _normalize_output(self, suggestions: dict) -> dict:
        selected     = suggestions.get("selected_actions", [])[:3]
        instructions: list[str]  = []
        normalized:   list[dict] = []

        for item in selected:
            if not isinstance(item, dict):
                continue
            instruction = (item.get("generated_instruction") or "").strip()
            if not instruction:
                continue
            instructions.append(instruction)
            normalized.append(item)

        return {
            "instructions":     instructions,
            "selected_actions": normalized,
        }
