from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional, Tuple

from openai import OpenAI

from helpers.runner import run_python_code


class Modeloptimizer:
    def __init__(self, client: OpenAI):
        self.client = client

    def optimize(
        self,
        model_code: str,
        action_space: Optional[Dict[str, Any]] = None,
        model: str = "gpt-4o",
        top_k: int = 3,
    ) -> Dict[str, Any]:
        print("\nOptimizer activated:")
        print("\nLooking for bottlenecks:")

        bottlenecks = self._extract_bottlenecks(model_code)
        print(f"\nBottlenecks: {bottlenecks}")

        if action_space is not None:
            print("\nSelecting actions from KG-derived action space:")
            return self._select_actions_from_action_space(
                bottlenecks=bottlenecks,
                action_space=action_space,
                model=model,
                top_k=top_k,
            )

        print("\nLooking for solutions:")
        return self._suggest_improvements_legacy(
            model_code=model_code,
            results_bottleneck="\n".join(bottlenecks),
            model=model,
        )

    # ------------------------------------------------------------------
    # Legacy mode: Nils-style free instruction generation.
    # Kept only for backward compatibility when no action_space exists.
    # ------------------------------------------------------------------
    def _suggest_improvements_legacy(
        self,
        model_code: str,
        results_bottleneck: str,
        model: str = "gpt-4o",
        response_format: Dict[str, str] = {"type": "json_object"},
    ) -> Dict[str, Any]:
        prompt = (
            "Please name 3 specific implementable instructions to improve the system. "
            "These should be short and concise statements. "
            "They should be easily implementable with the existing model. "
            f"Here is my Python code:\n\n```python\n{model_code}\n```\n\n"
            f"Here are the results of the bottleneck analysis:\n\n{results_bottleneck}\n"
            "Only answer with the instructions in a json format."
        )

        resp = self.client.chat.completions.create(
            model=model,
            response_format=response_format,
            messages=[{"role": "user", "content": prompt}],
        )

        return json.loads(self._extract_message_text(resp))

    # ------------------------------------------------------------------
    # KG-enhanced mode: select only from compiled action candidates.
    # ------------------------------------------------------------------
    def _select_actions_from_action_space(
        self,
        bottlenecks: List[str],
        action_space: Dict[str, Any],
        model: str,
        top_k: int,
    ) -> Dict[str, Any]:
        candidates = self._normalize_action_space(action_space)
        parsed_bottlenecks = self._parse_bottleneck_lines(bottlenecks)
        prefiltered = self._prefilter_candidates(candidates, parsed_bottlenecks)

        try:
            selected = self._llm_select_candidates(
                bottlenecks=bottlenecks,
                candidates=prefiltered,
                model=model,
                top_k=top_k,
            )
            if selected.get("selected_actions"):
                return selected

        except Exception as exc:
            print(f"Optimizer LLM selection failed, using deterministic fallback. Reason: {exc}")

        return self._fallback_select_candidates(
            candidates=prefiltered,
            top_k=top_k,
        )

    def _normalize_action_space(self, action_space: Dict[str, Any]) -> List[Dict[str, Any]]:
        if not isinstance(action_space, dict):
            raise ValueError("action_space must be a dictionary.")

        actions = action_space.get("actions", [])
        if not isinstance(actions, list):
            raise ValueError("action_space['actions'] must be a list.")

        normalized: List[Dict[str, Any]] = []

        for action in actions:
            if not isinstance(action, dict):
                continue

            action_id = action.get("action_id")
            action_type = action.get("action_type")
            target = action.get("target")

            if not action_id or not action_type or not target:
                continue

            normalized.append(action)

        if not normalized:
            raise ValueError("No valid actions found in action_space.")

        return normalized

    def _parse_bottleneck_lines(self, bottlenecks: List[str]) -> List[Tuple[str, int]]:
        parsed: List[Tuple[str, int]] = []

        for line in bottlenecks:
            text = line.strip()
            if not text:
                continue

            match = re.match(r"^([A-Za-z0-9_]+)\s*:\s*(\d+)\s+times?$", text)
            if match:
                parsed.append((match.group(1), int(match.group(2))))
                continue

            fallback_match = re.search(r"\b([A-Za-z][A-Za-z0-9_]*)\b", text)
            if fallback_match:
                parsed.append((fallback_match.group(1), 1))

        parsed.sort(key=lambda item: item[1], reverse=True)
        return parsed

    def _prefilter_candidates(
        self,
        candidates: List[Dict[str, Any]],
        parsed_bottlenecks: List[Tuple[str, int]],
    ) -> List[Dict[str, Any]]:
        if not parsed_bottlenecks:
            return self._dedupe_by_action_id(candidates[:20])

        bottleneck_targets = {target for target, _ in parsed_bottlenecks}
        bottleneck_rank = {
            target: score
            for target, score in parsed_bottlenecks
        }

        scored: List[Tuple[int, Dict[str, Any]]] = []

        for action in candidates:
            score = 0

            target = str(action.get("target", ""))
            expanded_targets = set(action.get("expanded_targets", []) or [])

            if target in bottleneck_targets:
                score += 1000 + bottleneck_rank.get(target, 0)

            overlap = expanded_targets.intersection(bottleneck_targets)
            if overlap:
                score += 900 + sum(bottleneck_rank.get(item, 0) for item in overlap)

            # Optional compiler-provided priority. This keeps scoring generic:
            # the optimizer does not know action semantics; it only consumes metadata.
            priority = action.get("priority_score")
            if isinstance(priority, (int, float)):
                score += int(priority)

            scored.append((score, action))

        scored.sort(key=lambda item: item[0], reverse=True)

        top_actions = [item[1] for item in scored[:20]]
        return self._dedupe_by_action_id(top_actions)

    def _dedupe_by_action_id(self, actions: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        deduped: List[Dict[str, Any]] = []
        seen = set()

        for action in actions:
            action_id = action.get("action_id")
            if not action_id:
                continue

            if action_id in seen:
                continue

            seen.add(action_id)
            deduped.append(action)

        return deduped

    def _llm_select_candidates(
        self,
        bottlenecks: List[str],
        candidates: List[Dict[str, Any]],
        model: str,
        top_k: int,
    ) -> Dict[str, Any]:
        compact_candidates = [
            self._compact_candidate(candidate)
            for candidate in candidates
        ]

        prompt = (
            "You are selecting improvement actions for a manufacturing simulation.\n"
            "Choose only from the provided candidate actions.\n"
            "Do not invent new actions, targets, parameters, values, or constraints.\n"
            "Use the bottleneck summary to prioritize candidates.\n"
            "All action meanings, value limits, and constraints are already contained in the candidate action records.\n\n"
            f"Bottleneck summary:\n{chr(10).join(bottlenecks)}\n\n"
            f"Candidate actions:\n{json.dumps(compact_candidates, ensure_ascii=False, indent=2)}\n\n"
            f"Select up to {top_k} actions.\n"
            "Return only valid JSON with this structure:\n"
            "{\n"
            '  "selected_actions": [\n'
            "    {\n"
            '      "action_id": "...",\n'
            '      "chosen_value": null,\n'
            '      "justification": "...",\n'
            '      "generated_instruction": "..."\n'
            "    }\n"
            "  ],\n"
            '  "instructions": ["..."]\n'
            "}\n"
        )

        resp = self.client.chat.completions.create(
            model=model,
            response_format={"type": "json_object"},
            messages=[{"role": "user", "content": prompt}],
        )

        data = json.loads(self._extract_message_text(resp))
        selected_actions = data.get("selected_actions", [])

        if not isinstance(selected_actions, list):
            raise ValueError("selected_actions must be a list.")

        candidate_map = {
            str(candidate["action_id"]): candidate
            for candidate in candidates
        }

        final_selected: List[Dict[str, Any]] = []
        final_instructions: List[str] = []

        for item in selected_actions[:top_k]:
            if not isinstance(item, dict):
                continue

            action_id = str(item.get("action_id", "")).strip()
            if not action_id or action_id not in candidate_map:
                continue

            base_action = candidate_map[action_id]
            chosen_value = item.get("chosen_value", None)

            if chosen_value is None:
                chosen_value = self._default_value_from_domain(
                    base_action.get("value_domain", {})
                )

            generated_instruction = str(item.get("generated_instruction", "")).strip()
            if not generated_instruction:
                generated_instruction = self._generic_instruction(base_action, chosen_value)

            merged = dict(base_action)
            merged["chosen_value"] = chosen_value
            merged["justification"] = str(item.get("justification", "")).strip()
            merged["generated_instruction"] = generated_instruction

            final_selected.append(merged)
            final_instructions.append(generated_instruction)

        if not final_selected:
            raise ValueError("LLM did not return any valid selected action.")

        return {
            "selected_actions": final_selected,
            "instructions": final_instructions,
        }

    def _compact_candidate(self, action: Dict[str, Any]) -> Dict[str, Any]:
        compact = {
            "action_id": action.get("action_id"),
            "action_type": action.get("action_type"),
            "target": action.get("target"),
            "target_type": action.get("target_type"),
            "parameter": action.get("parameter"),
            "value_domain": action.get("value_domain", {}),
            "expanded_targets": action.get("expanded_targets", []),
            "hard_constraints": action.get("hard_constraints", []),
            "repair_hints": action.get("repair_hints", []),
        }

        optional_keys = [
            "description",
            "objective_hints",
            "priority_score",
            "compiler_support",
        ]

        for key in optional_keys:
            if key in action:
                compact[key] = action[key]

        return compact

    def _fallback_select_candidates(
        self,
        candidates: List[Dict[str, Any]],
        top_k: int,
    ) -> Dict[str, Any]:
        selected: List[Dict[str, Any]] = []
        instructions: List[str] = []

        for action in candidates[:top_k]:
            chosen_value = self._default_value_from_domain(
                action.get("value_domain", {})
            )

            generated_instruction = self._generic_instruction(action, chosen_value)

            merged = dict(action)
            merged["chosen_value"] = chosen_value
            merged["justification"] = "Selected by deterministic fallback from the KG-derived action space."
            merged["generated_instruction"] = generated_instruction

            selected.append(merged)
            instructions.append(generated_instruction)

        return {
            "selected_actions": selected,
            "instructions": instructions,
        }

    def _default_value_from_domain(self, value_domain: Dict[str, Any]) -> Any:
        if not isinstance(value_domain, dict):
            return None

        suggested = value_domain.get("suggested_values")
        if isinstance(suggested, list) and suggested:
            return suggested[len(suggested) // 2]

        if value_domain.get("type") == "integer_range":
            vmin = value_domain.get("min")
            vmax = value_domain.get("max")
            if isinstance(vmin, int) and isinstance(vmax, int):
                return (vmin + vmax) // 2

        if value_domain.get("type") == "float_range":
            vmin = value_domain.get("min")
            vmax = value_domain.get("max")
            if isinstance(vmin, (int, float)) and isinstance(vmax, (int, float)):
                return (float(vmin) + float(vmax)) / 2.0

        return None

    def _generic_instruction(self, action: Dict[str, Any], chosen_value: Any = None) -> str:
        action_id = action.get("action_id", "")
        action_type = action.get("action_type", "")
        target = action.get("target", "")
        parameter = action.get("parameter", "")

        if chosen_value is None:
            return (
                f"Apply action '{action_id}' of type '{action_type}' "
                f"to target '{target}' for parameter '{parameter}'."
            )

        return (
            f"Apply action '{action_id}' of type '{action_type}' "
            f"to target '{target}' for parameter '{parameter}' "
            f"with chosen_value={chosen_value}."
        )

    def _extract_message_text(self, resp: Any) -> str:
        message = resp.choices[0].message
        raw_content = message.content

        if isinstance(raw_content, str):
            text = raw_content.strip()

        elif isinstance(raw_content, list):
            parts = []

            for item in raw_content:
                if isinstance(item, dict):
                    piece = item.get("text") or item.get("content") or ""
                else:
                    piece = getattr(item, "text", None) or getattr(item, "content", None) or ""

                if piece:
                    parts.append(piece)

            text = "".join(parts).strip()

        else:
            raise ValueError(
                "Optimizer returned unsupported message content. "
                f"finish_reason={resp.choices[0].finish_reason}, message={message}"
            )

        if not text:
            raise ValueError(
                "Optimizer returned blank content. "
                f"finish_reason={resp.choices[0].finish_reason}, message={message}"
            )

        return text

    def _extract_bottlenecks(self, model_code: str) -> List[str]:
        output = run_python_code(model_code)
        lines = output.splitlines()

        bottlenecks: List[str] = []
        start_collecting = False

        for line in lines:
            if start_collecting:
                bottlenecks.append(line)

            if "=== Bottleneck Frequency over runs ===" in line:
                start_collecting = True
                continue

        return bottlenecks