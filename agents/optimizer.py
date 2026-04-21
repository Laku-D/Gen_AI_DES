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

        # 新模式：从 KG-derived action space 中选动作
        if action_space is not None:
            print("\nSelecting actions from KG-derived action space:")
            suggestions = self._select_actions_from_action_space(
                model_code=model_code,
                bottlenecks=bottlenecks,
                action_space=action_space,
                model=model,
                top_k=top_k,
            )
            return suggestions

        # 旧模式回退：仍允许自由生成，保证兼容旧 main.py
        print("\nLooking for solutions:")
        suggestions = self._suggest_improvements_legacy(
            model_code=model_code,
            results_bottleneck="\n".join(bottlenecks),
            model=model,
        )
        return suggestions

    # ------------------------------------------------------------------
    # Legacy mode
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
            "These should be short and concise statements, e.g. Increase the buffer size of X to 40. "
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

        operator_output = self._extract_message_text(resp)
        instructions_json = json.loads(operator_output)
        return instructions_json

    # ------------------------------------------------------------------
    # New mode: select from action space
    # ------------------------------------------------------------------
    def _select_actions_from_action_space(
        self,
        model_code: str,
        bottlenecks: List[str],
        action_space: Dict[str, Any],
        model: str,
        top_k: int,
    ) -> Dict[str, Any]:
        candidates = self._normalize_action_space(action_space)
        parsed_bottlenecks = self._parse_bottleneck_lines(bottlenecks)

        # 1) 先做 deterministic 预筛选，缩小给 LLM 的候选集
        prefiltered = self._prefilter_candidates(candidates, parsed_bottlenecks)

        # 2) 再交给 LLM 在合法候选集内做选择
        try:
            selected = self._llm_select_candidates(
                model_code=model_code,
                bottlenecks=bottlenecks,
                candidates=prefiltered,
                model=model,
                top_k=top_k,
            )
            if selected.get("selected_actions"):
                return selected
        except Exception as exc:
            print(f"Optimizer LLM selection failed, using deterministic fallback. Reason: {exc}")

        # 3) LLM 失败就回退到 deterministic fallback
        return self._fallback_select_candidates(
            candidates=prefiltered,
            parsed_bottlenecks=parsed_bottlenecks,
            top_k=top_k,
        )

    def _normalize_action_space(self, action_space: Dict[str, Any]) -> List[Dict[str, Any]]:
        if not isinstance(action_space, dict):
            raise ValueError("action_space must be a dictionary.")

        actions = action_space.get("actions", [])
        if not isinstance(actions, list):
            raise ValueError("action_space['actions'] must be a list.")

        normalized: List[Dict[str, Any]] = []
        for item in actions:
            if not isinstance(item, dict):
                continue
            if "action_id" not in item or "target" not in item or "action_type" not in item:
                continue
            normalized.append(item)

        if not normalized:
            raise ValueError("No valid actions found in action_space.")

        return normalized

    def _parse_bottleneck_lines(self, bottlenecks: List[str]) -> List[Tuple[str, int]]:
        """
        Parse lines such as:
        - 'OP70_1: 20 times'
        - 'OP20: 3 times'
        Return ranked tuples: [(target, score), ...]
        """
        parsed: List[Tuple[str, int]] = []

        for line in bottlenecks:
            text = line.strip()
            if not text:
                continue

            m = re.match(r"^([A-Za-z0-9_]+)\s*:\s*(\d+)\s+times?$", text)
            if m:
                parsed.append((m.group(1), int(m.group(2))))
                continue

            # 兜底：只抓对象名
            m2 = re.search(r"\b([A-Za-z]+[A-Za-z0-9_]+)\b", text)
            if m2:
                parsed.append((m2.group(1), 1))

        parsed.sort(key=lambda x: x[1], reverse=True)
        return parsed

    def _prefilter_candidates(
        self,
        candidates: List[Dict[str, Any]],
        parsed_bottlenecks: List[Tuple[str, int]],
    ) -> List[Dict[str, Any]]:
        if not parsed_bottlenecks:
            return candidates[:20]

        bottleneck_targets = [name for name, _ in parsed_bottlenecks]
        bottleneck_set = set(bottleneck_targets)

        scored: List[Tuple[int, Dict[str, Any]]] = []

        for action in candidates:
            score = 0
            target = action.get("target", "")
            expanded_targets = set(action.get("expanded_targets", []) or [])
            action_type = action.get("action_type", "")
            parameter = action.get("parameter", "")

            if target in bottleneck_set:
                score += 100

            intersection = expanded_targets.intersection(bottleneck_set)
            if intersection:
                score += 90 + 5 * len(intersection)

            if action_type in {
                "increase_availability",
                "decrease_processing_time",
                "decrease_down_time",
                "increase_transport_speed",
                "add_parallel_operation",
            }:
                score += 20

            if action_type == "decrease_power_level":
                score += 10

            if action_type == "increase_buffer_capacity":
                score += 5

            if parameter in {"availability", "process_time", "mttr", "speed", "number_of_parallel_units"}:
                score += 5

            scored.append((score, action))

        scored.sort(key=lambda x: x[0], reverse=True)

        # 控制给 LLM 的候选规模，避免 prompt 过长
        top_actions = [item[1] for item in scored[:18]]

        # 至少保证去重后保留多样性
        deduped: List[Dict[str, Any]] = []
        seen_ids = set()
        for action in top_actions:
            action_id = action.get("action_id")
            if action_id in seen_ids:
                continue
            seen_ids.add(action_id)
            deduped.append(action)

        return deduped

    def _llm_select_candidates(
        self,
        model_code: str,
        bottlenecks: List[str],
        candidates: List[Dict[str, Any]],
        model: str,
        top_k: int,
    ) -> Dict[str, Any]:
        compact_candidates = []
        for c in candidates:
            compact_candidates.append(
                {
                    "action_id": c["action_id"],
                    "action_type": c["action_type"],
                    "target": c["target"],
                    "parameter": c["parameter"],
                    "target_type": c.get("target_type", ""),
                    "expanded_targets": c.get("expanded_targets", []),
                    "value_domain": c.get("value_domain", {}),
                    "hard_constraints": c.get("hard_constraints", []),
                    "repair_hints": c.get("repair_hints", []),
                }
            )

        prompt = (
            "You are selecting optimization actions for a manufacturing simulation.\n"
            "You must ONLY choose from the provided candidate actions.\n"
            "Do not invent new targets, parameters, or action types.\n"
            "Prefer actions that directly address the reported bottlenecks.\n"
            "Respect stage-level semantics and source-of-truth locks.\n\n"
            f"Top bottleneck summary:\n{chr(10).join(bottlenecks)}\n\n"
            f"Candidate actions:\n{json.dumps(compact_candidates, ensure_ascii=False, indent=2)}\n\n"
            f"Select up to {top_k} actions.\n"
            "Return JSON with this structure:\n"
            "{\n"
            '  "selected_actions": [\n'
            "    {\n"
            '      "action_id": "...",\n'
            '      "justification": "...",\n'
            '      "chosen_value": <optional>,\n'
            '      "generated_instruction": "..."\n'
            "    }\n"
            "  ],\n"
            '  "instructions": ["...", "..."]\n'
            "}\n"
            "If chosen_value is omitted, generated_instruction must still be specific and implementable."
        )

        resp = self.client.chat.completions.create(
            model=model,
            response_format={"type": "json_object"},
            messages=[{"role": "user", "content": prompt}],
        )

        raw_text = self._extract_message_text(resp)
        data = json.loads(raw_text)

        selected_actions = data.get("selected_actions", [])
        if not isinstance(selected_actions, list):
            raise ValueError("selected_actions is not a list.")

        # 对齐回原始 candidates，并做最小校验
        candidate_map = {c["action_id"]: c for c in candidates}
        final_selected: List[Dict[str, Any]] = []
        final_instructions: List[str] = []

        for item in selected_actions[:top_k]:
            if not isinstance(item, dict):
                continue

            action_id = str(item.get("action_id", "")).strip()
            if not action_id or action_id not in candidate_map:
                continue

            base = candidate_map[action_id]
            chosen_value = item.get("chosen_value", None)
            justification = str(item.get("justification", "")).strip()
            generated_instruction = str(item.get("generated_instruction", "")).strip()

            if not generated_instruction:
                generated_instruction = self._render_instruction(base, chosen_value)

            merged = dict(base)
            merged["chosen_value"] = chosen_value
            merged["justification"] = justification
            merged["generated_instruction"] = generated_instruction

            final_selected.append(merged)
            final_instructions.append(generated_instruction)

        if not final_selected:
            raise ValueError("LLM did not return any valid selected action.")

        return {
            "selected_actions": final_selected,
            "instructions": final_instructions,
        }

    def _fallback_select_candidates(
        self,
        candidates: List[Dict[str, Any]],
        parsed_bottlenecks: List[Tuple[str, int]],
        top_k: int,
    ) -> Dict[str, Any]:
        selected: List[Dict[str, Any]] = []
        instructions: List[str] = []

        for action in candidates[:top_k]:
            chosen_value = self._default_value_from_domain(action.get("value_domain", {}))
            generated_instruction = self._render_instruction(action, chosen_value)

            merged = dict(action)
            merged["chosen_value"] = chosen_value
            merged["justification"] = "Selected by deterministic fallback based on bottleneck-aware candidate prefiltering."
            merged["generated_instruction"] = generated_instruction

            selected.append(merged)
            instructions.append(generated_instruction)

        return {
            "selected_actions": selected,
            "instructions": instructions,
        }

    # ------------------------------------------------------------------
    # Rendering helpers
    # ------------------------------------------------------------------
    def _default_value_from_domain(self, value_domain: Dict[str, Any]) -> Any:
        suggested = value_domain.get("suggested_values", [])
        if isinstance(suggested, list) and suggested:
            # 取中间值，避免总是用最大边界
            return suggested[len(suggested) // 2]

        if value_domain.get("type") == "integer_range":
            vmin = value_domain.get("min")
            vmax = value_domain.get("max")
            if isinstance(vmin, int) and isinstance(vmax, int):
                return (vmin + vmax) // 2

        return None

    def _render_instruction(self, action: Dict[str, Any], chosen_value: Any = None) -> str:
        action_type = action.get("action_type", "")
        target = action.get("target", "")
        parameter = action.get("parameter", "")
        domain = action.get("value_domain", {})

        if chosen_value is None:
            chosen_value = self._default_value_from_domain(domain)

        if action_type == "increase_availability":
            pct = self._format_percent(chosen_value)
            return f"Increase the availability of {target} by {pct}."

        if action_type == "decrease_processing_time":
            pct = self._format_percent(chosen_value)
            return f"Decrease the process time of {target} by {pct}."

        if action_type == "increase_transport_speed":
            pct = self._format_percent(chosen_value)
            return f"Increase the transport speed of {target} by {pct}."

        if action_type == "decrease_setup_time":
            pct = self._format_percent(chosen_value)
            return f"Decrease the setup time of {target} by {pct}."

        if action_type == "decrease_down_time":
            pct = self._format_percent(chosen_value)
            return f"Decrease the down time of {target} by {pct}."

        if action_type == "decrease_power_level":
            pct = self._format_percent(chosen_value)
            return f"Decrease {parameter} of {target} by {pct}."

        if action_type == "increase_buffer_capacity":
            if chosen_value is not None:
                return f"Increase the capacity of {target} to {chosen_value}."
            return f"Increase the capacity of {target}."

        if action_type == "add_parallel_operation":
            if chosen_value is not None:
                return f"Increase the number of parallel units of {target} to {chosen_value}."
            return f"Add one parallel operation to {target}."

        if action_type == "washer_sub_batch_release":
            return (
                f"Apply a washer sub-batch release policy at {target} by tuning "
                f"buffer capacity, reorder point, and sub-batch size."
            )

        return f"Apply action {action_type} on {target} for parameter {parameter}."

    def _format_percent(self, value: Any) -> str:
        try:
            if value is None:
                return "the allowed percentage"
            number = float(value) * 100.0
            return f"{number:.1f}%"
        except Exception:
            return "the allowed percentage"

    # ------------------------------------------------------------------
    # Shared utilities
    # ------------------------------------------------------------------
    def _extract_message_text(self, resp: Any) -> str:
        msg = resp.choices[0].message
        raw_content = msg.content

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
                f"Optimizer returned empty content. "
                f"finish_reason={resp.choices[0].finish_reason}, "
                f"message={msg}"
            )

        if not text:
            raise ValueError(
                f"Optimizer returned blank content. "
                f"finish_reason={resp.choices[0].finish_reason}, "
                f"message={msg}"
            )

        return text

    def _extract_bottlenecks(self, model_code: str) -> List[str]:
        output_bottleneck = run_python_code(model_code)
        all_output = output_bottleneck.splitlines()
        start_collecting = False
        filtered_output = []

        for line in all_output:
            if start_collecting:
                filtered_output.append(line)
            if "=== Bottleneck Frequency over runs ===" in line:
                start_collecting = True
                continue

        return filtered_output