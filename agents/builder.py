
from __future__ import annotations

import re
from openai import OpenAI


# ── 工具函数 ──────────────────────────────────────────────────────────────────

def _strip_fences(text: str) -> str:

    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-z]*\n?", "", text)
        text = re.sub(r"\n?```$",       "", text)
    return text.strip()


def _inject_constants(blueprint_code: str, runtime_config: dict) -> str:

    sim_time = int(runtime_config.get("simulation_time_s", 0))
    warm_up  = int(runtime_config.get("warm_up_time_s",   0))
    runs     = int(runtime_config.get("replications",     1))

    code = re.sub(r"^SIM_TIME\s*=\s*\S+", f"SIM_TIME = {sim_time}", blueprint_code, flags=re.MULTILINE)
    code = re.sub(r"^WARM_UP\s*=\s*\S+",  f"WARM_UP  = {warm_up}",  code,           flags=re.MULTILINE)
    code = re.sub(r"^RUNS\s*=\s*\S+",     f"RUNS     = {runs}",     code,           flags=re.MULTILINE)
    return code


# ── ModelBuilder ──────────────────────────────────────────────────────────────

class ModelBuilder:

    def __init__(self, client: OpenAI):
        self.client = client

    def build(
        self,
        blueprint_code: str,
        ir_markdown: str,
        runtime_config: dict | None = None,
        model: str = "o3-mini",
    ) -> str:
        """
        1. 确定性注入常量（SIM_TIME / WARM_UP / RUNS）
        2. Builder：LLM adapt run_simulation
        3. Inspector：LLM 验证并修复
        4. 返回完整 Python 文件
        """
        if runtime_config:
            blueprint_code = _inject_constants(blueprint_code, runtime_config)

        print("\nBuilder activated:")
        code = self._builder(blueprint_code, ir_markdown, model)

        print("\nInspector activated:")
        code = self._inspector(code, ir_markdown, model)

        return code

    # ── private ──────────────────────────────────────────────────────────────

    def _builder(self, blueprint_code: str, ir_markdown: str, model: str) -> str:
        prompt = (
            "Please adapt the run_simulation function in the Python code below "
            "to represent the production line described in the intermediate representation.\n\n"
            "Rules:\n"
            "1. Only modify run_simulation. "
            "Keep all class definitions, helper functions, module-level constants, "
            "and the __main__ block exactly unchanged.\n"
            "2. # Stores → one Python variable per row, use exact var name and type.\n"
            "   DelayedBuffer: DelayedBuffer(env, capacity, delay, name)\n"
            "   Store with capacity: simpy.Store(env, capacity=N)\n"
            "   Store unbounded (handoff / parallel_output / source): simpy.Store(env)\n"
            "   Source store (role=source): simpy.Store(env, capacity=1)\n"
            "3. # Sources → one part_source call per row.\n"
            "   EntryNode→ActivityNode: create src_var store + env.process(part_source(...))\n"
            "   EntryNode→InventoryNode: env.process(part_source(...)) feeding buffer directly\n"
            "4. # Stages → one class instantiation per row, in table order.\n"
            "   Non-Transport: copy var / class / in_store / out_store / all parameters exactly.\n"
            "   Assembly: in_stores=[store1, store2, ...] (list)\n"
            "   Disassembly: out_stores=[store1, store2, ...] (list)\n"
            "   ParallelStage: multiple Operation instances with identical in_store and out_store\n"
            "   Transport (class=Transport): special rules — Transport rows appear first in the table.\n"
            "     - in_store column:\n"
            "       * If '—': do NOT pass in_store (Transport creates its own internal store).\n"
            "       * If a store name (e.g. B7): pass in_store=B7 to constructor.\n"
            "     - Use transit_s=<value> (from transit_s column), NOT proc_time_s.\n"
            "     - Pass capacity=<value> (from capacity column).\n"
            "     - out_store column value used as-is: e.g. B1, or OP20.in_store\n"
            "       (reference the already-instantiated Transport's attribute).\n"
            "     - Any stage whose out_store column shows X.in_store: write out_store=X.in_store.\n"
            "5. all_stages = [ list every stage var in order ]\n"
            "6. inventory_stores = [ vars from # WIP Stores section ]\n"
            "7. demand_process: use interval_s and quantity from # Demand.\n"
            "Only answer with the complete Python code, no explanation.\n\n"
            f"Blueprint:\n```python\n{blueprint_code}\n```\n\n"
            f"Intermediate representation:\n\n{ir_markdown}\n"
        )
        resp = self.client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
        )
        return _strip_fences(resp.choices[0].message.content)

    def _inspector(self, code: str, ir_markdown: str, model: str) -> str:
        prompt = (
            "Check that the Python code correctly implements the production line "
            "from the intermediate representation. Verify each point:\n\n"
            "1. Every row in # Stages has exactly one matching class instantiation "
            "with the correct var name, class, and numeric values.\n"
            "   Transport rows: no in_store parameter, has transit_s and capacity.\n"
            "   Non-Transport rows: in_store and out_store match the table.\n"
            "2. Every row in # Stores has a matching Python variable "
            "with the correct type and capacity.\n"
            "3. Every row in # Sources has a matching part_source process.\n"
            "4. all_stages contains every stage variable, no extras, no missing.\n"
            "5. inventory_stores matches exactly the vars listed in # WIP Stores.\n"
            "6. demand_process uses interval_s and quantity from # Demand.\n"
            "7. All class definitions, helper functions, and __main__ are unchanged.\n\n"
            "If everything is correct, return the code unchanged. "
            "If anything is wrong, fix it. "
            "Only answer with the complete Python code, no explanation.\n\n"
            f"```python\n{code}\n```\n\n"
            f"Intermediate representation:\n\n{ir_markdown}\n"
        )
        resp = self.client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
        )
        return _strip_fences(resp.choices[0].message.content)
