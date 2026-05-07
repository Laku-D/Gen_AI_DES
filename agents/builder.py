from openai import OpenAI


class ModelBuilder:
    def __init__(self, client: OpenAI):
        self.client = client

    def build(
        self,
        blueprint_code,
        stations_table_md,
        sequence_text,
        buffers,
        defects,
        manual_note="",
        builder_grounding_summary="",                                           # 新增：接收 RDF/KG 生成的 Builder grounding 摘要
    ):
        print("\nBuilder activated:")
        initial_model = self._builder(                                          # 修改：改为 keyword 参数调用，便于新增 grounding 参数
            blueprint_code=blueprint_code,                                      # 修改：显式传入 blueprint code
            stations_table_md=stations_table_md,                                # 修改：显式传入 stations table
            sequence_text=sequence_text,                                        # 修改：显式传入 direct-follow relationships
            buffers=buffers,                                                    # 修改：显式传入 buffer 信息
            defects=defects,                                                    # 修改：显式传入 defect 信息
            manual_note=manual_note,                                            # 修改：显式传入 manual note
            builder_grounding_summary=builder_grounding_summary,                # 新增：把 KG grounding 摘要传给 Builder agent
        )

        print("\nInspector activated:")
        checked_initial_model = self._inspector(                                # 修改：改为 keyword 参数调用，便于新增 grounding 参数
            initial_code=initial_model,                                         # 修改：显式传入 Builder 生成的初始代码
            stations_table_md=stations_table_md,                                # 修改：显式传入 stations table
            sequence_text=sequence_text,                                        # 修改：显式传入 direct-follow relationships
            buffers=buffers,                                                    # 修改：显式传入 buffer 信息
            defects=defects,                                                    # 修改：显式传入 defect 信息
            manual_note=manual_note,                                            # 修改：显式传入 manual note
            builder_grounding_summary=builder_grounding_summary,                # 新增：把 KG grounding 摘要传给 Inspector agent
        )
        return checked_initial_model

    def _optional_block(self, title, content):                                  # 新增：把可选输入格式化成 prompt block
        if content is None:                                                     # 新增：None 时不插入 prompt
            return ""                                                           # 新增：返回空字符串，避免 prompt 中出现 None

        text = str(content).strip()                                             # 新增：统一转字符串并去掉首尾空白
        if not text:                                                            # 新增：空内容不插入 prompt
            return ""                                                           # 新增：返回空字符串

        return f"{title}:\n\n{text}\n\n"                                        # 新增：返回标准标题 + 内容格式

    def _builder(
        self,
        blueprint_code,
        stations_table_md,
        sequence_text,
        buffers,
        defects,
        manual_note,
        builder_grounding_summary,                                              # 新增：Builder agent 使用 KG grounding 摘要
        model="o3-mini",
    ):
        grounding_block = self._optional_block(                                 # 新增：构造 Builder grounding prompt block
            "Builder grounding summary",                                        # 新增：prompt 中的 block 标题
            builder_grounding_summary,                                          # 新增：KG/RDF-derived grounding 内容
        )

        manual_note_block = self._optional_block(                               # 新增：把 manual_note 也统一包装成可选 block
            "Manual note",                                                      # 新增：prompt 中的 block 标题
            manual_note,                                                        # 新增：scenario/manual note 内容
        )

        prompt = (
            "Please adapt the Python code to represent the following production line. "
            "Use the stations table, buffer information, direct-follow relationships, and defect information as the scenario description. "  # 修改：比 Nils 原版更明确输入优先级
            "Follow the builder grounding summary if provided; treat it as the KG-derived modeling contract. "                            # 新增：声明 KG grounding 是建模契约
            "Do not invent stations, buffers, routes, defects, demand logic, or calendar behavior that are not present in the provided inputs. "  # 新增：禁止 LLM 编造 scenario facts
            "Parallel processes split the stream of objects evenly unless the grounding summary states otherwise. "                       # 修改：保留 Nils 并行逻辑，但允许 grounding 覆盖
            "Ensure that buffers, handoff channels, and storage elements have defined capacity values, except for true sources and sinks. " # 修改：扩展 Nils 对 helper buffers capacity 的要求
            "Keep the generated code executable and compatible with the existing KPI collection.\n\n"                                      # 新增：要求兼容现有 KPI 提取机制
            f"{grounding_block}"                                                # 新增：插入 KG grounding block
            f"```python\n{blueprint_code}\n```\n\n"
            f"Stations table:\n\n{stations_table_md}\n\n"
            f"Buffer list with their capacity and process time:\n\n{buffers}\n\n"
            f"Direct-follow relationships:\n\n{sequence_text}\n\n"
            f"Defects:\n\n{defects}\n\n"
            f"{manual_note_block}"                                              # 修改：使用格式化后的 manual note block
            "Only answer with the code."
        )

        resp = self.client.chat.completions.create(
            model=model,
            messages=[
                {"role": "user", "content": prompt},
            ],
        )

        try:
            return resp.choices[0].message.content
        except Exception as e:
            raise RuntimeError(f"No completion was returned: {e}")

    def _inspector(
        self,
        initial_code,
        stations_table_md,
        sequence_text,
        buffers,
        defects,
        manual_note,
        builder_grounding_summary,                                              # 新增：Inspector agent 使用 KG grounding 摘要
        model="o3-mini",
    ):
        grounding_block = self._optional_block(                                 # 新增：构造 Inspector grounding prompt block
            "Builder grounding summary",                                        # 新增：复用同一 grounding 标题
            builder_grounding_summary,                                          # 新增：KG/RDF-derived grounding 内容
        )

        manual_note_block = self._optional_block(                               # 新增：把 manual_note 统一包装成可选 block
            "Manual note",                                                      # 新增：prompt 中的 block 标题
            manual_note,                                                        # 新增：scenario/manual note 内容
        )

        prompt = (
            "Please check that the following Python code correctly represents the production line. "                                     # 修改：比 Nils 原版更强调 correctness
            "Follow the builder grounding summary if provided; treat it as the KG-derived inspection contract. "                         # 新增：声明 KG grounding 是检查契约
            "Check that the code is executable, that the stations and routes match the inputs, "                                        # 修改：明确检查代码可执行性和 station/route 一致性
            "that parallel processes are handled consistently, and that buffers or handoff stores have defined capacities except for true sources and sinks. "  # 修改：扩展 Nils 的 buffer capacity 检查
            "Do not add scenario logic that is not required by the provided inputs. "                                                    # 新增：禁止 Inspector 自行添加额外 scenario 逻辑
            "If the code is correct, keep it unchanged. If it is incorrect, adapt it so that it runs correctly.\n\n"                      # 修改：保留 Nils 检查-修正逻辑，但要求正确时不改
            f"{grounding_block}"                                                # 新增：插入 KG grounding block
            f"```python\n{initial_code}\n```\n\n"
            f"Stations table:\n\n{stations_table_md}\n\n"
            f"Buffer list with their capacity and process time:\n\n{buffers}\n\n"
            f"Direct-follow relationships:\n\n{sequence_text}\n\n"
            f"Defects:\n\n{defects}\n\n"
            f"{manual_note_block}"                                              # 修改：使用格式化后的 manual note block
            "Only answer with the code."
        )

        resp = self.client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
        )

        try:
            return resp.choices[0].message.content
        except Exception as e:
            raise RuntimeError(f"No completion was returned: {e}")