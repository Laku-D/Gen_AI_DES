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
        builder_grounding_summary="",
    ):
        print("\nBuilder activated:")
        initial_model = self._builder(
            blueprint_code=blueprint_code,
            stations_table_md=stations_table_md,
            sequence_text=sequence_text,
            buffers=buffers,
            defects=defects,
            manual_note=manual_note,
            builder_grounding_summary=builder_grounding_summary,
        )

        print("\nInspector activated:")
        checked_initial_model = self._inspector(
            initial_code=initial_model,
            stations_table_md=stations_table_md,
            sequence_text=sequence_text,
            buffers=buffers,
            defects=defects,
            manual_note=manual_note,
            builder_grounding_summary=builder_grounding_summary,
        )
        return checked_initial_model

    def _optional_block(self, title, content):
        if content is None:
            return ""

        text = str(content).strip()
        if not text:
            return ""

        return f"{title}:\n\n{text}\n\n"

    def _builder(
        self,
        blueprint_code,
        stations_table_md,
        sequence_text,
        buffers,
        defects,
        manual_note,
        builder_grounding_summary,
        model="o3-mini",
    ):
        grounding_block = self._optional_block(
            "Builder grounding summary",
            builder_grounding_summary,
        )

        manual_note_block = self._optional_block(
            "Manual note",
            manual_note,
        )

        prompt = (
            "Please adapt the Python code to represent the following production line. "
            "Use the stations table, buffer information, direct-follow relationships, and defect information as the scenario description. "
            "Follow the builder grounding summary if provided; treat it as the KG-derived modeling contract. "
            "Do not invent stations, buffers, routes, defects, demand logic, or calendar behavior that are not present in the provided inputs. "
            "Parallel processes split the stream of objects evenly unless the grounding summary states otherwise. "
            "Ensure that buffers, handoff channels, and storage elements have defined capacity values, except for true sources and sinks. "
            "Keep the generated code executable and compatible with the existing KPI collection.\n\n"
            f"{grounding_block}"
            f"```python\n{blueprint_code}\n```\n\n"
            f"Stations table:\n\n{stations_table_md}\n\n"
            f"Buffer list with their capacity and process time:\n\n{buffers}\n\n"
            f"Direct-follow relationships:\n\n{sequence_text}\n\n"
            f"Defects:\n\n{defects}\n\n"
            f"{manual_note_block}"
            "Only answer with the code."
        )

        resp = self.client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt},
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
        builder_grounding_summary,
        model="o3-mini",
    ):
        grounding_block = self._optional_block(
            "Builder grounding summary",
            builder_grounding_summary,
        )

        manual_note_block = self._optional_block(
            "Manual note",
            manual_note,
        )

        prompt = (
            "Please check that the following Python code correctly represents the production line. "
            "Follow the builder grounding summary if provided; treat it as the KG-derived inspection contract. "
            "Check that the code is executable, that the stations and routes match the inputs, "
            "that parallel processes are handled consistently, and that buffers or handoff stores have defined capacities except for true sources and sinks. "
            "Do not add scenario logic that is not required by the provided inputs. "
            "If the code is correct, keep it unchanged. If it is incorrect, adapt it so that it runs correctly.\n\n"
            f"{grounding_block}"
            f"```python\n{initial_code}\n```\n\n"
            f"Stations table:\n\n{stations_table_md}\n\n"
            f"Buffer list with their capacity and process time:\n\n{buffers}\n\n"
            f"Direct-follow relationships:\n\n{sequence_text}\n\n"
            f"Defects:\n\n{defects}\n\n"
            f"{manual_note_block}"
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