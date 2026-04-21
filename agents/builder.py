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
        business_logic_info="",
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
            business_logic_info=business_logic_info,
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
            business_logic_info=business_logic_info,
        )
        return checked_initial_model

    def _builder(
        self,
        blueprint_code,
        stations_table_md,
        sequence_text,
        buffers,
        defects,
        manual_note,
        builder_grounding_summary,
        business_logic_info,
        model="o3-mini",
    ):
        grounding_block = ""
        if builder_grounding_summary and str(builder_grounding_summary).strip():
            grounding_block = (
                f"Builder grounding summary:\n{builder_grounding_summary}\n\n"
            )

        business_logic_block = ""
        if business_logic_info and str(business_logic_info).strip():
            business_logic_block = (
                f"Business logic requirements:\n{business_logic_info}\n\n"
            )

        prompt = (
            "Please adapt the Python code to represent the following production line. "
            "Parallel processes split the stream of objects evenly. "
            "Ensure that the capacities of the buffers (raw and normal) match the input, "
            "and that all helper buffers or handoff stores have explicit capacity values unless they are true sinks or sources. "
            "The generated code must run directly without manual repair. "
            "Follow the builder grounding summary if provided; treat it as a code-generation contract. "

            "Machine connection rules: "
            "For an operation station preceded by a delayed buffer, the machine input must come from the upstream delayed store, not from its own downstream buffer. "
            "For an operation station followed by a delayed buffer, the machine output must go to the downstream raw store, not back into the same delayed store. "
            "Do not create self-loop connections such as Machine(input=X, output=X) unless the scenario explicitly models rework or recirculation. "

            "Demand / FGI / backlog rules: "
            "If the business logic requires finished-goods inventory, weekly demand, backlog fulfillment, or demand-late delivery behavior, the generated baseline model must implement them explicitly in executable SimPy code. "
            "Create an explicit finished-goods inventory object after the final production stage, and do not treat the final sink alone as sufficient when demand fulfillment analysis is required. "
            "Implement an explicit weekly demand-arrival process and explicit backlog state. "
            "Demand that cannot be fulfilled immediately must remain as backlog and must be fulfilled as soon as finished goods become available. "
            "Finished goods delivered to demand must be removed from finished-goods inventory. "
            "Do not use unconditional open-loop source release when demand fulfillment analysis is required. "
            "Production release must be bounded by a demand-linked release policy, backlog policy, inventory target policy, or equivalent explicit control logic. "
            "WIP must count in-system material only; delivered finished goods and backlog records must not be counted as WIP. "

            "Production-calendar rules: "
            "If the business logic defines scenario-specific production windows by weekday, the generated baseline model must implement them explicitly in executable SimPy logic. "
            "Do not assume always-on production when a production calendar is provided. "
            "Machines must wait for the next valid production window before processing continues when production is closed. "
            "Do not reduce a weekday-based production calendar to a single daily stop rule unless that is exactly what the business logic states. "

            "Preserve the blueprint structure where possible and only adapt what is necessary to match the scenario.\n\n"

            f"{grounding_block}"
            f"{business_logic_block}"
            f"```python\n{blueprint_code}\n```\n\n"
            f"Stations table:\n\n{stations_table_md}\n\n"
            f"Buffer list with their capacity and process time:\n\n{buffers}\n\n"
            f"Direct-follow relationships:\n\n{sequence_text}\n\n"
            f"Defects:\n\n{defects}\n\n"
            f"{manual_note}\n\n"

            "Implementation requirements:\n"
            "- Keep the code executable Python + SimPy.\n"
            "- Keep KPI collection compatible with the rest of the pipeline.\n"
            "- Do not invent fragile helper logic if a simpler safe pattern is sufficient.\n"
            "- If WIP sampling is implemented, keep it simple and safe.\n"
            "- If demand fulfillment analysis is required, the code must explicitly distinguish in-system WIP, finished-goods inventory, delivered demand, and backlog.\n"
            "- If demand is weekly, implement an explicit periodic demand process rather than encoding demand only as a comment.\n\n"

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

    def _inspector(
        self,
        initial_code,
        stations_table_md,
        sequence_text,
        buffers,
        defects,
        manual_note,
        builder_grounding_summary,
        business_logic_info,
        model="o3-mini",
    ):
        grounding_block = ""
        if builder_grounding_summary and str(builder_grounding_summary).strip():
            grounding_block = (
                f"Builder grounding summary:\n{builder_grounding_summary}\n\n"
            )

        business_logic_block = ""
        if business_logic_info and str(business_logic_info).strip():
            business_logic_block = (
                f"Business logic requirements:\n{business_logic_info}\n\n"
            )

        prompt = (
            "Please check that the following Python code correctly represents the production line. "
            "Check both structural correctness and executable correctness. "
            "Follow the builder grounding summary if provided; treat it as a code-inspection contract. "

            "Machine connection rules: "
            "For an operation station preceded by a delayed buffer, the machine input must come from the upstream delayed store, not from its own downstream buffer. "
            "For an operation station followed by a delayed buffer, the machine output must go to the downstream raw store, not back into the same delayed store. "
            "Do not allow self-loop connections such as Machine(input=X, output=X) unless the scenario explicitly models rework or recirculation. "
            "If a mismatch exists, rewrite the affected machine connections into the correct upstream-delayed-store to downstream-raw-store pattern. "

            "Demand / FGI / backlog inspection rules: "
            "If the business logic requires finished-goods inventory, weekly demand, backlog fulfillment, or late-order fulfillment, verify that the code contains explicit executable logic for them. "
            "Verify that a finished-goods inventory object exists after the final production stage when required. "
            "Verify that demand is applied through an explicit periodic process rather than being ignored. "
            "Verify that backlog is explicitly tracked and that late demand is fulfilled when inventory becomes available. "
            "Verify that delivered finished goods are removed from finished-goods inventory. "
            "Do not allow unconditional one-part-per-second open-loop source release when demand-driven fulfillment analysis is required. "
            "If such demand-side logic is missing, rewrite the model so that finished-goods inventory, weekly demand, backlog, and fulfillment behavior are explicitly implemented. "

            "Production-calendar inspection rules: "
            "If the business logic defines scenario-specific production windows by weekday, verify that the code implements them explicitly in executable logic. "
            "Do not allow a hard-coded daily stop rule when the business logic actually defines different working windows for different weekdays. "
            "If production-calendar logic is missing or oversimplified, rewrite it into an explicit weekday-based calendar implementation. "

            "If the code is already correct, keep it unchanged. "
            "If it is incorrect, adapt it so that it runs correctly and robustly.\n\n"

            f"{grounding_block}"
            f"{business_logic_block}"
            f"```python\n{initial_code}\n```\n\n"
            f"Stations table:\n\n{stations_table_md}\n\n"
            f"Buffer list with their capacity and process time:\n\n{buffers}\n\n"
            f"Direct-follow relationships:\n\n{sequence_text}\n\n"
            f"Defects:\n\n{defects}\n\n"
            f"{manual_note}\n\n"

            "Inspection requirements:\n"
            "- Verify safe SimPy usage.\n"
            "- Verify WIP counting is executable and safe.\n"
            "- Verify merge / split / join helpers are executable and simple.\n"
            "- Verify every object placed into machines_list is KPI-compatible.\n"
            "- Verify custom assembly/join helpers remain compatible with downstream KPI aggregation if they are included in machines_list.\n"
            "- Verify demand-side logic is executable, not only described in comments.\n"
            "- Verify finished-goods inventory, backlog, and delivered demand are not collapsed into one store or one scalar when business logic requires them to be distinct.\n\n"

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