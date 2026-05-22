from pathlib import Path

from openai import OpenAI


RDF_COVERAGE_RULES = """
RDF coverage rules:

1. The generated model must be a scenario model, not a toy model.
   It is invalid to replace a multi-stage RDF graph with a generic production_process -> buffer -> transport_process example.

2. Every kg:ProcessStage in the RDF graph must be represented in the SimPy model unless it is explicitly documented as non-executable in the RDF graph.
   The generated code must preserve stage identity through names, dictionaries, objects, or stage_metrics keys.

3. Every kg:ActivityNode that is realized by a kg:Resource must participate in the simulated process network.
   The corresponding kg:Resource must not be silently omitted.

4. Every kg:InventoryNode that is realized by a kg:Resource must be represented as an explicit SimPy inventory object.
   Inventory behavior must not be replaced by a single global buffer unless the RDF graph itself only defines one inventory node.

5. Every kg:EntryNode and kg:ExitNode must be represented as source/sink boundary logic.
   Exit nodes used by demand delivery or defect routing must be connected to the relevant process flow.

6. If kg:DemandPolicy exists, generated code must create numerical demand-settlement logic and connect it to FulfillmentTracker.
   DemandNode is an accounting node, not a production-flow process.
   Demand must not consume StoreFGI with get(), must not inspect StoreFGI.level/items, and must not move individual objects from StoreFGI to SinkParts.
   ProducedQuantity, FGILevel, DeliveredQuantity, TotalDemandQuantity, BacklogLevel, and LostSalesQuantity must come from FulfillmentTracker.

7. If kg:DefectPolicy exists, generated code must route defective output according to kg:routesDefectiveOutputTo.
   Do not represent defects only as an isolated final KPI counter if the RDF graph defines a defect sink.

8. stage_metrics must not be empty when the RDF graph contains executable ProcessStages.
   At minimum, track per-stage processed_count and utilization-related busy_time.

9. Reliability RDF coverage rule:
   If RDF contains a ReliabilityModel for a Resource, generated code must:
   - create target-specific baseline availability and baseline MTTR variables;
   - derive target-specific mtbf_s once using availability_to_mtbf_s(...);
   - expose target-specific mtbf_s and mttr_s variables;
   - create ReliabilityController with mtbf_s and mttr_s;
   - use reliable_timeout(...) in the corresponding stage process.

   If RDF does not contain ReliabilityModel for a Resource, generated code must not create ReliabilityController for it.

SimPy storage and inventory contract:

1. In this CFS RDF model, prefer simpy.Store(env, capacity=capacity) for discrete parts, buffers, inventories, and FGI.

2. Do not define custom generator-based put(), get(), _put(), or _get() methods.

3. A Python function or method that contains yield is a generator function.
   Such a method must not be returned from put() or get().

4. The following pattern is forbidden:

    def put(self, item):
        return self._put(item)

    def _put(self, item):
        yield ...

   because yield inventory.put(item) will yield a raw Python generator, not a SimPy Event.

5. If a custom Store-like wrapper is absolutely necessary, put() and get() must return SimPy Events directly:

    class CapacityStore:
        def __init__(self, env, capacity=float("inf")):
            self.env = env
            self.store = simpy.Store(env, capacity=capacity)

        @property
        def items(self):
            return self.store.items

        @property
        def level(self):
            return len(self.store.items)

        def put(self, item):
            return self.store.put(item)

        def get(self):
            return self.store.get()

6. For ordinary single-part flow, valid usage is:

    yield output_store.put(part)
    part = yield input_store.get()

7. Demand must not withdraw from Store-like FGI at all.
   Do not generate:
       yield StoreFGI.get(...)
       yield finished_goods_container.get(...)
       StoreFGI.level
       len(StoreFGI.items)

   Demand settlement must only call:
       fulfillment_tracker.register_demand(...)

   StoreFGI may optionally exist as a physical/debug final sink after OP130, but it is not consumed by demand.

8. Do not mix simpy.Store and simpy.Container semantics:
   - simpy.Store stores discrete part objects and uses put(item), get().
   - simpy.Container stores numeric levels and uses put(amount), get(amount).
   Prefer simpy.Store for this CFS RDF blueprint unless the whole generated model is consistently quantity-based.

9. Generated code must not contain:
   - def put(...): yield ...
   - def get(...): yield ...
   - def _put(...): yield ...
   - def _get(...): yield ...
   - yield inventory.put(item) where inventory.put(item) returns a generator
   - yield finished_goods.get(delivered) when delivered is a float
   - any demand_process that calls get() on StoreFGI or finished_goods_container
   - any demand_process that accesses StoreFGI.level, StoreFGI.items, finished_goods_container.level, or finished_goods_container.items

10. If an InventoryNode has ProcessingTime:
   - Do not remove it.
   - Do not ignore it.
   - Do not convert the InventoryNode into a machine stage unless the RDF graph defines it as a ProcessStage.
   - Implement it as timed buffer delay using a separate SimPy process.
   - The capacity constraint belongs to the output buffer store.
   - The processing/delay time belongs to the timed_buffer_process.

   Recommended pattern:

       def timed_buffer_process(env, input_store, output_store, delay_s):
           while True:
               part = yield input_store.get()
               if delay_s > 0:
                   yield env.timeout(delay_s)
               yield output_store.put(part)

   If delay_s is 0, the same pattern may still be used without timeout.
   Do not implement timed buffer behavior by overriding put(), get(), _put(), or _get().

"""


RDF_STAGE_RULES = """
RDF stage interpretation rules:

1. kg:FlowNode is topology.
   kg:Resource is the behavior-bearing object.
   kg:ProcessStage groups one or more Resources and defines process semantics.

2. Models are attached to kg:Resource, not directly to kg:FlowNode.
   Use the Resource linked by kg:isRealizedBy / kg:realizesFlowNode to find behavior models and parameter facts.

3. Use kg:hasStageInputNode and kg:hasStageOutputNode as explicit material-flow boundaries when present.
   These boundaries override name-based guesses.

4. For kg:ParallelStage:
   - kg:hasStageInputNode defines the shared upstream boundary;
   - kg:hasStageMember defines the parallel Resource members;
   - kg:hasStageOutputNode defines the merged downstream boundary;
   - do not connect parallel members sequentially;
   - do not create self-loop queues.

5. For kg:AssemblyProcess:
   - synchronize all kg:hasStageInputNode inputs before processing;
   - produce the assembled output to kg:hasStageOutputNode.

6. For kg:DisassemblyProcess:
   - consume from kg:hasStageInputNode;
   - produce to one or more kg:hasStageOutputNode nodes according to the RDF graph.

7. For kg:TransportProcess:
   - use kg:TransportLength and kg:TransportSpeed from the Resource's kg:TransportBehaviorModel;
   - transport delay is length / speed when both values are present.

8. For kg:AtomicStage + kg:OperationProcess:
   - implement normal single-resource processing behavior using its processing model and parameter facts.
"""


RDF_PARAMETER_RULES = """
RDF parameter interpretation rules:

1. A kg:ParameterFact represents one domain attribute value.
   Use kg:hasParameterType to identify the domain attribute type.
   Use kg:hasNumericValue, kg:hasBooleanValue, or kg:hasStringValue as the value field.
   Use kg:hasParameterUnit as the unit string when present.

2. Do not treat hasNumericValue, hasBooleanValue, hasStringValue, hasParameterUnit, or isLocked as domain attribute types.
   They are implementation fields of ParameterFact.

3. Energy parameters:
   - kg:WorkingPower and kg:WaitingPower are state power parameters.
   - kg:TransitionEnergyPerEvent is event-based energy consumption.
   - Always use the RDF unit as authoritative.
   - For the current blueprint's FACTS-compatible accounting helpers, state power in kW over seconds is accumulated through energy_kj(...), and event energy in kJ/event is accumulated through event_energy_kj(...).
   - If the RDF unit is different, convert explicitly before calling the helper or raise a clear error in generated code. Do not guess silently.

4. Process parameters:
   - kg:ProcessingTime belongs to a ProcessingTimeModel.
   - kg:SetupTime belongs to a SetupTimeModel.

5. Reliability parameters:
   - kg:Availability and kg:MeanTimeToRepair belong to a ReliabilityModel when present.
   - Use them to model failures only if the generated model includes failure behavior for that Resource.

6. Transport parameters:
   - kg:TransportLength and kg:TransportSpeed belong to a TransportBehaviorModel.
   - Use them for transport delay when the stage process type is kg:TransportProcess.

7. Demand parameters:
   - kg:AverageDemandQuantity, kg:BacklogAllowed, and kg:MustEventuallyFulfill belong to kg:DemandPolicy.
   - kg:demandFrequency and kg:demandIntervalS are direct DemandPolicy attributes.
   - DemandPolicy must drive FulfillmentTracker, not a separate disconnected counter.

8. Quality parameters:
   - kg:DefectRate belongs to kg:DefectPolicy.
   - kg:routesDefectiveOutputTo identifies the defective-output sink.
"""


BLUEPRINT_CONTRACT_RULES = """
Blueprint contract rules:

1. The blueprint is the executable scaffold.
   Fill run_simulation(seed) with RDF-derived SimPy logic.

2. SIM_TIME, WARM_UP, and RUNS must be set from runtime_config only.
   Do not read kg:simulationTimeS, kg:warmUpTimeS, or kg:replications from RDF triples.

3. Use the blueprint helpers:
   - energy_kj(...)
   - event_energy_kj(...)
   - build_energy_observables(...)
   - EnergyTracker
   - availability_to_mtbf_s(...)
   - ReliabilityController
   - FulfillmentTracker
   - CountingSink
   - demand_process(...)
   - wait_for_fgi_capacity(...) when FGI capacity should block final production
   - make_stage_metrics(...)
   - record_stage_completion(...)
   - start_wip_sampling(...)
   - sample_wip_process(...)
   - compute_average_wip(...)
   - build_observables(...)
   - build_kpis(...)
   - build_result(...)
   - build_bottleneck_counter(...)
   - print_required_outputs(...)

4. Internal observables may be used to calculate KPIs, but they must not be printed in the final report.
   The final report must contain only the Required KPI/output contract and Bottleneck Frequency sections.

5. Do not invent a separate TotalEnergyConsumption formula.
   Use build_energy_observables(...) so that:
       TotalEnergyConsumption =
       WorkingEnergyConsumption + WaitingEnergyConsumption + TransitionEnergyConsumption

6. Use FulfillmentTracker as the authoritative numerical state for FGI and demand accounting.
   StoreFGI and SinkParts have different semantics:
   - StoreFGI represents finished-goods inventory / optional physical-debug final sink after OP130.
   - SinkParts represents fulfilled customer demand / delivered quantity.
   - DemandNode must not be modeled as a physical process that consumes StoreFGI.
   - DemandNode must not call StoreFGI.get(...), finished_goods_container.get(...), StoreFGI.level, or StoreFGI.items.
   - DemandNode must only call FulfillmentTracker.register_demand(...).
   - SinkParts should be represented by DeliveredQuantity or a numerical delivered counter updated from the delivered value returned by register_demand(...).

   Final good production must be recorded when OP130 completes a good part:
       fulfillment_tracker.record_finished_goods("default", quantity=1.0)

   Do not compute backlog directly as demand minus throughput.

7. run_simulation(seed) must return:
       build_result(kpis, stage_metrics)

   Produced Parts and Throughput must be based on ProducedQuantity or OP130 good-completion count.
   Produced Parts must not be set equal to DeliveredQuantity.
   Throughput must not be calculated from DeliveredQuantity.

8. Keep final output centralized through:
       print_required_outputs(mean_kpis, bottleneck_counter)

9. The generated final output must include:

       === Required KPI/output contract ===
       Produced Parts = ...
       Throughput = ...
       WIP = ...
       Energy = ...
       Defects = ...
       Backlog = ...
       === Bottleneck Frequency over runs ===
       Stage_XXX: N times

10. The generated final output must not include:
       === Ontology Observables ===

Energy accounting rule:

Use EnergyTracker for simulation energy accounting.

Create one EnergyTracker per run:
    energy_tracker = EnergyTracker()

For every executable ProcessStage, TransportProcess, AssemblyProcess, and ParallelStage member:
- read the Resource's WorkingPower parameter from RDF;
- after the stage finishes its processing/transport/assembly delay, call:
      energy_tracker.record_working(working_power_kw, busy_time_s)

If WaitingPower and explicit waiting/idle/blocking/failure time are modeled:
- call:
      energy_tracker.record_waiting(waiting_power_kw, waiting_time_s)

If TransitionEnergyPerEvent exists:
- call:
      energy_tracker.record_transition(transition_energy_kj_per_event, event_count=1.0)

At KPI calculation time:
    energy = energy_tracker.observables()

Do not call build_energy_observables() with default zero arguments at the end of run_simulation unless the RDF graph truly contains no energy parameters.

Reliability / downtime simulation rule:

ReliabilityModel applicability is input-driven.

A Resource is reliability-capable if and only if the RDF graph contains a ReliabilityModel with both:
- Availability
- MeanTimeToRepair

Do not infer reliability from FlowNode type alone.
Do not create ReliabilityController for a Resource that has no RDF ReliabilityModel.

Baseline reliability initialization:

For every reliability-capable Resource used by an executable stage, generated code must create target-specific baseline variables:

    OP10_baseline_availability_pct = 92.0
    OP10_baseline_mttr_s = 85.0

    OP10_mtbf_s = availability_to_mtbf_s(
        OP10_baseline_availability_pct,
        OP10_baseline_mttr_s,
    )

    OP10_mttr_s = OP10_baseline_mttr_s

Then create the controller using mtbf_s and mttr_s:

    OP10_reliability = ReliabilityController(
        env,
        "OP10",
        mtbf_s=OP10_mtbf_s,
        mttr_s=OP10_mttr_s,
    )

Do not construct ReliabilityController with availability_pct.

Correct:
    ReliabilityController(env, "OP10", mtbf_s=OP10_mtbf_s, mttr_s=OP10_mttr_s)

Incorrect:
    ReliabilityController(env, "OP10", availability_pct=92.0, mttr_s=85.0)

Runtime stage behavior:

For every reliability-capable processing, transport, assembly, timed-buffer, and parallel-member stage:
- use:
      yield env.process(OP10_reliability.reliable_timeout(duration_s))
- do not use plain env.timeout(duration_s).

For non-reliability-capable stages:
- use plain env.timeout(duration_s).

Stage metrics:
- elapsed time must include repair delay:
      start = env.now
      yield env.process(OP10_reliability.reliable_timeout(duration_s))
      elapsed = env.now - start
      record_stage_completion(stage_metrics, "OP10", elapsed)

Energy:
- working energy must use the nominal productive duration:
      energy_tracker.record_working(working_power_kw, duration_s)

If WaitingPower is available and repair time is measured:
      energy_tracker.record_waiting(waiting_power_kw, repair_delta)

Reliability adaptation semantics:

After baseline initialization, mtbf_s and mttr_s are independent runtime variables.

For decrease_down_time:
- Adapter must modify only the target mttr_s variable.
- mtbf_s must remain unchanged.
- availability_pct must remain unchanged.
- mtbf_s must not be recomputed after mttr_s changes.

For increase_availability:
- Adapter must modify only the target mtbf_s variable.
- mttr_s must remain unchanged.
- availability_pct must remain unchanged.
- mttr_s must not be recomputed.

Generated code must expose both target-specific variables:
    OP10_mtbf_s
    OP10_mttr_s

Generated stage helper pattern:

The generated process_stage, transport_stage, assembly_stage, timed_buffer_process, and parallel worker functions must accept an optional reliability argument.

For processing stages, use this pattern:

    def process_stage(
        env,
        stage_name,
        input_store,
        output_store,
        processing_time,
        working_power,
        energy_tracker,
        stage_metrics,
        active_counter,
        reliability=None,
        waiting_power=0.0,
        defect_rate=0.0,
        defect_sink=None,
    ):
        while True:
            part = yield input_store.get()
            active_counter[0] += 1
            start = env.now

            before_failed = reliability.failed_time_total if reliability is not None else 0.0

            if reliability is not None:
                yield env.process(reliability.reliable_timeout(processing_time))
            else:
                yield env.timeout(processing_time)

            elapsed = env.now - start
            repair_delta = (
                reliability.failed_time_total - before_failed
                if reliability is not None
                else 0.0
            )

            energy_tracker.record_working(working_power, processing_time)
            if waiting_power and repair_delta > 0:
                energy_tracker.record_waiting(waiting_power, repair_delta)

            record_stage_completion(stage_metrics, stage_name, elapsed)
            active_counter[0] -= 1

            if defect_rate > 0.0 and random.random() < defect_rate:
                if defect_sink is not None:
                    defect_sink.record(1.0)
                continue

            yield output_store.put(part)

Transport, assembly, timed-buffer, and parallel-member stages must follow the same reliability pattern:
- if reliability is not None, use reliability.reliable_timeout(duration_s);
- otherwise use env.timeout(duration_s);
- record elapsed time, not only nominal duration;
- active counters must cover the whole elapsed stage time.

Terminal accounting sink rule:

Use CountingSink for terminal accounting sinks.

SinkParts:
- represents fulfilled demand / delivered quantity;
- should be created as CountingSink("SinkParts");
- must be updated from the delivered value returned by FulfillmentTracker.register_demand(...).

SinkDefects:
- represents defective output routed from OP100 according to DefectPolicy / routesDefectiveOutputTo;
- should be created as CountingSink("SinkDefects");
- must be updated when OP100 generates a defective part;
- defective output must call:
      SinkDefects.record(1.0)
- defective parts must not silently disappear through pass;
- defective parts must not be forwarded to the good downstream path.

Final Defects KPI:
- defects passed to build_kpis(...) must come from SinkDefects.value().

WIP accounting rule:

Use Nils-style periodic WIP sampling.

Create WIP samples once per simulation run:
    wip_samples = start_wip_sampling()

Maintain active counters for executable stages:
    active_counters = {"OP10": [0], "OP20": [0], ...}

When a stage starts processing a part:
    active_counters[stage_name][0] += 1

When that stage finishes processing the part:
    active_counters[stage_name][0] -= 1

For ParallelStage members, each member must use its own active counter key.

Start the sampling process before env.run(...):
    env.process(sample_wip_process(
        env,
        wip_samples,
        inventory_stores=[...],
        active_counters=active_counters,
        sample_interval_s=60.0,
    ))

The inventory_stores list must include intermediate buffers and handoff stores that contain WIP.
It must exclude:
- raw source stores;
- StoreFGI;
- SinkParts;
- SinkDefects;
- terminal accounting sinks.

At KPI calculation time:
    avg_wip = compute_average_wip(wip_samples)

The WIP value passed to build_kpis(...) must be avg_wip.
Do not hard-code wip=0.0 when executable stages or intermediate inventories exist.
"""


INSPECTOR_RULES = """
Inspector repair rules:

Reject and repair generated code if:
1. it implements a toy model while the RDF graph contains multiple ProcessStages or Resources;
2. any RDF-declared ProcessStage is omitted without explanation;
3. ActivityNode Resources are not represented in the SimPy process network;
4. InventoryNodes are collapsed into one global buffer despite distinct RDF inventory nodes;
5. kg:hasStageInputNode or kg:hasStageOutputNode triples are ignored;
6. ParallelStage is implemented as sequential execution, duplicated item generation, or self-loop queues;
7. AssemblyProcess does not synchronize its input nodes;
8. TransportProcess ignores TransportLength / TransportSpeed when both are present;
9. DemandPolicy is present but FulfillmentTracker is not used as the numerical state for FGILevel, ProducedQuantity, DeliveredQuantity, and BacklogLevel;
10. DefectPolicy is present but defective output is not routed to kg:routesDefectiveOutputTo;
11. SIM_TIME, WARM_UP, or RUNS are read from RDF triples rather than runtime_config;
12. energy observables do not use build_energy_observables(...);
13. state-power energy is not accumulated through energy_kj(...) or an explicitly justified unit conversion;
14. TransitionEnergyPerEvent is not accumulated through event_energy_kj(...) or an explicitly justified unit conversion;
15. backlog is computed as demand minus throughput instead of using FulfillmentTracker;
16. Produced Parts is set equal to DeliveredQuantity or Throughput is calculated from DeliveredQuantity;
17. OP130 completes a good part but does not call fulfillment_tracker.record_finished_goods(...);
18. demand_process receives StoreFGI or finished_goods_container as an argument;
19. demand_process calls get() on StoreFGI or any FGI store;
20. demand_process accesses .level or .items of StoreFGI or any FGI store;
21. demand_process moves individual objects from StoreFGI to SinkParts;
22. SinkParts is modeled as the direct production-flow successor of OP130 rather than as fulfilled-demand accounting;
23. run_simulation(seed) does not return build_result(kpis, stage_metrics);
24. stage_metrics is empty while RDF contains executable ProcessStages;
25. print_required_outputs(mean_kpis, bottleneck_counter) is missing from the main reporting block;
26. final output prints Ontology Observables.

SimPy storage repair rules:
27. Reject and repair any custom storage class where put(), get(), _put(), or _get() contains yield.
28. Store-like put(item) and get() must return SimPy Events directly.
29. If the model uses simpy.Store, do not call get(n). Use repeated get() calls in a loop for non-demand physical flow only.
30. If the model uses simpy.Container, then the whole flow must be numeric quantities rather than part objects.
31. Repair any CapacityStore implementation that returns a generator from put() or get().
32. Reject and repair any demand withdrawal code. Demand must not call get() on StoreFGI or any finished-goods store.
33. Reject and repair any demand code that inspects StoreFGI.level, StoreFGI.items, finished_goods_container.level, or finished_goods_container.items.

Reject and repair generated code if:
- RDF contains ReliabilityModel for an executable Resource but no ReliabilityController is created for that Resource;
- ReliabilityController is created for a Resource that has no RDF ReliabilityModel;
- ReliabilityController is constructed with availability_pct instead of mtbf_s;
- target-specific mtbf_s variables are missing for reliability-capable Resources;
- target-specific mttr_s variables are missing for reliability-capable Resources;
- target-specific baseline availability variables are missing for reliability-capable Resources;
- target-specific baseline MTTR variables are missing for reliability-capable Resources;
- mtbf_s is recomputed from modified mttr_s after initialization;
- a reliability-capable stage uses plain env.timeout(duration_s) instead of reliability.reliable_timeout(duration_s);
- a reliability-capable stage does not pass reliability=<target>_reliability into its stage helper call;
- stage elapsed time ignores repair delay;
- decrease_down_time cannot be applied because no target-specific mttr_s variable exists;
- increase_availability cannot be applied because no target-specific mtbf_s variable exists;
- C1 is given ReliabilityController when the RDF graph does not contain ReliabilityModel for C1;
- SourceParts, SourceCarbonFiberStripes, Demand1, StoreFGI, SinkParts, or SinkDefects are given ReliabilityController without RDF ReliabilityModel.

Reject and repair generated code if:
- OP100 defect branch only uses pass;
- SinkDefects is not represented as CountingSink or equivalent numerical counter;
- SinkDefects is not updated when a defective part is produced;
- Defects KPI is hard-coded as 0.0;
- defective parts are forwarded to the good downstream path.

Reject and repair generated code if:
- WIP is hard-coded as 0.0 while executable stages or intermediate stores exist;
- wip_samples is never created;
- sample_wip_process(...) is never started before env.run(...);
- active processing parts are not counted in WIP;
- StoreFGI, SinkParts, or SinkDefects are included in WIP.
"""


class ModelBuilder:
    def __init__(self, client: OpenAI):
        self.client = client

    def build(
        self,
        blueprint_code: str,
        data_graph_path: str,
        runtime_config: dict,
        model: str = "o3-mini",
    ) -> str:
        rdf_graph_text = self._read_text(data_graph_path)
        runtime_block = self._runtime_block(runtime_config)

        print("\nBuilder activated:")
        initial_model = self._call_builder(
            blueprint_code=blueprint_code,
            rdf_graph_text=rdf_graph_text,
            runtime_block=runtime_block,
            model=model,
        )

        print("\nInspector activated:")
        return self._call_inspector(
            initial_code=initial_model,
            blueprint_code=blueprint_code,
            rdf_graph_text=rdf_graph_text,
            runtime_block=runtime_block,
            model=model,
        )

    def _read_text(self, path: str) -> str:
        file_path = Path(path)
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
        return file_path.read_text(encoding="utf-8")

    def _runtime_block(self, runtime_config: dict) -> str:
        if not isinstance(runtime_config, dict):
            raise TypeError("runtime_config must be a dict loaded from scenario configuration.")

        required = ("simulation_time_s", "warm_up_time_s", "replications")
        missing = [key for key in required if key not in runtime_config]
        if missing:
            raise KeyError(f"runtime_config missing required keys: {missing}")

        return (
            "Runtime configuration from scenario JSON:\n"
            f"SIM_TIME = {runtime_config['simulation_time_s']}\n"
            f"WARM_UP = {runtime_config['warm_up_time_s']}\n"
            f"RUNS = {runtime_config['replications']}\n"
        )

    def _call_builder(
        self,
        blueprint_code: str,
        rdf_graph_text: str,
        runtime_block: str,
        model: str,
    ) -> str:
        prompt = (
            "Generate one complete executable Python SimPy model from the RDF graph and blueprint.\n"
            "Return raw Python source code only. Do not include markdown fences or explanations.\n\n"
            "The generated model must implement the RDF scenario, not an illustrative toy model.\n\n"
            f"{runtime_block}\n"
            f"{RDF_COVERAGE_RULES}\n"
            f"{RDF_STAGE_RULES}\n"
            f"{RDF_PARAMETER_RULES}\n"
            f"{BLUEPRINT_CONTRACT_RULES}\n"
            "RDF graph:\n"
            f"```turtle\n{rdf_graph_text}\n```\n\n"
            "Blueprint code:\n"
            f"```python\n{blueprint_code}\n```\n"
        )

        response = self.client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
        )

        content = response.choices[0].message.content
        if not content:
            raise RuntimeError("Builder returned empty content.")
        return content

    def _call_inspector(
        self,
        initial_code: str,
        blueprint_code: str,
        rdf_graph_text: str,
        runtime_block: str,
        model: str,
    ) -> str:
        prompt = (
            "Inspect and repair the generated Python SimPy model against the RDF graph and blueprint contract.\n"
            "Return raw executable Python source code only. Do not include markdown fences or explanations.\n\n"
            f"{runtime_block}\n"
            f"{RDF_COVERAGE_RULES}\n"
            f"{RDF_STAGE_RULES}\n"
            f"{RDF_PARAMETER_RULES}\n"
            f"{BLUEPRINT_CONTRACT_RULES}\n"
            f"{INSPECTOR_RULES}\n"
            "RDF graph:\n"
            f"```turtle\n{rdf_graph_text}\n```\n\n"
            "Blueprint code:\n"
            f"```python\n{blueprint_code}\n```\n\n"
            "Generated code to inspect:\n"
            f"```python\n{initial_code}\n```\n"
        )

        response = self.client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
        )

        content = response.choices[0].message.content
        if not content:
            raise RuntimeError("Inspector returned empty content.")
        return content
