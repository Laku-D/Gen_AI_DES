from pathlib import Path
from openai import OpenAI
import json

BUILDER_INPUT_RULES = """
Builder input rules:

1. The KG-derived ordered builder input is the only scenario description.
   Do not infer topology, stage membership, resource capability, demand behavior,
   defect routing, or reliability from object names.

2. Use these builder_input fields as authoritative when present:
   - ordered_topology
   - flow_edges
   - process_stages
   - parallel_groups
   - inventory_nodes
   - resource_parameters
   - demand_policies
   - defect_policies
   - production_calendar

3. The generated model must represent the provided scenario, not a toy example.
   Every executable process stage in process_stages must appear in the SimPy
   process network and in stage_metrics or an equivalent metrics structure.

4. Preserve stage and resource identity exactly.
   Stage names and resource ids must remain visible in dictionaries, function
   arguments, stage_metrics keys, active_counters keys, and bottleneck outputs.

5. Use ordered_topology and flow_edges for material-flow connectivity.
   Do not reorder stations alphabetically.
   Do not invent missing stations or edges.

6. Use inventory_nodes for buffers and inventories.
   Distinct inventory nodes must remain distinct.
   Do not collapse all buffers into one global buffer.

7. Use resource_parameters for processing time, transport time, capacity,
   energy, reliability, and quality parameters.
   Do not invent parameter values when they are missing.

8. Use parallel_groups for parallel stages.
   Parallel members must run in parallel, not sequentially.
   A parallel group id is a structural stage identifier.
   Member ids are executable resource identifiers unless builder_input explicitly
   says otherwise.
   Processing, transport, energy, reliability, and quality parameters must be
   read from the executable member resource ids.
   Do not use the group id as the parameter source unless the group id also
   appears in resource_parameters with explicit parameters.
   Launch one worker per member listed in the parallel group.
   Each member worker must preserve its own member identity in active_counters
   and stage_metrics.
   The group id may be used for aggregation, reporting, or routing, but it must
   not erase member-level execution identity.

9. Use runtime_config as the only source for:
   - SIM_TIME
   - WARM_UP
   - RUNS

10. Use blueprint code as the executable scaffold.
    Fill run_simulation(seed) while preserving the blueprint helper functions
    and required output contract.
"""


TOPOLOGY_FLOW_RULES = """
Topology and material-flow implementation rules:

1. flow_edges define concrete material-flow connectivity.
   For each directed edge src -> dst, the generated model must create a live
   producer-consumer chain in which parts produced by src can eventually be
   consumed by dst.

2. process_stages define executable behavior.
   A process stage consumes parts from its configured input boundary, executes
   processing, transport, assembly, reliability, and energy logic, and produces
   parts to its configured output boundary.

3. If a process_stage has explicit input_nodes or output_nodes, those explicit
   stage boundaries override generic routing for that stage.
   Generic router processes must not compete with an executable stage for the
   same input node.

4. Use process_stages.input_nodes and process_stages.output_nodes as the already-resolved stage execution boundaries.
   These boundaries have been compiled deterministically from explicit stage boundaries, executable stage membership, and flow_edges.
   Do not re-infer, override, reverse, or repair these boundaries using raw flow_edges.
   Do not add router processes to compensate for a mismatch between generated code and process_stages boundaries; instead, implement the resolved boundaries directly.

5. Prefer one simpy.Store per flow node.
   The default valid pattern is:
       stores[node] = simpy.Store(env, capacity=...)
       upstream process puts parts into stores[node]
       downstream process gets parts from stores[node]

6. Do not create separate node_in and node_out stores for every flow node unless
   an explicit pass-through or timed-buffer process connects them.

7. The following pattern is invalid:
       upstream process puts into stores[dst + "_in"]
       downstream process gets from stores[dst + "_out"]
   unless there is an explicit process:
       part = yield stores[dst + "_in"].get()
       optional delay
       yield stores[dst + "_out"].put(part)

8. Passive inventory and buffer nodes must not become dead-end stores.
   If an inventory node receives parts, then either:
   - downstream executable stages consume directly from that same store; or
   - a router, pass-through, or timed-buffer process moves parts to the next
     downstream boundary.

9. If a buffer has StorageCapacity but no positive ProcessingTime and no explicit
   delay_s, use a single-store buffer.

10. If a buffer has a positive ProcessingTime or explicit delay_s, a split-store
    timed-buffer design is allowed, but the generated model must include the
    timed_buffer_process before the simulation starts.

11. Never create a store that receives parts but is not consumed by any process.
    Never create a process that waits on a store that no upstream process can fill.

12. Generic routing must be conservative:
    - use generic routing for passive flow nodes only;
    - do not create generic routing for a node that is explicitly consumed by an
      AssemblyProcess;
    - do not create generic routing that competes with a process_stage for the
      same input store.

13. Assembly stages consume one part from each configured input_node and produce
    one assembled part to the configured output_node.
    Do not also create generic router processes that consume the same assembly
    input_nodes and move them to the assembly member store.

14. A parallel group id is structural.
    Member ids are executable resources unless builder_input explicitly says
    otherwise.
    For each parallel member, use member-specific parameters from
    resource_parameters.

15. Use flow_edges to determine whether parallel members consume from
    member-specific input stores or from a shared group input boundary.
    Do not implement both designs simultaneously.

16. If flow_edges explicitly contain upstream -> member and member -> downstream
    edges for parallel members, each member worker must consume from its own
    member input store and output to its own configured downstream store.

17. If flow_edges do not contain member-level edges and the parallel group only
    provides shared input_nodes/output_nodes, then members may compete for parts
    from the shared input boundary and merge to the shared output boundary.

18. Stage metrics and active counters must preserve executable member identity.
    Group-level aggregation is allowed only in addition to member-level metrics,
    not instead of them.

19. Final-good production must be causally reachable from source nodes.
    The generated model is invalid if sources produce parts and demand occurs but
    the configured final-good stage can never receive parts.
"""


SIMULATION_SEMANTIC_RULES = """
Simulation semantic rules:

1. Material-flow storage model:
   - The generated model must use simpy.Store for all material-flow queues,
     buffers, inventories, handoff stores, source output stores, and FGI
     physical/debug stores.
   - Do not use simpy.Container anywhere in the material-flow network.
   - Do not mix simpy.Store and simpy.Container.
   - Do not generate compatibility branches that attempt to support both Store
     and Container.
   - Do not use hasattr(store, "capacity") to decide between get() and
     get(amount).

2. Correct simpy.Store usage:
   - simpy.Store stores discrete part objects.
   - simpy.Store.get() takes no amount argument.
   - simpy.Store.put(item) takes one discrete part object.
   - Do not use numeric quantity values such as 1 as material-flow items.
   - Source processes must create explicit part objects, for example:
         part = {"variant": "default", "created_at": env.now}
         yield output_store.put(part)
   - Correct:
         part = yield input_store.get()
         yield output_store.put(part)
   - Incorrect:
         yield input_store.get(1)
         part = yield input_store.get(1)
         yield input_store.get(n)
         yield output_store.put(1)
         yield output_store.put(amount)
   - If multiple discrete parts are required, call get() repeatedly:
         items = []
         for _ in range(n):
             items.append((yield input_store.get()))

3. Source behavior:
   - Source processes must create discrete part objects and put them into a
     simpy.Store.
   - A simple placeholder object is acceptable, for example:
         part = {"variant": "default", "created_at": env.now}
         yield output_store.put(part)
   - Do not model sources as numeric Container levels.

4. Single-input stage behavior:
   - A normal processing or transport stage must consume exactly one part object:
         part = yield input_store.get()
   - After processing, transport, reliability delay, energy accounting, and
     defect check, the good part must be forwarded:
         yield output_store.put(part)

5. Assembly behavior:
   - An assembly stage must consume one part object from each required input
     store.
   - It must create one assembled output part and put it into the output store.
   - Do not use get(1) for assembly inputs.
   - Do not treat assembly inputs as numeric quantities.

6. Inventory and timed-buffer behavior:
   - Inventory nodes with StorageCapacity must be simpy.Store(env, capacity=capacity).
   - If an inventory node has ProcessingTime or delay_s, implement the delay as
     a separate timed buffer process:
         part = yield input_store.get()
         yield env.timeout(delay_s)
         yield output_store.put(part)
   - Do not implement inventory delay using Container.get(amount).

7. Processing:
   - ProcessingTime controls processing delay.
   - TransportLength / TransportSpeed controls transport delay as length / speed.
   - StorageCapacity controls simpy.Store capacity.

8. Energy:
   - Use EnergyTracker for all energy accounting.
   - WorkingPower must be recorded through record_working(...).
   - WaitingPower must be recorded through record_waiting(...) when explicit
     waiting, repair, blocking, or idle time is modeled.
   - TransitionEnergyPerEvent must be recorded through record_transition(...).
   - Do not invent a separate total energy formula.

9. Reliability:
   - A resource is reliability-capable only when builder_input provides both
     Availability and MeanTimeToRepair for that resource.
   - For reliability-capable resources, create target-specific
     baseline_availability_pct, baseline_mttr_s, mtbf_s, mttr_s, and
     ReliabilityController variables.
   - Construct ReliabilityController with mtbf_s and mttr_s, not availability_pct.
   - Reliability-capable stages must use reliability.reliable_timeout(...).
   - Non-reliability-capable stages must use plain env.timeout(...).

10. Demand and finished goods:
   - Demand is numerical settlement, not physical withdrawal from StoreFGI.
   - Demand must use FulfillmentTracker.register_demand(...).
   - Final good production must call fulfillment_tracker.record_finished_goods(...).
   - Backlog must come from FulfillmentTracker.
   - Produced Parts and Throughput must not be calculated from DeliveredQuantity.
   - Demand must never call StoreFGI.get(), StoreFGI.get(1), or any
     finished_goods_store.get(...).

11. Defects:
   - DefectRate controls defective branching at the configured defect source.
   - Defective parts must be counted by SinkDefects or equivalent CountingSink.
   - Defective parts must not continue to the good downstream path.
   - Defects KPI must not be hard-coded as zero.

12. WIP:
   - WIP must use periodic sampling.
   - WIP must include intermediate stores and active processing counters.
   - WIP must exclude raw sources, StoreFGI, SinkParts, and SinkDefects.
   - Do not hard-code WIP as 0.0 when executable stages or intermediate stores exist.
"""


OUTPUT_CONTRACT_RULES = """
Output contract rules:

1. run_simulation(seed) must return:
       build_result(kpis, stage_metrics)

2. The main reporting block must call:
       print_required_outputs(mean_kpis, bottleneck_counter)

3. Final output must include exactly these sections and fields:

       === Required KPI/output contract ===
       Produced Parts = ...
       Throughput = ...
       WIP = ...
       Energy = ...
       Defects = ...
       Backlog = ...
       === Bottleneck Frequency over runs ===
       Stage_XXX: N times

4. Final output must not print Ontology Observables.

5. The bottleneck section header must remain exactly:
       === Bottleneck Frequency over runs ===

   because optimizer.py parses model output using this header.
"""


INSPECTOR_RULES = """
Inspector repair rules:

Inspect and repair the generated code against:
- KG-derived ordered builder input
- runtime_config
- blueprint code
- required output contract

Reject and repair the code if:

Scenario coverage:
1. It implements a toy model instead of the provided scenario.
2. It omits executable process stages from builder_input.
3. It collapses distinct inventory nodes into one global buffer.

Parallel-stage rules:
4. It implements a parallel group as sequential member execution.
5. It launches multiple identical workers using only the parallel group id while
   ignoring the member ids listed in builder_input.
6. It reads ProcessingTime, WorkingPower, WaitingPower, Availability,
   MeanTimeToRepair, TransportLength, TransportSpeed, or DefectRate from the
   group id when those parameters are only defined on member resource ids.
7. It fails to launch one worker per parallel member.
8. It fails to preserve member identity in active_counters or stage_metrics.
9. It collapses all member metrics into only the group id without preserving
   member-level execution traces.

Demand and FGI:
10. It ignores demand_policies or does not use FulfillmentTracker.
11. It withdraws demand physically from StoreFGI.
12. It computes backlog as demand minus throughput.
13. It sets Produced Parts equal to DeliveredQuantity.
14. It calculates Throughput from DeliveredQuantity.

Defects:
15. It ignores defect_policies or lets defective parts continue downstream.
16. It hard-codes Defects, WIP, Energy, or Backlog.

Reliability:
17. It creates ReliabilityController for resources without reliability parameters.
18. It fails to create ReliabilityController for reliability-capable resources.
19. It constructs ReliabilityController with availability_pct instead of mtbf_s.
20. It uses plain env.timeout(...) for reliability-capable stages.
21. It fails to expose target-specific mtbf_s and mttr_s variables for
    reliability-capable resources.
22. It creates ReliabilityController, mtbf_s, or mttr_s only inside a generic
    parameter lookup function, instead of exposing target-specific variables in
    run_simulation(seed).

SimPy storage:
23. It uses simpy.Container anywhere in the material-flow network.
24. It mixes simpy.Store and simpy.Container in the material-flow network.
25. It calls get(...) with any argument on a material-flow store.
    Invalid examples:
        yield store.get(1)
        part = yield store.get(1)
        yield input_store.get(n)
        yield input_store.get(batch_size)
    Correct:
        part = yield input_store.get()
26. It uses numeric literals or numeric quantities as material-flow Store items.
    Invalid:
        yield output_store.put(1)
        yield output_store.put(amount)
    Correct:
        yield output_store.put(part)
    Source processes must create explicit part objects before putting them into
    a Store.
27. It creates compatibility logic that switches between Store and Container behavior.
28. It uses hasattr(..., "capacity") to decide whether to call get() or get(amount).
29. It defines custom put(), get(), _put(), or _get() methods containing yield.

Material-flow continuity:
30. It creates node_in and node_out stores for flow nodes but does not create an
    explicit process that transfers parts from node_in to node_out.
31. It routes parts into dst_in while the downstream stage or router waits on dst_out.
32. It creates any store that can receive parts but is never consumed by any process.
33. It creates any process that waits on a store that no upstream process can fill.
34. It creates generic routing for assembly input nodes that are already consumed
    directly by an AssemblyProcess.
35. It lets a generic router and an AssemblyProcess compete for the same input store.
36. It implements a parallel group using both shared group-boundary consumption
    and member-level flow_edges at the same time.
37. It ignores member-level flow_edges when those edges explicitly define
    upstream -> member and member -> downstream connectivity.
38. It launches parallel workers that all consume from the structural group input
    boundary even though member-level input edges exist.
39. It records only group-level metrics for a parallel group and loses
    member-level stage_metrics or active_counters.
40. It allows sources to continuously produce parts while the final-good stage is
    unreachable.
41. It produces valid-looking KPI output with Produced Parts equal to 0 while WIP
    is positive and demand/backlog is positive, unless the scenario explicitly
    represents a no-production case.
42. It contains inventory or buffer nodes with positive capacity that can fill up
    but cannot release parts to any downstream process.
43. It sends parts to StoreFGI without calling FulfillmentTracker.record_finished_goods(...)
    at the configured final-good completion point.
44. It calls FulfillmentTracker.record_finished_goods(...) from a stage that is
    not causally connected to the configured material-flow path.

WIP and output:
45. It fails to create WIP sampling when executable stages or buffers exist.
46. It includes raw sources, StoreFGI, SinkParts, or SinkDefects in WIP sampling.
47. It omits build_result(kpis, stage_metrics).
48. It omits print_required_outputs(mean_kpis, bottleneck_counter).
49. It changes or omits the required bottleneck section header:
       === Bottleneck Frequency over runs ===

Python source validity:
50. The returned code must be syntactically valid Python source code.
51. The returned code must be directly executable as a complete Python script.
52. The returned code must not contain pseudo-code, markdown fences, explanations,
    incomplete fragments, or partially repaired code.
53. All function calls, process registrations, helper definitions, loops,
    conditionals, indentation blocks, and imports must be valid Python syntax.
54. Use one consistent argument-passing style within each function call:
    either positional arguments only, or keyword arguments only after all
    positional arguments have already been provided.
55. Do not return code that would fail before simulation starts due to syntax,
    indentation, argument-ordering, or incomplete-expression errors.
"""

class ModelBuilder:
    def __init__(self, client: OpenAI):
        self.client = client

    def build(
        self,
        blueprint_code: str,
        builder_input: dict,
        runtime_config: dict,
        model: str = "o3-mini",
    ) -> str:
        builder_input_text = json.dumps(builder_input, indent=2, ensure_ascii=False)
        runtime_block = self._runtime_block(runtime_config)

        print("\nBuilder activated:")
        initial_model = self._call_builder(
            blueprint_code=blueprint_code,
            builder_input_text=builder_input_text,
            runtime_block=runtime_block,
            model=model,
        )

        print("\nInspector activated:")
        return self._call_inspector(
            initial_code=initial_model,
            blueprint_code=blueprint_code,
            builder_input_text=builder_input_text,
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
        builder_input_text: str,
        runtime_block: str,
        model: str,
    ) -> str:
        prompt = (
            "Generate one complete executable Python SimPy model from the KG-derived ordered builder input and blueprint.\n"
            "Return raw Python source code only. Do not include markdown fences or explanations.\n\n"
            "The generated model must implement the provided scenario, not an illustrative toy model.\n"
            f"{runtime_block}\n"
            f"{BUILDER_INPUT_RULES}\n"
            f"{TOPOLOGY_FLOW_RULES}\n"
            f"{SIMULATION_SEMANTIC_RULES}\n"
            f"{OUTPUT_CONTRACT_RULES}\n"
            "KG-derived ordered builder input:\n"
            f"```json\n{builder_input_text}\n```\n\n"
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
        builder_input_text: str,
        runtime_block: str,
        model: str,
    ) -> str:
        prompt = (
            "Inspect and repair the generated Python SimPy model against the KG-derived ordered builder input and blueprint contract.\n"
            "Return raw executable Python source code only. Do not include markdown fences or explanations.\n\n"
            f"{runtime_block}\n"
            f"{BUILDER_INPUT_RULES}\n"
            f"{TOPOLOGY_FLOW_RULES}\n"
            f"{SIMULATION_SEMANTIC_RULES}\n"
            f"{OUTPUT_CONTRACT_RULES}\n"
            f"{INSPECTOR_RULES}\n"
            "KG-derived ordered builder input:\n"
            f"```json\n{builder_input_text}\n```\n\n"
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
