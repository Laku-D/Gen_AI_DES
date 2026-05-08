from pathlib import Path

from openai import OpenAI


PROCESS_STAGE_MODELING_RULES = """
Process-stage mapping rules:

The RDF graph defines stage execution through StageStructureType and StageProcessType.

1. StageStructureType:
- AtomicStage is one logical processing unit.
- ParallelStage is one logical process step implemented by multiple member resources.
- A ParallelStage must be implemented as shared-queue work sharing.
- Each work item must be processed by exactly one available parallel member.
- Do not duplicate one work item across all parallel members.

2. StageProcessType:
- OperationProcess consumes one input item, processes it, and produces one output item.
- TransportProcess consumes one input item, delays it, and produces one output item.
- If TransportLength and TransportSpeed exist, transport_time_s = length_m / speed_m_s.
- AssemblyProcess synchronously consumes one item from each required predecessor input before processing starts.
- AssemblyProcess must not be implemented as an OR-merge.
- Auxiliary material inputs of an AssemblyProcess must not continue downstream as independent main products.
- DisassemblyProcess may produce multiple outputs only if the RDF graph explicitly defines that structure.

Use RDF predecessors and successors to determine inputs and outputs.
Do not infer routing from object names.
"""


INVENTORY_NODE_MODELING_RULES = """
Inventory mapping rules:

Every RDF InventoryNode with a StorageCapacity fact must be implemented as finite-capacity storage using the RDF baseline value.

Do not invent arbitrary capacities when RDF StorageCapacity exists.
Do not infer capacity from object names, node position, or informal labels.

kg:isLocked controls later optimization mutability only.
It does not change the baseline value used by the Builder.
"""


DEMAND_POLICY_MODELING_RULES = """
Demand mapping rules:

Implement DemandNode behavior as scheduled demand events derived from RDF DemandPolicy.
Use demand_interval_s and DemandParameterFacts for scheduled demand quantities.

Demand must be fulfilled from the RDF fulfilledFrom node and delivered to the RDF deliveredTo node.

If backlog_allowed is true, unmet demand must be accumulated as backlog.
If must_eventually_fulfill is true, later inventory must be used to reduce existing backlog.

Do not implement demand as continuous polling.
Do not count unmet backlog as produced or delivered.

Use the RDF-only blueprint KPI helpers when reporting Produced Parts, Throughput, WIP, Energy, Defects, and Backlog.
"""


ENERGY_KPI_MODELING_RULES = """
Energy and KPI mapping rules:

Use the KPI and energy helper functions provided by the RDF-only utilization blueprint.

The Builder must map RDF EnergyModel classes and EnergyParameterFact values to the blueprint helper functions.
Do not invent a separate final KPI formula.

run_simulation(seed) must return:
{
    "kpis": {...},
    "stage_metrics": {...}
}

Use build_kpis() to construct the KPI dictionary.
Use compute_throughput() for Throughput.
Use start_wip_sampling() and compute_average_wip() for WIP.
Use compute_total_energy_kwh() for final Energy.
Use print_required_outputs() for final stdout output.

Do not remove:
- build_kpis()
- compute_throughput()
- start_wip_sampling()
- compute_average_wip()
- compute_total_energy_kwh()
- print_required_outputs()
- rank_bottlenecks_by_utilization()
- the marker: === Bottleneck Frequency over runs ===

Energy values must be based on runtime state durations, event counts, and RDF EnergyModel / EnergyParameterFact values.
Do not print placeholder Energy.
"""


INSPECTOR_PROCESS_STAGE_RULES = """
Process-stage inspection rules:

Reject and repair the code if:
1. AssemblyProcess is implemented as an OR-merge or generic merger.
2. AssemblyProcess starts work after receiving only one required predecessor input.
3. Auxiliary material can continue downstream as an independent main product after assembly.
4. ParallelStage duplicates the same item across multiple members.
5. ParallelStage is implemented as a sequential chain instead of shared-queue work sharing.
6. InventoryNode capacity ignores RDF StorageCapacity.
7. TransportProcess ignores RDF TransportLength and TransportSpeed when both exist.
"""


INSPECTOR_DEMAND_RULES = """
Demand inspection rules:

Reject and repair the code if:
1. Demand is implemented as continuous polling instead of scheduled DemandPolicy events.
2. Unmet demand disappears instead of becoming backlog when backlog_allowed is true.
3. must_eventually_fulfill is true but backlog is never reduced by later inventory.
4. Demand fulfillment ignores RDF fulfilledFrom or deliveredTo.
5. Variant-specific demand facts exist but variant identity is lost.
6. Produced Parts includes unmet backlog.
"""


INSPECTOR_ENERGY_RULES = """
Energy and KPI inspection rules:

Reject and repair the code if:
1. The generated model does not use the RDF-only blueprint KPI helpers.
2. WIP is computed as a final inventory snapshot instead of sampled average WIP.
3. Final Energy is computed with an ad-hoc formula outside compute_total_energy_kwh().
4. Final output does not use print_required_outputs().
5. The bottleneck marker is missing:
   === Bottleneck Frequency over runs ===
6. Energy is a placeholder unrelated to runtime state durations, event counts, or RDF EnergyModel facts.
"""


class ModelBuilder:
    def __init__(self, client: OpenAI):
        self.client = client

    def build(
        self,
        blueprint_code,
        data_graph_path,
        manual_note="",
        model="o3-mini",
    ):
        rdf_graph_text = self._read_rdf_graph(data_graph_path)

        print("\nBuilder activated:")
        initial_model = self._builder(
            blueprint_code=blueprint_code,
            rdf_graph_text=rdf_graph_text,
            manual_note=manual_note,
            model=model,
        )

        print("\nInspector activated:")
        return self._inspector(
            initial_code=initial_model,
            rdf_graph_text=rdf_graph_text,
            manual_note=manual_note,
            model=model,
        )

    def _read_rdf_graph(self, data_graph_path):
        if not data_graph_path:
            raise ValueError("data_graph_path is required for RDF-only builder.")

        path = Path(data_graph_path)

        if not path.exists():
            raise FileNotFoundError(f"RDF graph not found: {path}")

        return path.read_text(encoding="utf-8")

    def _optional_block(self, title, content):
        text = "" if content is None else str(content).strip()
        return "" if not text else f"{title}:\n\n{text}\n\n"

    def _builder(
        self,
        blueprint_code,
        rdf_graph_text,
        manual_note,
        model="o3-mini",
    ):
        manual_note_block = self._optional_block("Manual note", manual_note)

        prompt = (
            "Adapt the provided RDF-only Python blueprint into an executable SimPy model using the RDF graph.\n"
            "Preserve the blueprint structure, helper functions, main replication loop, KPI output format, and bottleneck output format.\n"
            "Fill only the RDF-derived simulation logic inside run_simulation(seed).\n"
            "The RDF graph in Turtle format is the only authoritative scenario specification.\n"
            "Use only RDF triples as the source of truth for topology, resources, process stages, parameters, simulation control, demand, defects, and calendars.\n"
            "Use kg:feedsInto as the routing graph. Preserve every intermediate node. Do not infer, shortcut, or invent routes from object names.\n"
            "Use kg:simulationTimeS, kg:warmUpTimeS, and kg:replications to define SIM_TIME, WARM_UP, and RUNS.\n"
            "Use kg:hasStageProcessType to determine OperationProcess, AssemblyProcess, TransportProcess, and DisassemblyProcess behavior.\n"
            "Do not remove or rename run_simulation(), build_kpis(), compute_throughput(), start_wip_sampling(), compute_average_wip(), compute_total_energy_kwh(), print_required_outputs(), or rank_bottlenecks_by_utilization().\n"
            "Do not remove the exact output marker: === Bottleneck Frequency over runs ===\n"
            f"{PROCESS_STAGE_MODELING_RULES}\n"
            f"{INVENTORY_NODE_MODELING_RULES}\n"
            f"{DEMAND_POLICY_MODELING_RULES}\n"
            f"{ENERGY_KPI_MODELING_RULES}\n"
            "Use production calendar triples for production availability windows.\n"
            "Use defect policy triples for defect routing.\n"
            "Bottleneck and stage_metrics identifiers must be RDF-derived Resource IDs or ProcessStage IDs. Do not invent shortened or normalized IDs.\n"
            "For ParallelStage targets, use the RDF stage id or the RDF member ids. Do not invent a shortened id such as OP70 when the RDF graph contains PG70 and OP70_1, OP70_2, OP70_3.\n"
            "run_simulation(seed) must use build_kpis() to construct the returned KPI dictionary.\n"
            "WIP must use start_wip_sampling() and compute_average_wip(). Do not compute WIP as a final inventory snapshot.\n"
            "Final Energy must use compute_total_energy_kwh(). Do not invent a separate final Energy formula.\n"
            "Return raw executable Python source code only. Do not include markdown fences, explanations, introductions, or text outside the code.\n\n"
            f"RDF graph:\n\n```turtle\n{rdf_graph_text}\n```\n\n"
            f"Blueprint code:\n\n```python\n{blueprint_code}\n```\n\n"
            f"{manual_note_block}"
        )

        resp = self.client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
        )

        content = resp.choices[0].message.content
        if not content:
            raise RuntimeError("No completion was returned.")

        return content

    def _inspector(
        self,
        initial_code,
        rdf_graph_text,
        manual_note,
        model="o3-mini",
    ):
        manual_note_block = self._optional_block("Manual note", manual_note)

        prompt = (
            "Inspect and repair the Python SimPy model against the RDF graph and the RDF-only blueprint interface.\n"
            "The RDF graph in Turtle format is the only authoritative scenario reference.\n"
            "Preserve run_simulation(), build_kpis(), compute_throughput(), start_wip_sampling(), compute_average_wip(), compute_total_energy_kwh(), print_required_outputs(), rank_bottlenecks_by_utilization(), the main replication loop, and the exact marker: === Bottleneck Frequency over runs ===\n"
            "Check routing against kg:feedsInto.\n"
            "Check process behavior against kg:hasStageProcessType.\n"
            f"{PROCESS_STAGE_MODELING_RULES}\n"
            f"{INSPECTOR_PROCESS_STAGE_RULES}\n"
            f"{INVENTORY_NODE_MODELING_RULES}\n"
            f"{DEMAND_POLICY_MODELING_RULES}\n"
            f"{INSPECTOR_DEMAND_RULES}\n"
            f"{ENERGY_KPI_MODELING_RULES}\n"
            f"{INSPECTOR_ENERGY_RULES}\n"
            "Check resource parameters against RDF parameter facts.\n"
            "Check SIM_TIME, WARM_UP, and RUNS against simulation control triples.\n"
            "Check demand against demand policy and demand interval triples.\n"
            "Check calendar behavior against production calendar triples.\n"
            "Check defect routing against defect policy triples.\n"
            "If the code bypasses RDF nodes, invents routes, creates self-loops not present in RDF, uses wrong runtime values, invents arbitrary capacities, computes WIP as a final inventory snapshot, computes final Energy outside compute_total_energy_kwh(), removes KPI helper functions, removes the bottleneck marker, or leaves blueprint placeholders, repair it.\n"
            "Return raw executable Python source code only. Do not include markdown fences, explanations, introductions, or text outside the code.\n\n"
            f"RDF graph:\n\n```turtle\n{rdf_graph_text}\n```\n\n"
            f"Python code to inspect:\n\n```python\n{initial_code}\n```\n\n"
            f"{manual_note_block}"
        )

        resp = self.client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
        )

        content = resp.choices[0].message.content
        if not content:
            raise RuntimeError("No completion was returned.")

        return content