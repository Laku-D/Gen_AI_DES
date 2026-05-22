"""
Blueprint utilization_rdf.py

Clean RDF-grounded SimPy blueprint.

Boundary:
- RDF / ontology facts are used by the Builder to generate the model.
- This blueprint defines the simulation accounting helpers and the final output contract.
- Internal observables may be used to calculate KPIs, but they are not printed in the final KPI report.

Demand / FGI semantics:
- StoreFGI may exist as a physical/debug final sink after OP130.
- DemandNode is an accounting process, not a production-flow process.
- Demand must not consume StoreFGI with SimPy get() calls.
- FGILevel, ProducedQuantity, DeliveredQuantity, BacklogLevel, and LostSalesQuantity are numerical states in FulfillmentTracker.
- Produced Parts and Throughput must come from ProducedQuantity / OP130 completion count, not from DeliveredQuantity.

Required KPI/output contract:
=== Required KPI/output contract ===
Produced Parts = ...
Throughput = ...
WIP = ...
Energy = ...
Defects = ...
Backlog = ...

=== Bottleneck Frequency over runs ===
Stage_XXX: N times
"""

from collections import Counter
import random
import simpy


# Builder must set these from scenario JSON, not from RDF.
SIM_TIME = 0
WARM_UP = 0
RUNS = 1


def energy_kj(power_kw, duration_s):
    """FACTS-style state energy: kW * s = kJ."""
    return float(power_kw) * float(duration_s)


def event_energy_kj(energy_kj_per_event, event_count):
    """Transition energy: kJ/event * events = kJ."""
    return float(energy_kj_per_event) * float(event_count)


def kj_to_kwh(energy_kj_value):
    return float(energy_kj_value) / 3600.0


def effective_time_s():
    return max(float(SIM_TIME - WARM_UP), 1.0)


def compute_throughput(produced_parts, time_s=None):
    """Throughput in parts/hour, following the Nils-style reporting convention."""
    if time_s is None:
        time_s = effective_time_s()
    return float(produced_parts) / max(float(time_s), 1.0) * 3600.0


def build_energy_observables(working_kj=0.0, waiting_kj=0.0, transition_kj=0.0):
    """Internal energy accounting in kJ."""
    working_kj = float(working_kj)
    waiting_kj = float(waiting_kj)
    transition_kj = float(transition_kj)
    return {
        "WorkingEnergyConsumption": working_kj,
        "WaitingEnergyConsumption": waiting_kj,
        "TransitionEnergyConsumption": transition_kj,
        "TotalEnergyConsumption": working_kj + waiting_kj + transition_kj,
    }

class EnergyTracker:
    """
    Numerical energy accounting for generated SimPy stages.

    Energy units:
    - working / waiting power: kW
    - duration: seconds
    - accumulated energy: kJ, because kW * s = kJ
    """

    def __init__(self):
        self.working_kj = 0.0
        self.waiting_kj = 0.0
        self.transition_kj = 0.0

    def record_working(self, power_kw, duration_s):
        self.working_kj += energy_kj(power_kw, duration_s)

    def record_waiting(self, power_kw, duration_s):
        self.waiting_kj += energy_kj(power_kw, duration_s)

    def record_transition(self, energy_kj_per_event, event_count=1.0):
        self.transition_kj += event_energy_kj(energy_kj_per_event, event_count)

    def observables(self):
        return build_energy_observables(
            working_kj=self.working_kj,
            waiting_kj=self.waiting_kj,
            transition_kj=self.transition_kj,
        )

def availability_to_mtbf_s(availability_pct, mttr_s):
    """
    Convert availability and MTTR into MTBF.

    Availability relation:
        A = MTBF / (MTBF + MTTR)

    Therefore:
        MTBF = A * MTTR / (1 - A)
    """
    availability = float(availability_pct) / 100.0
    mttr_s = float(mttr_s)

    if availability >= 1.0:
        return float("inf")
    if availability <= 0.0:
        return 0.0
    if mttr_s <= 0.0:
        return float("inf")

    return availability * mttr_s / (1.0 - availability)


class ReliabilityController:
    """
    Nils-style stochastic reliability controller for RDF-generated stages.

    Runtime semantics:
    - mtbf_s controls how frequently failures occur.
    - mttr_s controls how long repairs take.
    - Productive work only advances while the resource is up.

    The baseline model may derive mtbf_s from availability_pct and baseline mttr_s.
    After initialization, mtbf_s and mttr_s are independent runtime variables.
    """

    def __init__(self, env, name, mtbf_s=float("inf"), mttr_s=0.0):
        self.env = env
        self.name = str(name)
        self.mtbf_s = float(mtbf_s)
        self.mttr_s = float(mttr_s)

        self.is_up = True
        self.failure_count = 0.0
        self.failed_time_total = 0.0

        if self.mtbf_s != float("inf") and self.mtbf_s > 0.0 and self.mttr_s > 0.0:
            self.env.process(self._breakdown_cycle())

    def _breakdown_cycle(self):
        while True:
            time_to_failure = random.expovariate(1.0 / self.mtbf_s)
            yield self.env.timeout(time_to_failure)

            self.is_up = False
            self.failure_count += 1.0

            repair_time = random.expovariate(1.0 / self.mttr_s)
            yield self.env.timeout(repair_time)

            self.failed_time_total += repair_time
            self.is_up = True

    def reliable_timeout(self, duration_s, step_s=1.0):
        """
        Execute productive work while respecting stochastic breakdown state.

        Productive work progresses only when the resource is up.
        When the resource is down, simulation time advances but productive work does not.
        """
        remaining = float(duration_s)
        step_s = float(step_s)

        while remaining > 0.0:
            if not self.is_up:
                yield self.env.timeout(step_s)
                continue

            dt = min(step_s, remaining)
            yield self.env.timeout(dt)
            remaining -= dt

class FulfillmentTracker:
    """
    Numerical FGI, demand, delivery, backlog, and lost-sales accounting.

    This class is the authoritative state holder for FGI/demand accounting.
    StoreFGI may exist as a physical/debug final sink, but demand settlement must
    not consume StoreFGI items or inspect StoreFGI.level/items.
    """

    def __init__(self, variants, fgi_capacity=float("inf")):
        self.fgi_capacity = float(fgi_capacity)
        self.state = {
            str(variant): {
                "FGILevel": 0.0,
                "BacklogLevel": 0.0,
                "DeliveredQuantity": 0.0,
                "TotalDemandQuantity": 0.0,
                "LostSalesQuantity": 0.0,
                "ProducedQuantity": 0.0,
            }
            for variant in variants
        }

    def ensure_variant(self, variant):
        variant = str(variant)
        if variant not in self.state:
            self.state[variant] = {
                "FGILevel": 0.0,
                "BacklogLevel": 0.0,
                "DeliveredQuantity": 0.0,
                "TotalDemandQuantity": 0.0,
                "LostSalesQuantity": 0.0,
                "ProducedQuantity": 0.0,
            }
        return self.state[variant]

    def fgi_level(self, variant="default"):
        state = self.ensure_variant(variant)
        return float(state["FGILevel"])

    def fgi_free_capacity(self, variant="default"):
        return max(self.fgi_capacity - self.fgi_level(variant), 0.0)

    def record_finished_goods(self, variant="default", quantity=1.0):
        """
        Record completed production entering numerical FGI.

        Builder should call this when the final good-production stage completes,
        e.g. after OP130 finishes a good part.
        """
        state = self.ensure_variant(variant)
        quantity = float(quantity)

        accepted = min(quantity, self.fgi_free_capacity(variant))
        state["FGILevel"] += accepted
        state["ProducedQuantity"] += accepted

        overflow = quantity - accepted
        return accepted, overflow

    def register_demand(self, variant="default", quantity=0.0, backlog_allowed=True):
        """
        Periodic numerical demand settlement.

        This does not consume SimPy Store items and does not block production.
        """
        state = self.ensure_variant(variant)
        quantity = float(quantity)

        state["TotalDemandQuantity"] += quantity

        delivered = min(quantity, state["FGILevel"])
        state["FGILevel"] -= delivered
        state["DeliveredQuantity"] += delivered

        remaining = quantity - delivered
        if remaining > 0:
            if backlog_allowed:
                state["BacklogLevel"] += remaining
            else:
                state["LostSalesQuantity"] += remaining

        return delivered, remaining

    def totals(self):
        keys = (
            "FGILevel",
            "BacklogLevel",
            "DeliveredQuantity",
            "TotalDemandQuantity",
            "LostSalesQuantity",
            "ProducedQuantity",
        )
        return {
            key: sum(float(state.get(key, 0.0)) for state in self.state.values())
            for key in keys
        }

class CountingSink:
    """
    Numerical terminal sink for delivered parts, defects, or other terminal counts.

    This is an accounting sink, not a production-flow buffer.
    It should be used for terminal sinks such as:
    - SinkParts: fulfilled customer demand / delivered quantity
    - SinkDefects: defective output from OP100
    """

    def __init__(self, name):
        self.name = str(name)
        self.count = 0.0

    def record(self, quantity=1.0):
        self.count += float(quantity)
        return self.count

    def value(self):
        return float(self.count)

def demand_process(
    env,
    demand_interval,
    demand_quantity,
    tracker,
    variant="default",
    backlog_allowed=True,
    sink_parts_counter=None,
):
    """
    Numerical demand settlement process.

    DemandNode is not a production-flow process.
    It must not consume StoreFGI with get(), inspect StoreFGI.level, or move
    individual objects from StoreFGI to SinkParts.
    """
    yield env.timeout(WARM_UP)

    while env.now < SIM_TIME:
        delivered, _ = tracker.register_demand(
            variant=variant,
            quantity=demand_quantity,
            backlog_allowed=backlog_allowed,
        )

        if sink_parts_counter is not None:
            if hasattr(sink_parts_counter, "record"):
                sink_parts_counter.record(delivered)
            else:
                sink_parts_counter[0] += float(delivered)

        yield env.timeout(demand_interval)


def wait_for_fgi_capacity(env, tracker, variant="default", quantity=1.0, poll_interval=1.0):
    """
    Optional helper if numerical FGI capacity should block final production.

    Use only when FGI capacity is intended to constrain OP130 completion.
    """
    quantity = float(quantity)
    while tracker.fgi_free_capacity(variant) < quantity:
        yield env.timeout(poll_interval)


def make_stage_metrics(stage_names):
    return {
        str(name): {
            "processed_count": 0.0,
            "busy_time": 0.0,
        }
        for name in stage_names
    }


def record_stage_completion(stage_metrics, stage_name, busy_time_s, quantity=1.0):
    if stage_name not in stage_metrics:
        stage_metrics[stage_name] = {"processed_count": 0.0, "busy_time": 0.0}
    stage_metrics[stage_name]["processed_count"] += float(quantity)
    stage_metrics[stage_name]["busy_time"] += float(busy_time_s)


def store_level(store):
    """
    Return current level for Store-like or Container-like objects.

    - simpy.Store: len(store.items)
    - simpy.Container: store.level
    """
    if hasattr(store, "items"):
        return float(len(store.items))
    if hasattr(store, "level"):
        return float(store.level)
    return 0.0


def active_count(active_counters):
    """
    Sum active processing counters.

    The Builder should maintain active counters for executable stages.
    Recommended format:
        active_counters = {
            "OP10": [0],
            "OP20": [0],
            ...
        }
    """
    if not active_counters:
        return 0.0

    total = 0.0
    for value in active_counters.values():
        if isinstance(value, list):
            total += float(value[0])
        else:
            total += float(value)
    return total


def start_wip_sampling():
    return []


def sample_wip_process(
    env,
    wip_samples,
    inventory_stores,
    active_counters=None,
    sample_interval_s=60.0,
):
    """
    Periodically sample average WIP.

    WIP should include intermediate buffers, handoff stores, and active processing parts.
    It should exclude raw source stores, StoreFGI, SinkParts, and SinkDefects.
    """
    yield env.timeout(WARM_UP)

    while env.now < SIM_TIME:
        current_wip = sum(store_level(store) for store in inventory_stores)
        current_wip += active_count(active_counters)
        wip_samples.append(current_wip)
        yield env.timeout(sample_interval_s)


def compute_average_wip(wip_samples):
    if not wip_samples:
        return 0.0
    return sum(float(value) for value in wip_samples) / len(wip_samples)


def rank_bottlenecks_by_utilization(stage_metrics, top_n=3, time_s=None):
    if time_s is None:
        time_s = effective_time_s()

    ranked = []
    for stage_name, metrics in (stage_metrics or {}).items():
        utilization = float(metrics.get("busy_time", 0.0)) / max(float(time_s), 1.0)
        ranked.append((stage_name, utilization))

    ranked.sort(key=lambda item: item[1], reverse=True)
    return ranked[:top_n] if top_n else ranked


def build_observables(energy=None, fulfillment=None):
    """Internal observable bundle used for KPI calculation; not printed in the final report."""
    values = {}
    values.update(energy or build_energy_observables())
    values.update(fulfillment or {
        "FGILevel": 0.0,
        "BacklogLevel": 0.0,
        "DeliveredQuantity": 0.0,
        "TotalDemandQuantity": 0.0,
        "LostSalesQuantity": 0.0,
        "ProducedQuantity": 0.0,
    })
    return values


def build_kpis(observables, produced_parts=None, wip=0.0, defects=0.0):
    """Build the final parser-compatible KPI fields."""
    if produced_parts is None:
        produced_parts = float(observables.get("ProducedQuantity", 0.0))
    else:
        produced_parts = float(produced_parts)

    return {
        "Produced Parts": produced_parts,
        "Throughput": compute_throughput(produced_parts),
        "WIP": float(wip),
        "Energy": kj_to_kwh(float(observables.get("TotalEnergyConsumption", 0.0))),
        "Defects": float(defects),
        "Backlog": float(observables.get("BacklogLevel", 0.0)),
    }


def build_result(kpis, stage_metrics=None):
    return {
        "kpis": kpis,
        "stage_metrics": stage_metrics or {},
    }


def average_numeric_dict(dicts):
    keys = set().union(*(d.keys() for d in dicts)) if dicts else set()
    return {
        key: sum(float(d.get(key, 0.0)) for d in dicts) / len(dicts)
        for key in keys
    }


def build_bottleneck_counter(results, top_n=3):
    names = []
    for result in results:
        top_stages = rank_bottlenecks_by_utilization(result.get("stage_metrics", {}), top_n=top_n)
        names.extend(stage for stage, _ in top_stages)
    return Counter(names)


def print_required_outputs(kpis, bottleneck_counter):
    print("=== Required KPI/output contract ===")
    print(f"Produced Parts = {kpis.get('Produced Parts', 0.0)}")
    print(f"Throughput = {kpis.get('Throughput', 0.0)}")
    print(f"WIP = {kpis.get('WIP', 0.0)}")
    print(f"Energy = {kpis.get('Energy', 0.0)}")
    print(f"Defects = {kpis.get('Defects', 0.0)}")
    print(f"Backlog = {kpis.get('Backlog', 0.0)}")

    print("=== Bottleneck Frequency over runs ===")
    for stage, count in bottleneck_counter.items():
        print(f"{stage}: {count} times")


def run_simulation(seed=0):
    """
    Builder must replace this placeholder with the RDF-grounded SimPy model.

    1.Required production/demand semantics:
    - OP130 completion records finished goods through:
          fulfillment_tracker.record_finished_goods("default", quantity=1.0)

    - StoreFGI may optionally exist as a physical/debug final sink:
          yield StoreFGI.put(part)
      but demand must not consume StoreFGI.

    - Demand is numerical settlement only:
          tracker.register_demand(...)

    - Demand must not call StoreFGI.get(...).
    - Demand must not access StoreFGI.level or StoreFGI.items.
    - Produced Parts and Throughput must be based on ProducedQuantity / OP130 completions,
      not DeliveredQuantity.

    2.Terminal accounting sink semantics:
    - Terminal accounting sinks should use CountingSink:
          SinkParts = CountingSink("SinkParts")
          SinkDefects = CountingSink("SinkDefects")

    - SinkParts records fulfilled customer demand:
          SinkParts.record(delivered)

    - SinkDefects records defective output from OP100:
          SinkDefects.record(1.0)

    - SinkDefects must receive only the defective branch from OP100.
    - Good output from OP100 must continue to OP110.
    - Defective parts must not silently disappear through pass.
    - Defective parts must not be forwarded to the good downstream path.

    3.Required energy semantics:
    - Create one EnergyTracker per simulation run:
          energy_tracker = EnergyTracker()

    - For every executable processing or transport stage, accumulate working energy:
          energy_tracker.record_working(working_power_kw, busy_time_s)

    - If waiting/idle time is explicitly modeled, accumulate waiting energy:
          energy_tracker.record_waiting(waiting_power_kw, waiting_time_s)

    - If TransitionEnergyPerEvent exists, accumulate transition energy:
          energy_tracker.record_transition(transition_energy_kj_per_event, event_count=1.0)

    - At KPI calculation time:
          energy = energy_tracker.observables()
          observables = build_observables(energy=energy, fulfillment=fulfillment_totals)

    4.Required reliability / downtime semantics:
    - A Resource is reliability-capable only if the RDF graph contains both:
        Availability
        MeanTimeToRepair

    - Baseline initialization must derive mtbf_s once from availability_pct and baseline mttr_s:
        OP10_baseline_availability_pct = 92.0
        OP10_baseline_mttr_s = 85.0
        OP10_mtbf_s = availability_to_mtbf_s(
            OP10_baseline_availability_pct,
            OP10_baseline_mttr_s,
        )
        OP10_mttr_s = OP10_baseline_mttr_s

    - For each reliability-capable Resource, create a ReliabilityController using mtbf_s and mttr_s:
        OP10_reliability = ReliabilityController(
            env,
            "OP10",
            mtbf_s=OP10_mtbf_s,
            mttr_s=OP10_mttr_s,
        )

    - For reliability-capable processing, transport, assembly, and parallel-stage work, use:
        yield env.process(OP10_reliability.reliable_timeout(processing_time))

    - For non-reliability-capable stages, use plain:
        yield env.timeout(processing_time)

    - Stage elapsed time must include repair delay:
        start = env.now
        yield env.process(reliability.reliable_timeout(duration_s))
        elapsed = env.now - start
        record_stage_completion(stage_metrics, stage_name, elapsed)

    - Working energy should use the productive duration.
    Repair/waiting energy may be tracked separately if WaitingPower is available.

    - decrease_down_time actions must modify only the target mttr_s value.
    - increase_availability actions must modify only the target mtbf_s value.
    - Neither action may recompute mtbf_s from a modified mttr_s.
    
    5.Required WIP semantics:
    - WIP must follow the Nils-style periodic sampling approach.
    - Create WIP samples once per simulation run:
          wip_samples = start_wip_sampling()

    - Maintain active counters for executable stages:
          active_counters = {"OP10": [0], "OP20": [0], ...}

    - A stage must increment its active counter when a part starts processing
      and decrement it when processing finishes.

    - Start WIP sampling before env.run(...):
          env.process(sample_wip_process(
              env,
              wip_samples,
              inventory_stores=[...],
              active_counters=active_counters,
              sample_interval_s=60.0,
          ))

    - inventory_stores must include intermediate WIP buffers and handoff stores.
      It must exclude SourceParts, SourceCarbonFiberStripes, StoreFGI, SinkParts, and SinkDefects.

    - At KPI calculation time:
          avg_wip = compute_average_wip(wip_samples)
          kpis = build_kpis(..., wip=avg_wip, ...)

    Required return:
        build_result(kpis, stage_metrics)
    """
    
    random.seed(seed)
    env = simpy.Environment()

    energy_tracker = EnergyTracker()
    SinkDefects = CountingSink("SinkDefects")
    fulfillment_tracker = FulfillmentTracker(variants=["default"])
    wip_samples = start_wip_sampling()
    active_counters = {}

    env.run(until=SIM_TIME)

    avg_wip = compute_average_wip(wip_samples)
    energy = energy_tracker.observables()
    fulfillment = fulfillment_tracker.totals()
    observables = build_observables(energy=energy, fulfillment=fulfillment)

    kpis = build_kpis(
        observables=observables,
        produced_parts=None,
        wip=avg_wip,
        defects=SinkDefects.value(),
    )

    return build_result(kpis, stage_metrics={})


if __name__ == "__main__":
    results = [run_simulation(seed=i) for i in range(RUNS)]
    mean_kpis = average_numeric_dict([result["kpis"] for result in results])
    bottleneck_counter = build_bottleneck_counter(results, top_n=3)
    print_required_outputs(mean_kpis, bottleneck_counter)
