import simpy
import random
import statistics
from collections import Counter


RANDOM_SEED = 11

# ---------------------------------------------------------------------
# RDF-derived simulation control
# Builder must fill these values from RDF:
# kg:simulationTimeS, kg:warmUpTimeS, kg:replications.
# ---------------------------------------------------------------------

SIM_TIME = None
WARM_UP = None
RUNS = None


# ---------------------------------------------------------------------
# Generic KPI helper functions
# Builder must use these helpers instead of inventing final KPI formulas.
# ---------------------------------------------------------------------

def mean_or_zero(values):
    return statistics.mean(values) if values else 0.0


def compute_effective_time_s(sim_time_s, warm_up_time_s):
    effective_time_s = float(sim_time_s) - float(warm_up_time_s)
    return max(effective_time_s, 0.0)


def compute_throughput(delivered_count, sim_time_s, warm_up_time_s):
    effective_time_s = compute_effective_time_s(sim_time_s, warm_up_time_s)
    if effective_time_s <= 0:
        return 0.0
    return float(delivered_count) / (effective_time_s / 3600.0)


def start_wip_sampling(env, stores, include_store_ids, sample_interval_s, wip_samples):
    def sample():
        while True:
            wip_samples.append(
                sum(len(stores[store_id].items) for store_id in include_store_ids)
            )
            yield env.timeout(sample_interval_s)

    env.process(sample())


def compute_average_wip(wip_samples):
    return mean_or_zero(wip_samples)


def build_kpis(
    produced_parts,
    delivered_count,
    wip_samples,
    energy_kwh,
    defects,
    backlog=None,
    sim_time_s=None,
    warm_up_time_s=None,
):
    throughput = compute_throughput(
        delivered_count=delivered_count,
        sim_time_s=sim_time_s,
        warm_up_time_s=warm_up_time_s,
    )

    kpis = {
        "Produced Parts": produced_parts,
        "Throughput": throughput,
        "WIP": compute_average_wip(wip_samples),
        "Energy": energy_kwh,
        "Defects": defects,
    }

    if backlog is not None:
        kpis["Backlog"] = backlog

    return kpis


# ---------------------------------------------------------------------
# Generic energy helper functions
# RDF EnergyModel and EnergyParameterFact values must be mapped to these.
# All returned energy values are in kJ unless explicitly converted to kWh.
# ---------------------------------------------------------------------

def state_based_energy_kj(
    working_power_kw,
    waiting_power_kw,
    working_time_s,
    waiting_time_s=0.0,
    blocked_time_s=0.0,
    setup_time_s=0.0,
    failed_time_s=0.0,
    waiting_for_resource_time_s=0.0,
):
    working_energy_kj = working_power_kw * working_time_s
    waiting_energy_kj = waiting_power_kw * (
        waiting_time_s
        + blocked_time_s
        + setup_time_s
        + failed_time_s
        + waiting_for_resource_time_s
    )

    return {
        "working_energy_kj": working_energy_kj,
        "waiting_energy_kj": waiting_energy_kj,
        "transition_energy_kj": 0.0,
        "total_energy_kj": working_energy_kj + waiting_energy_kj,
    }


def constant_power_energy_kj(
    power_kw,
    working_time_s=0.0,
    waiting_time_s=0.0,
    blocked_time_s=0.0,
    failed_time_s=0.0,
    waiting_for_resource_time_s=0.0,
    unplanned_time_s=0.0,
):
    total_time_s = (
        working_time_s
        + waiting_time_s
        + blocked_time_s
        + failed_time_s
        + waiting_for_resource_time_s
        + unplanned_time_s
    )

    return {
        "working_energy_kj": 0.0,
        "waiting_energy_kj": 0.0,
        "transition_energy_kj": 0.0,
        "total_energy_kj": power_kw * total_time_s,
    }


def transition_augmented_energy_kj(
    working_power_kw,
    waiting_power_kw,
    transition_energy_per_event,
    working_seconds,
    waiting_seconds,
    empty_to_working_transition_count,
):
    working_energy_kj = working_power_kw * working_seconds
    waiting_energy_kj = waiting_power_kw * waiting_seconds
    transition_energy_kj = transition_energy_per_event * empty_to_working_transition_count

    return {
        "working_energy_kj": working_energy_kj,
        "waiting_energy_kj": waiting_energy_kj,
        "transition_energy_kj": transition_energy_kj,
        "total_energy_kj": working_energy_kj + waiting_energy_kj + transition_energy_kj,
    }


def negligible_energy_kj():
    return {
        "working_energy_kj": 0.0,
        "waiting_energy_kj": 0.0,
        "transition_energy_kj": 0.0,
        "total_energy_kj": 0.0,
    }


def sum_energy_kj(energy_records):
    return sum(record.get("total_energy_kj", 0.0) for record in energy_records.values())


def kj_to_kwh(value_kj):
    return value_kj / 3600.0


def compute_total_energy_kwh(energy_records):
    return kj_to_kwh(sum_energy_kj(energy_records))


# ---------------------------------------------------------------------
# Demand / backlog helper functions
# Builder should use these helpers for scheduled demand fulfillment.
# ---------------------------------------------------------------------

def available_quantity(store):
    return len(store.items)


def take_from_store(store, quantity):
    delivered = min(len(store.items), int(quantity))
    events = [store.get() for _ in range(delivered)]
    return delivered, events


def update_backlog(existing_backlog, scheduled_quantity, delivered_quantity):
    unmet = max(float(scheduled_quantity) - float(delivered_quantity), 0.0)
    return existing_backlog + unmet


# ---------------------------------------------------------------------
# Bottleneck and output helpers
# Builder must preserve this section.
# ---------------------------------------------------------------------

def rank_bottlenecks_by_utilization(stage_metrics):
    ranked = sorted(
        stage_metrics.items(),
        key=lambda item: item[1].get("utilization", 0.0),
        reverse=True,
    )
    return [name for name, _ in ranked[:3]]


def print_required_outputs(mean_kpis, bottleneck_counter):
    print("Produced Parts =", mean_kpis.get("Produced Parts", 0.0))
    print("Throughput =", mean_kpis.get("Throughput", 0.0), "parts/hour")
    print("WIP =", mean_kpis.get("WIP", 0.0), "parts")
    print("Energy =", mean_kpis.get("Energy", 0.0), "kWh")
    print("Defects =", mean_kpis.get("Defects", 0.0))

    if "Backlog" in mean_kpis:
        print("Backlog =", mean_kpis.get("Backlog", 0.0))

    print("\n=== Bottleneck Frequency over runs ===")
    for name, count in bottleneck_counter.items():
        print(f"{name}: {count} times")


# ---------------------------------------------------------------------
# RDF-filled simulation body
#
# Builder must replace the body of run_simulation(seed) with executable
# SimPy code derived only from the RDF graph.
#
# Required return format:
#
# {
#     "kpis": {
#         "Produced Parts": ...,
#         "Throughput": ...,
#         "WIP": ...,
#         "Energy": ...,
#         "Defects": ...,
#         "Backlog": ... optional
#     },
#     "stage_metrics": {
#         "<RDF_resource_or_stage_id>": {
#             "working_time": ...,
#             "available_time": ...,
#             "processed_count": ...,
#             "utilization": ...
#         }
#     }
# }
#
# stage_metrics keys must be RDF-derived IDs. Do not invent shortened IDs.
# For a ParallelStage such as PG70, use the RDF stage ID PG70 or the RDF
# member IDs OP70_1, OP70_2, OP70_3. Do not invent OP70 if it is not an
# RDF target.
# ---------------------------------------------------------------------

def run_simulation(seed):
    random.seed(seed)
    env = simpy.Environment()

    # BEGIN_RDF_GENERATED_SIMULATION_BODY
    # Builder must replace this section with executable RDF-derived SimPy code.
    # Final generated code must not contain this marker.
    # Final generated code must not contain NotImplementedError.
    raise NotImplementedError("Builder must replace run_simulation() with RDF-derived simulation code.")
    # END_RDF_GENERATED_SIMULATION_BODY


# ---------------------------------------------------------------------
# Main replication loop
# Builder and Adapter must preserve this structure.
# ---------------------------------------------------------------------

if __name__ == "__main__":
    run_kpis = []
    bottleneck_results = []

    for i in range(int(RUNS)):
        seed = RANDOM_SEED + i
        result = run_simulation(seed)

        run_kpis.append(result["kpis"])

        top_bottlenecks = rank_bottlenecks_by_utilization(result["stage_metrics"])
        for name in top_bottlenecks:
            bottleneck_results.append(name)

    all_kpi_keys = sorted({key for kpi in run_kpis for key in kpi.keys()})
    mean_kpis = {
        key: mean_or_zero([kpi.get(key, 0.0) for kpi in run_kpis])
        for key in all_kpi_keys
    }

    bottleneck_counter = Counter(bottleneck_results)
    print_required_outputs(mean_kpis, bottleneck_counter)