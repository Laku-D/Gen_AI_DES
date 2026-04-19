import simpy
import random
import statistics
from collections import Counter

RANDOM_SEED = 11
SIM_TIME = 3600 * 24 * 7  # Simulation time: 7 days

def buffer_transport(env, raw_store, delayed_store, delay):
    #Continuously move parts from raw_store to delayed_store after a delay.
    while True:
        part = yield raw_store.get()   # Get part immediately when available
        yield env.timeout(delay)       # Enforce minimum delay
        yield delayed_store.put(part)  # Then make it available downstream

def production_wait_time(now):
    #0 = Monday 00:00
    #returns the number of seconds to wait until production is allowed.
    day = int((now // 86400) % 7)
    time_of_day = now % 86400
    # For weekdays (Mon-Fri) a stop is between 16:00 and 24:00.
    if day in [0,1,2,3,4]:
        stop_start = 61200   # 16:00
        stop_end   = 86400   # 24:00
        if stop_start <= time_of_day < stop_end:
            return stop_end - time_of_day
        else:
            return 0
    # Weekends: production allowed continuously.
    else:
        return 0
    
def splitter(env, input_store, out1, out2):
    toggle = 0
    while True:
        part = yield input_store.get()
        first, second = (out1, out2) if toggle == 0 else (out2, out1)
        if len(first.items) < first.capacity:
            yield first.put(part)
            toggle ^= 1          # alternate only when first choice worked
        else:
            yield second.put(part)

def forwarder(env, src, dst):
    while True:
        part = yield src.get()
        yield dst.put(part)

def merger(env, a, b, out):
    env.process(forwarder(env, a, out))
    env.process(forwarder(env, b, out))
    yield env.event()



class Machine:
    def __init__(self, env, name, input_buffer, output_buffer, process_time,
                 availability, mttr, working_power, waiting_power, defect_rate = None, defect_sink = None, capacity=1):
        """
        :param env: SimPy environment.
        :param name: Machine name.
        :param input_buffer: Input channel (simpy.Store).
        :param output_buffer: Output channel (simpy.Store).
        :param process_time: Constant processing time.
        :param availability: Percentage availability (below 100 may trigger breakdowns).
        :param mttr: Mean time to repair.
        :param working_power: Power consumption (per sec) while processing.
        :param waiting_power: Power consumption (per sec) when idle.
        :param capacity: Concurrency level.
        """

        self.env = env
        self.name = name
        self.input_buffer = input_buffer
        self.output_buffer = output_buffer
        self.process_time = process_time
        self.availability = availability
        self.mttr = mttr
        self.defect_rate = defect_rate
        self.defect_sink = defect_sink
        self.working_power = working_power
        self.waiting_power = waiting_power
        self.resource = simpy.Resource(env, capacity=capacity)
        self.is_up = True

        # Time tracking
        self.working_time = 0
        self.failed_time_total = 0
        self.blocked_time = 0
        self.active_count = 0
        self.processed_count = 0
        self.active_time = 0 # for active period
        self.window_wait_time = 0

        if availability < 100:
            avail_frac = availability / 100.0
            self.mtbf = mttr * (avail_frac / (1 - avail_frac))
            env.process(self._breakdown_cycle())
        else:
            self.mtbf = float('inf')
        # launch workers
        for _ in range(capacity):
            env.process(self.run())


    def _breakdown_cycle(self):

        while True:
            # up‐time
            t_up = random.expovariate(1.0 / self.mtbf)
            yield self.env.timeout(t_up)
            # go down
            self.is_up = False
            # repair
            t_repair = random.expovariate(1.0 / self.mttr)
            yield self.env.timeout(t_repair)
            self.failed_time_total += t_repair
            # back up
            self.is_up = True

    def run(self):
        while True:
            with self.resource.request():
                # get a part
                part = yield self.input_buffer.get()
                # track it
                busy_start = self.env.now
                self.processed_count += 1
                self.active_count += 1

                # wait if broken
                while not self.is_up:
                    yield self.env.timeout(1)

                # respect shift schedule
                current_waittime = production_wait_time(self.env.now)
                self.window_wait_time += current_waittime
                if current_waittime:
                    yield self.env.timeout(current_waittime)

                pt = self.process_time() if callable(self.process_time) else self.process_time
                remaining = pt
                while remaining > 0:
                    if not self.is_up:
                        # you’re broken—wait (and accumulate waiting_time elsewhere)
                        yield self.env.timeout(1)
                    else:
                        # actually do 1 s of work
                        yield self.env.timeout(1)
                        self.working_time += 1
                        remaining -= 1

            # now part is processed, start timing any blocking
            start_block = self.env.now

            # route to defect or downstream
            if self.defect_rate is not None and self.defect_sink is not None:
                if random.random() < self.defect_rate:
                    part["defect"] = 1
                    yield self.defect_sink.put(part)
                else:
                    part["defect"] = 0
                    yield self.output_buffer.put(part)
            else:
                yield self.output_buffer.put(part)

            # record blocked time and free up the slot
            self.blocked_time += (self.env.now - start_block)
            self.active_time += self.env.now - busy_start
            if current_waittime:
                self.active_time -= current_waittime

            self.active_count -= 1

    def waiting_energy_consumption(self):
        return self.waiting_power * (self.failed_time_total + self.blocked_time + self.window_wait_time)
    
    def working_energy_consumption(self):
        return self.working_power * self.working_time

def part_generator(env, output_buffer):
    part_id = 0
    while True:
        part = {"id": part_id}
        yield output_buffer.put(part)
        part_id += 1
        yield env.timeout(1)

def make_delay_buffer(env, cap, delay):
    raw, buf = simpy.Store(env, cap), simpy.Store(env, cap)
    for _ in range(cap):
        env.process(buffer_transport(env, raw, buf, delay))
    return raw, buf

def run_simulation(seed):
    random.seed(seed)
    env = simpy.Environment()

    buffer1_raw, buffer1 = make_delay_buffer(env, 2, 10)
    buffer2_raw, buffer2 = make_delay_buffer(env, 2, 10)
    buffer3_raw, buffer3 = make_delay_buffer(env, 2, 10)
    
    handoff_channel0 = simpy.Store(env, capacity=1)
    handoff_channel1 = simpy.Store(env, capacity=1)
    handoff_channel2 = simpy.Store(env, capacity=1)
    handoff_channel3 = simpy.Store(env, capacity=1)

    sink = simpy.Store(env)  # Final sink
    Defects = simpy.Store(env)

    # Splitter Process: splits into two branches.
    env.process(splitter(env, handoff_channel1, buffer1_raw, buffer2_raw))

    # Start part generation.
    env.process(part_generator(env, handoff_channel0))

    # Create machines in series (no buffers in between).
    machine1 = Machine(env, "Machine1", handoff_channel0, handoff_channel1,
                   process_time=5, availability=97.79, mttr=74,
                   working_power=1.28, waiting_power=1.25)
    
    # parralell machines need no merger
    machineparallel1 = Machine(env, "Machineparallel1", buffer1, handoff_channel2,
                    process_time=175.24, availability=87.8, mttr=73, 
                    working_power=1.28, waiting_power=1.25)
    
    machineparallel2 = Machine(env, "Machineparallel2", buffer2, handoff_channel3,
                    process_time=175.24, availability=87.8, mttr=73, 
                    working_power=1.28, waiting_power=1.25)
    
    # Merge outputs from Presses cell 1 and Presses cell 2 to quality_in.
    merger(env, handoff_channel2, handoff_channel3, buffer3_raw)
    
    machine2 = Machine(env, "Machine2", buffer3, sink,
                    process_time=175.24, availability=87.8, mttr=73, 
                    working_power=1.28, waiting_power=1.25, defect_rate=0.089, defect_sink=Defects)
    machines_list = [machine1, machine2, machineparallel1,machineparallel2]
    
    # Set up WIP sampling before running:
    wip_samples = []
    def sample_wip(env):
        while True:
            current = len(buffer1.items) + len(buffer2.items) + len(buffer3.items) + sum(m.active_count for m in machines_list)
            wip_samples.append(current)
            yield env.timeout(60)  # sample every minute

    env.process(sample_wip(env))

    # Now run the simulation:
    env.run(until=SIM_TIME)

    # After run, compute average WIP:
    avg_wip = statistics.mean(wip_samples)

    # Compute overall KPIs.
    total_produced = len(sink.items)
    hours = SIM_TIME / 3600.0
    overall_throughput = total_produced / hours if total_produced else 0

    result = {"overall": {
            "throughput": overall_throughput,
            "wip": avg_wip,
            "produced_parts":total_produced},
        "machine_energy": {}}

    for m in machines_list:
        waiting_energy = m.waiting_energy_consumption(SIM_TIME)
        working_energy = m.working_energy_consumption(SIM_TIME)
        total_energy = waiting_energy + working_energy
        result["machine_energy"][m.name] = {
            "working_time": m.working_time,
            "waiting_time": m.failed_time_total + m.blocked_time,
            "working_energy": working_energy,
            "waiting_energy": waiting_energy,
            "total_energy": total_energy}
    # --- Bottleneck Analysis (Top 3 by Utilization) ---
    bottleneck_data = {}
    for m in machines_list:
        throughput = m.processed_count / (SIM_TIME / 3600.0)  # parts per hour
        active = (m.active_time / SIM_TIME) * 100.0       # percentage
        bottleneck_data[m.name] = {
            "throughput": throughput,
            "active": active,
            "processed_count": m.processed_count}

    # Sort the machines by active in descending order and pick the top 3.
    sorted_machines = sorted(bottleneck_data.items(), key=lambda x: x[1]["active"], reverse=True)
    top3_bottlenecks = sorted_machines[:3]

    result["bottleneck"] = {"top_3": [{"machine": machine, "metrics": metrics} for machine, metrics in top3_bottlenecks],
        "all": bottleneck_data}
    return result

if __name__ == "__main__":
    runs = 20
    overall_results = []
    machine_results = {}
    bottleneck_results = []
    energy_per_part_list = []


    for i in range(runs):
        seed = RANDOM_SEED + i  # Different seed for each run.
        res = run_simulation(seed)
        overall_results.append(res["overall"])
        # Corrected: Iterate over the top 3 bottlenecks to extract machine names.
        for machine_info in res["bottleneck"]["top_3"]:
            bottleneck_results.append(machine_info["machine"])
        for mname, mdata in res["machine_energy"].items():
            machine_results.setdefault(mname, []).append(mdata)
        # Compute mean energy consumption per produced part over all runs.
        total_energy_run = sum(machine_results[mname][i]["total_energy"] for mname in machine_results)
        total_energy_kwh = total_energy_run / 3600.0
        produced_parts = overall_results[i]["produced_parts"]
        energy_per_part_list.append(total_energy_kwh / produced_parts if produced_parts > 0 else 0)

    mean_energy_per_part = statistics.mean(energy_per_part_list)
    # Compute mean values for overall KPIs.
    mean_overall = {"throughput": statistics.mean(o["throughput"] for o in overall_results),
        "wip": statistics.mean(o["wip"] for o in overall_results)}

    print(f"\n=== Mean Overall KPIs over {runs} runs ===")
    print(f"Throughput = {mean_overall['throughput']:.2f} parts/hour")
    print(f"WIP = {mean_overall['wip']:.2f} parts")
    print(f"Mean Energy Consumption per Part = {mean_energy_per_part:.4f} kWh/part")

    # --- Bottleneck Aggregation ---
    bottleneck_counter = Counter(bottleneck_results)
    print("\n=== Bottleneck Frequency over runs ===")
    for machine, count in bottleneck_counter.items():
         print(f"{machine}: {count} times")