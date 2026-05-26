"""
Blueprint_utilization_rdf.py

SimPy 生产线仿真蓝图（Nils 风格，KG 驱动）。

使用规则：
  - 基础设施层（所有类与辅助函数）永远不变，LLM 不改
  - run_simulation 是 LLM 根据中间表示 adapt 的区域
  - __main__ 固定，LLM 不改

KG StageProcessType → 仿真类对照：
  OperationProcess    → Operation
  TransportProcess    → Transport
  AssemblyProcess     → Assembly
  DisassemblyProcess  → Disassembly
  ParallelStage       → 多个 Operation 共享同一 in_store 和 out_store
"""

import random
import simpy
import statistics
from collections import Counter


# ══════════════════════════════════════════════════════════════════════════════
# 模块级常量（由 builder 从 scenario JSON 注入，LLM 不改）
# ══════════════════════════════════════════════════════════════════════════════

SIM_TIME = 0   # simulation_time_s
WARM_UP  = 0   # warm_up_time_s
RUNS     = 1   # replications


# ══════════════════════════════════════════════════════════════════════════════
# 辅助进程函数
# ══════════════════════════════════════════════════════════════════════════════

def production_wait_time(now):
    """
    返回当前时刻到下次允许生产的等待秒数（班次表）。
    0 = 周一 00:00。周一至周五 17:00-24:00 停产，周末全天生产。
    若场景无班次约束，此函数永远返回 0（不影响性能）。
    """
    day         = int((now // 86400) % 7)
    time_of_day = now % 86400
    if day in [0, 1, 2, 3, 4]:
        stop_start = 61200   # 17:00
        stop_end   = 86400   # 24:00
        if stop_start <= time_of_day < stop_end:
            return stop_end - time_of_day
    return 0


def part_source(env, source_name, out_store, interval_s=1.0):
    """
    EntryNode 零件源进程。以固定间隔向 out_store 产生零件。

    EntryNode → ActivityNode：out_store = simpy.Store(env, capacity=1)
    EntryNode → InventoryNode：out_store = 对应的 Buffer 直接传入
    """
    i = 0
    while env.now < SIM_TIME:
        yield out_store.put({"id": f"{source_name}_{i}", "t_start": env.now})
        i += 1
        yield env.timeout(interval_s)


# ══════════════════════════════════════════════════════════════════════════════
# 基础设施类
# ══════════════════════════════════════════════════════════════════════════════

class FulfillmentTracker:
    """
    实时追踪需求与交付。
    demand_process 每次触发时同步更新，不需要事后结算。
    """

    def __init__(self):
        self._demanded  = 0.0
        self._delivered = 0.0

    def register_demand(self, qty=1.0):
        self._demanded += float(qty)

    def record_delivery(self, qty=1.0):
        self._delivered += float(qty)

    def backlog(self):
        return max(0.0, self._demanded - self._delivered)

    def demanded(self):
        return self._demanded


class CountingSink:
    """离散计数 sink，用于缺陷件等出口。"""

    def __init__(self, name="sink"):
        self.name   = name
        self._count = 0.0

    def record(self, qty=1.0):
        self._count += float(qty)

    def value(self):
        return self._count


class DelayedBuffer:
    """
    有容量的延迟缓冲区（输送机、固化炉、暂存区等）。
    多件可同时在途，上游 put 立即返回，延迟后下游才能 get。
    """

    def __init__(self, env, capacity, delay, name="buf"):
        self._in  = simpy.Store(env, capacity=int(capacity))
        self._out = simpy.Store(env)
        self.name = name
        env.process(self._run(env, float(delay)))

    def put(self, item):
        return self._in.put(item)

    def get(self):
        return self._out.get()

    def _run(self, env, delay):
        while True:
            item = yield self._in.get()
            env.process(self._deliver(env, item, delay))

    def _deliver(self, env, item, delay):
        yield env.timeout(delay)
        yield self._out.put(item)

    @property
    def items(self):
        """WIP 采样用，返回所有在途与已到达件数之和。"""
        return list(self._in.items) + list(self._out.items)


# ══════════════════════════════════════════════════════════════════════════════
# Store 工具
# ══════════════════════════════════════════════════════════════════════════════

def store_level(store):
    """simpy.Store 或 DelayedBuffer 的当前件数。"""
    if hasattr(store, "items"):
        return float(len(store.items))
    if hasattr(store, "level"):
        return float(store.level)
    return 0.0


# ══════════════════════════════════════════════════════════════════════════════
# WIP 采样（Nils 风格）
# ══════════════════════════════════════════════════════════════════════════════

def sample_wip_process(env, samples, inventory_stores, all_stages,
                        interval_s=60.0):
    """
    周期性 WIP 快照。预热期结束后每 interval_s 秒采样一次。

    inventory_stores：中间 buffer 列表（不含 source store 和 StoreFGI）。
    all_stages：所有仿真类实例（Operation / Transport / Assembly / Disassembly）。
    """
    # 只计有限容量的 Store 和 DelayedBuffer，自动排除无界 sink/handoff
    bounded = [s for s in inventory_stores
               if isinstance(s, DelayedBuffer)
               or (hasattr(s, 'capacity') and s.capacity < float('inf'))]
    yield env.timeout(WARM_UP)
    while env.now < SIM_TIME:
        wip = (sum(store_level(s) for s in bounded) +
               sum(s.active_count for s in all_stages))
        samples.append(wip)
        yield env.timeout(interval_s)


def compute_average_wip(samples):
    if not samples:
        return 0.0
    return statistics.mean(samples)


# ══════════════════════════════════════════════════════════════════════════════
# 需求进程
# ══════════════════════════════════════════════════════════════════════════════

def demand_process(env, interval_s, quantity, fgi_store, sink_parts, tracker):
    """
    周期性需求：从 FGI 取走零件放入 SinkParts。
    有货交付，不足则记为 backlog。
    """
    while env.now < SIM_TIME:
        yield env.timeout(float(interval_s))
        to_deliver  = int(quantity)
        can_deliver = min(to_deliver, len(fgi_store.items))
        for _ in range(can_deliver):
            part = yield fgi_store.get()
            yield sink_parts.put(part)
        tracker.register_demand(float(to_deliver))
        tracker.record_delivery(float(can_deliver))


# ══════════════════════════════════════════════════════════════════════════════
# KPI 编译
# ══════════════════════════════════════════════════════════════════════════════

def effective_time_s():
    """预热期结束后的有效仿真窗口（秒）。"""
    return max(float(SIM_TIME - WARM_UP), 1.0)


def compute_throughput(produced, time_s=None):
    """parts/hour，基于有效仿真窗口。"""
    if time_s is None:
        time_s = effective_time_s()
    return float(produced) / max(float(time_s), 1.0) * 3600.0


def build_kpis(produced, wip, energy_kwh, defects, backlog):
    return {
        "Produced Parts": float(produced),
        "Throughput":     compute_throughput(produced),
        "WIP":            float(wip),
        "Energy":         float(energy_kwh / produced) if produced > 0 else 0.0,
        "Defects":        float(defects),
        "Backlog":        float(backlog),
    }


def build_result(kpis, stage_metrics, energy_report=None):
    return {"kpis": kpis, "stage_metrics": stage_metrics, "energy_report": energy_report or {}}


# ══════════════════════════════════════════════════════════════════════════════
# 输出函数（固定格式，LLM 不改）
# ══════════════════════════════════════════════════════════════════════════════

def average_numeric_dict(dicts):
    if not dicts:
        return {}
    keys = dicts[0].keys()
    return {k: statistics.mean(float(d.get(k, 0)) for d in dicts) for k in keys}


def rank_bottlenecks(stage_metrics, top_n=3):
    """按利用率降序排列，返回前 top_n 个 (name, utilization) 元组。"""
    ranked = sorted(stage_metrics.items(), key=lambda x: x[1], reverse=True)
    return ranked[:top_n]


def build_bottleneck_counter(results, top_n=3):
    c = Counter()
    for r in results:
        for name, _ in rank_bottlenecks(r.get("stage_metrics", {}), top_n=top_n):
            c[name] += 1
    return c


def print_required_outputs(mean_kpis, bottleneck_counter):
    print("=== Required KPI/output contract ===")
    for key in ("Produced Parts", "Throughput", "WIP", "Energy", "Defects", "Backlog"):
        print(f"{key} = {mean_kpis.get(key, 0.0):.4f}")
    print("\n=== Bottleneck Frequency over runs ===")
    for name, count in bottleneck_counter.most_common():
        print(f"{name}: {count} times")


def print_energy_outputs(results):
    """FACTS 格式的每工站能源明细（单位 kJ）。"""
    # 对每个 key 取各 replication 的均值
    from collections import defaultdict
    sums = defaultdict(lambda: defaultdict(float))
    for r in results:
        for stage_name, breakdown in r.get("energy_report", {}).items():
            for metric, val in breakdown.items():
                sums[stage_name][metric] += val
    n = max(len(results), 1)
    print("\n=== Energy per stage (kJ, mean over runs) ===")
    for stage_name in sorted(sums):
        for metric, total in sums[stage_name].items():
            print(f"{stage_name}: {metric} = {total / n:.2f}")


# ══════════════════════════════════════════════════════════════════════════════
# 核心仿真类
# ══════════════════════════════════════════════════════════════════════════════

class Operation:
    """
    单输入单输出加工站。KG StageProcessType = OperationProcess。

    能量模型（传入 0 表示不适用）：
      NegligibleEnergyModel                       working_kw=0, waiting_kw=0, transition_kj=0
      ConstantPowerEnergyModel                    working_kw=P, waiting_kw=0, transition_kj=0
      StateBasedEnergyModel                       working_kw=P_w, waiting_kw=P_idle, transition_kj=0
      TransitionAugmentedStateBasedEnergyModel    working_kw=P_w, waiting_kw=P_idle, transition_kj=C

    ParallelStage：多个 Operation 实例共享同一 in_store 和 out_store 即可，无需新类。
    """

    def __init__(self, env, name, in_store, out_store,
                 proc_time_s,
                 availability_pct=100.0, mttr_s=0.0,
                 working_kw=0.0, waiting_kw=0.0, transition_kj=0.0,
                 defect_rate=None, defect_sink=None):

        self.env           = env
        self.name          = name
        self.in_store      = in_store
        self.out_store     = out_store
        self.proc_time_s   = proc_time_s   # float 或 callable（Beta 分布等）
        self.working_kw    = working_kw
        self.waiting_kw    = waiting_kw
        self.transition_kj = transition_kj
        self.defect_rate   = defect_rate
        self.defect_sink   = defect_sink

        self.working_time     = 0.0
        self.waiting_time     = 0.0
        self.transition_count = 0.0
        self.active_count     = 0

        self.is_up = True
        if availability_pct < 100.0:
            avail = availability_pct / 100.0
            self.mtbf_s = mttr_s * avail / (1.0 - avail)
            self.mttr_s = mttr_s
            env.process(self._breakdown_cycle())

        env.process(self._run())

    def _breakdown_cycle(self):
        while True:
            yield self.env.timeout(random.expovariate(1.0 / self.mtbf_s))
            self.is_up = False
            yield self.env.timeout(random.expovariate(1.0 / self.mttr_s))
            self.is_up = True

    def _run(self):
        while True:
            t_idle = self.env.now
            part = yield self.in_store.get()
            self.waiting_time += (self.env.now - t_idle)   # 饥饿时间（等待上游零件）

            self.active_count += 1

            pt = self.proc_time_s() if callable(self.proc_time_s) else self.proc_time_s
            remaining = pt
            while remaining > 0:
                if not self.is_up:
                    yield self.env.timeout(1)
                    self.waiting_time += 1
                else:
                    step = min(remaining, 1.0)
                    yield self.env.timeout(step)
                    self.working_time += step
                    remaining -= step

            self.transition_count += 1

            t_block = self.env.now
            if self.defect_rate and random.random() < self.defect_rate:
                if self.defect_sink:
                    self.defect_sink.record(1.0)
            else:
                yield self.out_store.put(part)
            self.waiting_time += (self.env.now - t_block)   # 阻塞时间（下游满）

            self.active_count -= 1

    def total_energy_kj(self):
        return (self.working_kw    * self.working_time
              + self.waiting_kw    * self.waiting_time
              + self.transition_kj * self.transition_count)

    def total_energy_kwh(self):
        return self.total_energy_kj() / 3600.0

    def energy_kj_breakdown(self) -> dict:
        """FACTS OperationB 格式：Working / Waiting / Total（单位 kJ）。"""
        working = self.working_kw * self.working_time
        waiting = self.waiting_kw * self.waiting_time
        return {
            "WorkingEnergyConsumption": working,
            "WaitingEnergyConsumption": waiting,
            "TotalEnergyConsumption":   working + waiting,
        }

    def utilization(self, effective_time_s):
        return self.working_time / max(effective_time_s, 1.0)


class Transport:
    """
    有界传送带（DelayedBuffer + 背压 + 能源追踪 + 故障处理）。
    KG StageProcessType = TransportProcess。

    接口（两种上游类型）：
      上游是 ActivityNode（工站/传送带）：
        不传 in_store → Transport 自建 capacity=1 的内部 store。
        上游工站用 transport.in_store 作为 out_store。
        示例：OP10 = Operation(..., out_store=C1.in_store, ...)

      上游是 InventoryNode（缓冲区）：
        传入 in_store=B7 → Transport 直接从该缓冲区取件。
        示例：OP120 = Transport(..., in_store=B7, ...)

    背压机制：
      _slots（simpy.Resource，容量 = capacity）限制同时在途件数。
      所有 slot 占满时 _run 阻塞 → in_store 积压 → 上游阻塞。

    故障期间：
      _run  暂停取件（不接受新件进入传送带）。
      _deliver 暂停计时（在炉零件停止移动，修好后继续）。

    Energy（与 FACTS ExtendedConveyorB 对齐）：
      working_time     = active_count > 0 的时长（有任何零件在传送带上）
      waiting_time     = active_count == 0 的时长（传送带完全空）
      transition_count = 从空到有件的次数（startup 次数，非零件数）

    LLM 调用示例：
      # 上游是缓冲区 B7（InventoryNode）→ 传入 in_store=B7
      OP120 = Transport(env, "OP120", out_store=B8,
                        transit_s=970.59, capacity=32, in_store=B7, ...)
      # 上游是工站 OP10（ActivityNode）→ 不传 in_store，用 C1.in_store
      C1    = Transport(env, "C1",   out_store=OP20.in_store,
                        transit_s=150.0, capacity=30, ...)
      OP10  = Operation(env, "OP10", ..., out_store=C1.in_store, ...)
    """

    def __init__(self, env, name, out_store,
                 transit_s, capacity,
                 in_store=None,
                 availability_pct=100.0, mttr_s=0.0,
                 working_kw=0.0, waiting_kw=0.0, transition_kj=0.0,
                 defect_rate=None, defect_sink=None):

        self.env           = env
        self.name          = name
        self.out_store     = out_store
        self.transit_s     = transit_s
        self.working_kw    = working_kw
        self.waiting_kw    = waiting_kw
        self.transition_kj = transition_kj
        self.defect_rate   = defect_rate
        self.defect_sink   = defect_sink

        # 背压机制：入口 store + slot 限制
        # 上游是 InventoryNode → 直接用外部 store；上游是 ActivityNode → 自建 capacity=1 store
        self.in_store = in_store if in_store is not None else simpy.Store(env, capacity=1)
        self._slots   = simpy.Resource(env, capacity=int(capacity))  # 限制同时在途件数

        self.working_time     = 0.0
        self.waiting_time     = 0.0
        self.transition_count = 0.0
        self.active_count     = 0
        self._state_since     = 0.0   # 传送带从 t=0 开始空闲

        self.is_up = True
        if availability_pct < 100.0:
            avail = availability_pct / 100.0
            self.mtbf_s = mttr_s * avail / (1.0 - avail)
            self.mttr_s = mttr_s
            env.process(self._breakdown_cycle())

        env.process(self._run())

    def _breakdown_cycle(self):
        while True:
            yield self.env.timeout(random.expovariate(1.0 / self.mtbf_s))
            self.is_up = False
            yield self.env.timeout(random.expovariate(1.0 / self.mttr_s))
            self.is_up = True

    def _run(self):
        while True:
            while not self.is_up:               # 故障时暂停取件
                yield self.env.timeout(1)
            slot = self._slots.request()
            yield slot                          # 等待空余 slot（满时阻塞 → 背压）
            part = yield self.in_store.get()    # 从有界入口取件

            if self.active_count == 0:
                # 空 → 有件：结算空闲时间，记录 startup
                self.waiting_time    += self.env.now - self._state_since
                self._state_since     = self.env.now
                self.transition_count += 1
            self.active_count += 1

            self.env.process(self._deliver(part, slot))

    def _deliver(self, part, slot):
        remaining = self.transit_s
        while remaining > 0:
            if not self.is_up:                  # 故障时在途件暂停
                yield self.env.timeout(1)
            else:
                step = min(remaining, 1.0)
                yield self.env.timeout(step)
                remaining -= step

        if self.defect_rate and random.random() < self.defect_rate:
            if self.defect_sink:
                self.defect_sink.record(1.0)
        else:
            yield self.out_store.put(part)      # 交付给下游（可能阻塞）

        self._slots.release(slot)               # 交付后释放 slot（零件已离开传送带）

        self.active_count -= 1
        if self.active_count == 0:
            # 最后一件离开：结算工作时间，切换到空闲状态
            self.working_time += self.env.now - self._state_since
            self._state_since  = self.env.now

    def total_energy_kj(self):
        now     = self.env.now
        current = now - self._state_since      # 当前状态尚未结算的时段
        if self.active_count > 0:
            working = self.working_time + current  # 传送带有件：补上未结算工作时间
            waiting = self.waiting_time
        else:
            working = self.working_time
            waiting = self.waiting_time + current  # 传送带空：补上未结算空闲时间
        return (self.working_kw    * working
              + self.waiting_kw    * waiting
              + self.transition_kj * self.transition_count)

    def total_energy_kwh(self):
        return self.total_energy_kj() / 3600.0

    def energy_kj_breakdown(self) -> dict:
        """FACTS ExtendedConveyorB 格式：Working / Waiting / Transition / Total（单位 kJ）。"""
        now     = self.env.now
        current = now - self._state_since
        if self.active_count > 0:
            working = self.working_time + current
            waiting = self.waiting_time
        else:
            working = self.working_time
            waiting = self.waiting_time + current
        transitions = self.transition_kj * self.transition_count
        return {
            "WorkingEnergyConsumption":    self.working_kw * working,
            "WaitingEnergyConsumption":    self.waiting_kw * waiting,
            "TransitionEnergyConsumption": transitions,
            "TotalEnergyConsumption":      self.working_kw * working + self.waiting_kw * waiting + transitions,
        }

    def utilization(self, effective_time_s):
        return self.working_time / max(effective_time_s, 1.0)


class Assembly:
    """
    多输入单输出装配站。KG StageProcessType = AssemblyProcess。

    in_stores 顺序须与 KG input_nodes 顺序一致（避免死锁）。
    缺陷时整批报废，SinkDefects 记录输入件数。
    """

    def __init__(self, env, name, in_stores, out_store,
                 proc_time_s,
                 availability_pct=100.0, mttr_s=0.0,
                 working_kw=0.0, waiting_kw=0.0, transition_kj=0.0,
                 defect_rate=None, defect_sink=None):

        self.env           = env
        self.name          = name
        self.in_stores     = in_stores
        self.out_store     = out_store
        self.proc_time_s   = proc_time_s
        self.working_kw    = working_kw
        self.waiting_kw    = waiting_kw
        self.transition_kj = transition_kj
        self.defect_rate   = defect_rate
        self.defect_sink   = defect_sink

        self.working_time     = 0.0
        self.waiting_time     = 0.0
        self.transition_count = 0.0
        self.active_count     = 0

        self.is_up = True
        if availability_pct < 100.0:
            avail = availability_pct / 100.0
            self.mtbf_s = mttr_s * avail / (1.0 - avail)
            self.mttr_s = mttr_s
            env.process(self._breakdown_cycle())

        env.process(self._run())

    def _breakdown_cycle(self):
        while True:
            yield self.env.timeout(random.expovariate(1.0 / self.mtbf_s))
            self.is_up = False
            yield self.env.timeout(random.expovariate(1.0 / self.mttr_s))
            self.is_up = True

    def _run(self):
        while True:
            parts = []
            for store in self.in_stores:
                t_idle = self.env.now
                part = yield store.get()
                self.waiting_time += (self.env.now - t_idle)   # 饥饿时间（等待每个输入）
                parts.append(part)

            self.active_count += 1

            pt = self.proc_time_s() if callable(self.proc_time_s) else self.proc_time_s
            remaining = pt
            while remaining > 0:
                if not self.is_up:
                    yield self.env.timeout(1)
                    self.waiting_time += 1
                else:
                    step = min(remaining, 1.0)
                    yield self.env.timeout(step)
                    self.working_time += step
                    remaining -= step

            self.transition_count += 1

            t_block = self.env.now
            if self.defect_rate and random.random() < self.defect_rate:
                if self.defect_sink:
                    self.defect_sink.record(float(len(self.in_stores)))
            else:
                yield self.out_store.put(parts[0])
            self.waiting_time += (self.env.now - t_block)

            self.active_count -= 1

    def total_energy_kj(self):
        return (self.working_kw    * self.working_time
              + self.waiting_kw    * self.waiting_time
              + self.transition_kj * self.transition_count)

    def total_energy_kwh(self):
        return self.total_energy_kj() / 3600.0

    def energy_kj_breakdown(self) -> dict:
        """FACTS OperationB / AssemblyB 格式：Working / Waiting / Total（单位 kJ）。"""
        working = self.working_kw * self.working_time
        waiting = self.waiting_kw * self.waiting_time
        return {
            "WorkingEnergyConsumption": working,
            "WaitingEnergyConsumption": waiting,
            "TotalEnergyConsumption":   working + waiting,
        }

    def utilization(self, effective_time_s):
        return self.working_time / max(effective_time_s, 1.0)


class Disassembly:
    """
    单输入多输出拆解站。KG StageProcessType = DisassemblyProcess。

    每件输入产生 len(out_stores) 件子产品，分别 put 到各输出 store。
    缺陷时整批报废，SinkDefects 记录输出件数。
    """

    def __init__(self, env, name, in_store, out_stores,
                 proc_time_s,
                 availability_pct=100.0, mttr_s=0.0,
                 working_kw=0.0, waiting_kw=0.0, transition_kj=0.0,
                 defect_rate=None, defect_sink=None):

        self.env           = env
        self.name          = name
        self.in_store      = in_store
        self.out_stores    = out_stores
        self.proc_time_s   = proc_time_s
        self.working_kw    = working_kw
        self.waiting_kw    = waiting_kw
        self.transition_kj = transition_kj
        self.defect_rate   = defect_rate
        self.defect_sink   = defect_sink

        self.working_time     = 0.0
        self.waiting_time     = 0.0
        self.transition_count = 0.0
        self.active_count     = 0

        self.is_up = True
        if availability_pct < 100.0:
            avail = availability_pct / 100.0
            self.mtbf_s = mttr_s * avail / (1.0 - avail)
            self.mttr_s = mttr_s
            env.process(self._breakdown_cycle())

        env.process(self._run())

    def _breakdown_cycle(self):
        while True:
            yield self.env.timeout(random.expovariate(1.0 / self.mtbf_s))
            self.is_up = False
            yield self.env.timeout(random.expovariate(1.0 / self.mttr_s))
            self.is_up = True

    def _run(self):
        while True:
            t_idle = self.env.now
            part = yield self.in_store.get()
            self.waiting_time += (self.env.now - t_idle)   # 饥饿时间

            self.active_count += 1

            pt = self.proc_time_s() if callable(self.proc_time_s) else self.proc_time_s
            remaining = pt
            while remaining > 0:
                if not self.is_up:
                    yield self.env.timeout(1)
                    self.waiting_time += 1
                else:
                    step = min(remaining, 1.0)
                    yield self.env.timeout(step)
                    self.working_time += step
                    remaining -= step

            self.transition_count += 1

            t_block = self.env.now
            if self.defect_rate and random.random() < self.defect_rate:
                if self.defect_sink:
                    self.defect_sink.record(float(len(self.out_stores)))
            else:
                for i, store in enumerate(self.out_stores):
                    yield store.put({"id": f"{part['id']}_sub{i}",
                                     "origin": part["id"]})
            self.waiting_time += (self.env.now - t_block)

            self.active_count -= 1

    def total_energy_kj(self):
        return (self.working_kw    * self.working_time
              + self.waiting_kw    * self.waiting_time
              + self.transition_kj * self.transition_count)

    def total_energy_kwh(self):
        return self.total_energy_kj() / 3600.0

    def energy_kj_breakdown(self) -> dict:
        """FACTS OperationB / AssemblyB 格式：Working / Waiting / Total（单位 kJ）。"""
        working = self.working_kw * self.working_time
        waiting = self.waiting_kw * self.waiting_time
        return {
            "WorkingEnergyConsumption": working,
            "WaitingEnergyConsumption": waiting,
            "TotalEnergyConsumption":   working + waiting,
        }

    def utilization(self, effective_time_s):
        return self.working_time / max(effective_time_s, 1.0)


# ══════════════════════════════════════════════════════════════════════════════
# run_simulation — LLM adapt 此函数以匹配中间表示
# ══════════════════════════════════════════════════════════════════════════════

def run_simulation(seed=0):
    random.seed(seed)
    env = simpy.Environment()

    # ── 固定初始化（不改）
    SinkDefects         = CountingSink("SinkDefects")
    SinkParts           = simpy.Store(env)          # 最终 sink，无界，始终存在
    StoreFGI            = simpy.Store(env)          # 默认空；有 FGI 的场景由 LLM 覆盖
    fulfillment_tracker = FulfillmentTracker()
    wip_samples         = []

    # ── Stores（LLM 根据中间表示填写）
    # InventoryNode with delay    → DelayedBuffer(env, capacity, delay, name)
    # InventoryNode without delay → simpy.Store(env, capacity=N)
    # ActivityNode handoff store  → simpy.Store(env)  （无界，背压由下游 buffer 控制）
    B1       = DelayedBuffer(env, capacity=5,  delay=10.0, name="B1")
    B2       = simpy.Store(env, capacity=8)
    B3       = simpy.Store(env, capacity=3)
    StoreFGI = simpy.Store(env)

    OP10_out = simpy.Store(env)   # ActivityNode handoff
    PG_out   = simpy.Store(env)   # ParallelStage 共享输出 store

    # ── Sources（LLM 根据中间表示填写）
    # EntryNode → ActivityNode：capacity=1 的中间 store + part_source
    src_OP10 = simpy.Store(env, capacity=1)
    env.process(part_source(env, "SourceParts", src_OP10, interval_s=1.0))

    # EntryNode → InventoryNode：part_source 直接 put 进 buffer
    env.process(part_source(env, "SourceSub", B2, interval_s=1.0))

    # ── Stages（LLM 根据 StageProcessType 选类，从中间表示填参数）

    # OperationProcess
    OP10 = Operation(
        env, "OP10",
        in_store         = src_OP10,
        out_store        = OP10_out,
        proc_time_s      = 10.0,
        availability_pct = 95.0,  mttr_s      = 60.0,
        working_kw       = 2.0,   waiting_kw  = 0.5,  transition_kj = 0.0,
    )

    # TransportProcess（transit_s = TransportLength / TransportSpeed）
    C1 = Transport(
        env, "C1",
        in_store         = OP10_out,
        out_store        = B1,
        transit_s        = 50.0 / 0.5,
        availability_pct = 100.0, mttr_s      = 0.0,
        working_kw       = 0.8,   waiting_kw  = 0.2,  transition_kj = 0.0,
    )

    # AssemblyProcess（in_stores 顺序与 KG input_nodes 一致）
    OP20 = Assembly(
        env, "OP20",
        in_stores        = [B1, B2],
        out_store        = B3,
        proc_time_s      = 20.0,
        availability_pct = 98.0,  mttr_s      = 30.0,
        working_kw       = 3.0,   waiting_kw  = 0.6,  transition_kj = 10.0,
    )

    # ParallelStage：多个 Operation 共享 in_store=B3 和 out_store=PG_out
    OP30_1 = Operation(
        env, "OP30_1",
        in_store         = B3,
        out_store        = PG_out,
        proc_time_s      = 40.0,
        availability_pct = 90.0,  mttr_s      = 120.0,
        working_kw       = 5.0,   waiting_kw  = 1.0,  transition_kj = 20.0,
    )
    OP30_2 = Operation(
        env, "OP30_2",
        in_store         = B3,
        out_store        = PG_out,
        proc_time_s      = 40.0,
        availability_pct = 90.0,  mttr_s      = 120.0,
        working_kw       = 5.0,   waiting_kw  = 1.0,  transition_kj = 20.0,
    )

    # OperationProcess with defect routing（最终工站示例）
    OP40 = Operation(
        env, "OP40",
        in_store         = PG_out,
        out_store        = StoreFGI,
        proc_time_s      = 8.0,
        availability_pct = 99.0,  mttr_s      = 20.0,
        working_kw       = 1.5,   waiting_kw  = 0.3,  transition_kj = 0.0,
        defect_rate      = 0.02,  defect_sink = SinkDefects,
    )

    all_stages = [OP10, C1, OP20, OP30_1, OP30_2, OP40]

    # ── Demand（LLM 从中间表示填 interval_s、quantity、fgi_store）
    env.process(demand_process(
        env,
        interval_s = 3600.0,
        quantity   = 10.0,
        fgi_store  = StoreFGI,
        sink_parts = SinkParts,
        tracker    = fulfillment_tracker,
    ))

    # ── WIP 采样（LLM 填 inventory_stores 列表，其余固定）
    # inventory_stores：中间 buffer（不含 source store 和 StoreFGI）
    inventory_stores = [B1, B2, B3]
    env.process(sample_wip_process(env, wip_samples, inventory_stores, all_stages))

    # ── 运行（固定）
    env.run(until=SIM_TIME)

    # ── 事后结算与 KPI 聚合（固定）
    t          = effective_time_s()
    produced   = len(SinkParts.items) + len(StoreFGI.items)
    avg_wip    = compute_average_wip(wip_samples)
    energy_kwh = sum(s.total_energy_kwh() for s in all_stages)

    stage_metrics = {s.name: s.utilization(t) for s in all_stages}
    energy_report  = {s.name: s.energy_kj_breakdown() for s in all_stages}

    kpis = build_kpis(
        produced   = produced,
        wip        = avg_wip,
        energy_kwh = energy_kwh,
        defects    = SinkDefects.value(),
        backlog    = fulfillment_tracker.backlog(),
    )

    return build_result(kpis, stage_metrics, energy_report)


# ══════════════════════════════════════════════════════════════════════════════
# __main__（固定，LLM 不改）
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    results            = [run_simulation(seed=i) for i in range(RUNS)]
    mean_kpis          = average_numeric_dict([r["kpis"] for r in results])
    bottleneck_counter = build_bottleneck_counter(results, top_n=3)
    print_required_outputs(mean_kpis, bottleneck_counter)
    print_energy_outputs(results)
