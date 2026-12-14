"""T-F0-12 worker counters, without a GPU, simulator or fitted model."""
import os
import subprocess
import sys
from types import SimpleNamespace

import pytest

from dwm.farm import measurement as m


class Allocator:
    def __init__(self):
        self.events = []
        self.free = 8192

    def current_device(self):
        return 2

    def get_device_name(self, d):
        assert d == 2
        return "mock"

    def is_available(self):
        return True

    def reset_peak_memory_stats(self, d):
        assert self.events == ["sync"]
        self.events.append("reset")

    def mem_get_info(self, d):
        assert d == 2
        return self.free, 16384

    def synchronize(self, d):
        assert d == 2
        self.events.append("sync")

    def max_memory_allocated(self, d):
        assert self.events[-1] == "sync"
        return 50

    def max_memory_reserved(self, d):
        return 70


class Aux:
    pid = 12345678
    exit = None

    def poll(self):
        return self.exit

    def wait(self, timeout):
        assert timeout == 10
        return self.exit


@pytest.fixture
def meter(monkeypatch):
    gpu = Allocator()
    clock = SimpleNamespace(now=1.)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=gpu))
    monkeypatch.setattr(m, "time", SimpleNamespace(monotonic=lambda: clock.now))
    monkeypatch.setattr(m, "_memory", lambda pid: (25, 30) if pid == os.getpid() else (8, 10))
    monkeypatch.setattr(m, "_process_vram", lambda pid: (None, "no PID"))
    monkeypatch.setattr(m.resource, "getrusage", lambda who: SimpleNamespace(
        ru_maxrss=1 if who == m.resource.RUSAGE_CHILDREN else 0))
    return clock, gpu


def test_worker_measures_process_child_and_device_separately(meter):
    clock, gpu = meter
    record = m.WorkerMeter(remote=True, arm="A")
    child = Aux()
    with pytest.raises(RuntimeError, match="missing auxiliary"):
        record.begin()
    record.register_remote(child)
    clock.now += .2
    record.begin()
    gpu.free = 7500
    clock.now += 1.
    record.step(2)
    clock.now += .7
    gpu.free = 8500
    record.step(1)
    record.before_close()
    child.exit = 0
    clock.now += .1
    r = record.finish(3)
    assert r["samples"] == 6 and r["ticks"] == 2 and r["physical_frames"] == 3
    assert r["rss_sum_sampled_peak_bytes"] == 33 and r["worker_max_rss_bytes"] == 30
    assert r["phillip"]["pid"] == child.pid and r["phillip"]["max_rss_bytes"] == 10
    assert r["concurrent_probe_rss_budget_bytes"] == 1024
    assert r["rss_budget_bytes"] == 1054 + 1024 and r["max_reaped_child_rss_bytes"] == 1024
    assert r["gpu"]["allocated_peak_bytes"] == 50 and r["gpu"]["reserved_peak_bytes"] == 70
    assert r["gpu"]["pid_vram_sampled_peak_bytes"] is None and r["gpu"]["pid_vram_unavailable"] == "no PID"
    assert r["gpu"]["min_sampled_free_bytes"] == 7500 and r["gpu"]["initial_free_bytes"] == 8192
    assert r["gpu"]["max_sampled_used_bytes"] == 16384 - 7500
    m.validate(r, dict(exp_id="F0-profile", games=2, rival_id="plat", arm="A"),
               [dict(physical_frames=k, telemetry={}) for k in (1, 2)], pid=os.getpid(), wall_s=1.7)
    assert gpu.events == ["sync", "reset", "sync", "sync", "sync"]
    with pytest.raises(RuntimeError):
        record.finish(3)


def test_batch_cost_counted_once_per_tick_despite_lane_termination(meter, monkeypatch):
    clock, gpu = meter
    driver = iter([(128, None), (120, None), (130, None)])
    monkeypatch.setattr(m, "_process_vram", lambda _: next(driver))
    record = m.WorkerMeter(remote=False, arm="Es")
    record.begin()
    clock.now += 31
    record.step(2)
    record.step(2, n_shadow=2, rollout_ms=4., audit_ms=.7)
    record.step(1, n_shadow=1, rollout_ms=2., audit_ms=.3)
    clock.now += .01
    record.before_close()
    r = record.finish(5)
    assert r["ticks"] == 3 and r["shadow_steps"] == 3
    assert r["shadow_ms"]["n"] == 2 and r["shadow_ms"]["total_ms"] == 6.
    assert r["shadow_ms"]["mean_ms"] == 3. and r["shadow_ms"]["p99_ms"] == pytest.approx(3.98)
    assert r["es_verification_ms"]["total_ms"] == 1.
    assert r["gpu"]["pid_samples"] == 3 and r["gpu"]["pid_vram_sampled_peak_bytes"] == 130
    assert r["gpu"]["pid_vram_unavailable"] is None


def test_worker_fails_closed_over_malformed_counters_and_child_exit(meter):
    clock, gpu = meter
    record = m.WorkerMeter(remote=True, arm="Xp")
    child = Aux()
    record.register_remote(child)
    with pytest.raises(RuntimeError):
        record.register_remote(child)
    record.begin()
    for bad in (dict(n_shadow=3, rollout_ms=1.), dict(n_shadow=1), dict(rollout_ms=1.),
                dict(n_shadow=1, rollout_ms=1., audit_ms=0.)):
        with pytest.raises(ValueError):
            record.step(2, **bad)
    record.step(2)
    with pytest.raises(RuntimeError, match="incomplete child"):
        record.finish(2)
    clock.now += 1
    record.before_close()
    child.exit = 19
    with pytest.raises(RuntimeError, match="unclean"):
        record.finish(2)
    with pytest.raises(ValueError):
        m._distribution([0., float("nan")])


def test_vram_never_assigns_card_total_or_other_process_to_worker(monkeypatch):
    def lookup(output):
        monkeypatch.setattr(m.subprocess, "check_output", lambda *a, **k: output)
        return m._process_vram(41)

    assert lookup("42, 600\n41, 5\n") == (5 * 1024**2, None)
    for result in ("42, 600\n", "41, [N/A]\n42, 34\n", "41, 1024\n41, 2048\n", "41, 0\n"):
        usage, reason = lookup(result)
        assert usage is None and reason

    def timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired("synthetic", 8)

    monkeypatch.setattr(m.subprocess, "check_output", timeout)
    assert m._process_vram(41) == (None, "nvidia-smi unavailable")
    rss, peak = m._memory(os.getpid())
    assert 0 < rss <= peak


def test_logical_delivery_is_separate_from_frozen_native_endpoint():
    from farm.present import ForkCounts

    clocks = ForkCounts()
    clocks.add(12, False, 12)
    clocks.add(12, True, 12)
    clocks.add(5, True, 12)
    assert clocks.report() == dict(total=3, terminal=2, early_terminal=1, native_steps=29)
    for n, done in ((1, False), (0, True), (13, True)):
        with pytest.raises(ValueError):
            clocks.add(n, done, 12)


@pytest.mark.parametrize("kind", ["native", "checkpoint"])
def test_rollout_clocks_only_after_consumption_and_by_lane(kind):
    import numpy as np
    from farm.checkpoint_es import _Delivery
    from farm.present import FayntPresentBrain, ForkCounts, FrozenDecision
    from farm.shadow import ShadowObs, ShadowSim

    # Physical lanes 0, 1, 3 are active in seat order 3, 0, 1. Lane 2 retired.
    ids = np.array([0, 1, 3])
    order = [0, 1, 3] if kind == "checkpoint" else [3, 0, 1]
    physical = {0: (12, True), 1: (12, False), 3: (5, True)}
    lanes = (3, 0, 1)
    result = ShadowObs(np.array(order), None, None, None,
                       np.array([physical[i][1] for i in order]),
                       np.array([physical[i][0] for i in order]), 7.25)
    if kind == "checkpoint":
        sim = _Delivery(4, 12, True)
        with pytest.raises(RuntimeError):
            sim.rollout_clock(lanes)
        sim._result = result
        for state in ("offered", "ready"):
            sim._state = state
            with pytest.raises(RuntimeError):
                sim.rollout_clock(lanes)
        sim._state = "read"
    else:
        sim = ShadowSim.__new__(ShadowSim)
        sim._last = None
        with pytest.raises(RuntimeError):
            sim.rollout_clock(lanes)
        sim._last = result
    br = SimpleNamespace(seats=[(3, 2), (0, 1), (2, 1), (1, 2)], shadow=sim,
                         observation_delay=12, decision=None,
                         shadow_ms=[[] for _ in range(4)], forks=[ForkCounts() for _ in range(4)])
    with pytest.raises(RuntimeError, match="frozen"):
        FayntPresentBrain._count_forks(br, ids)
    br.decision = FrozenDecision(tuple(SimpleNamespace(lane=i) for i in lanes), (), None, None, 0.)
    with pytest.raises(ValueError, match="disagree"):
        FayntPresentBrain._count_forks(br, ids[::-1])
    for wrong in ((3, 0), (3, 0, 2), (3, 0, 0), (3, 0, 1, 1)):
        with pytest.raises(ValueError, match="lane mismatch"):
            sim.rollout_clock(wrong)
    assert br.shadow_ms == [[], [], [], []]
    timing = sim.rollout_clock(lanes)
    assert timing == (7.25, ((5, True), (12, True), (12, False)))
    FayntPresentBrain._count_forks(br, ids)
    assert br.shadow_ms == [[7.25], [7.25], [], [7.25]]
    assert [f.native_steps for f in br.forks] == [5, 12, 0, 12]
    assert [f.terminal for f in br.forks] == [1, 1, 0, 0]
    assert [f.early_terminal for f in br.forks] == [1, 0, 0, 0]
    result.steps[:] = 0
    assert timing == (7.25, ((5, True), (12, True), (12, False)))
    result.lanes[1] = result.lanes[0]
    with pytest.raises(ValueError, match="lane mismatch"):
        sim.rollout_clock(lanes)
    if kind == "checkpoint":
        sim._clear()
        sim._state = "read"  # warm-up with no eligible seats
    else:
        sim._last = None
    with pytest.raises(RuntimeError):
        sim.rollout_clock(lanes)
