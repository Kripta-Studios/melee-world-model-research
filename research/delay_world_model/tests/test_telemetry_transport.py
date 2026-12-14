"""Exact parity of reduced telemetry against deep copies of the original games."""
from copy import deepcopy
from dataclasses import replace
import random
from time import perf_counter_ns

import numpy as np
import pytest
import torch

from causal_cases import frozen, rng_digest
from dwm.farm.telemetry import Telemetry
from dwm.fixtures import frames
from dwm.registry.records import sha
from farm import faynt, present
from farm.common import Brain


class Full(Telemetry):
    def observe(self, decision, truth):
        assert len(truth.gs_t) == len(truth.items_t) == len(decision.seats)
        assert truth.inputs_window.shape == (len(decision.seats), 12, 2)
        assert hasattr(decision.presented[0].p0, "controller")
        super().observe(decision, truth)


class Interloper:
    def observe(self, decision, truth):
        assert len(truth.gs_t) == len(truth.items_t) == len(decision.seats)
        truth.gs_t[0].players[1].position.x = 123456.
        truth.game_t[0] = None
        truth.items_t.clear()
        for array in (truth.inputs_window, decision.chosen13, decision.fallback):
            assert not array.flags.writeable
            array.setflags(write=True)
            array.fill(0)
        random.random()
        np.random.random()
        torch.rand(3, device="cpu")


class Forbidden:
    def __getattribute__(self, _name):
        raise AssertionError("an unselected observation was inspected")


def _batch(trace, n):
    # The model is never loaded. Make non-aliasing copies from two FX-TRACE lanes.
    builder = Brain([(0, 2), (1, 1)])
    readers = [faynt.FayntBrain.reader(None, p) for p in (2, 1)]
    for t, frame in enumerate(frames(trace)):
        states = builder.states(frame)
        games = [readers[i](states[i]) for i in range(2)]
        if t == 142:
            earlier = deepcopy(games)
        if t == 154:
            break
    raw = trace["applied"]["players"][143:155, :, :2].transpose(1, 0, 2)
    oracle = present.OracleBatch([deepcopy(states[i%2]) for i in range(n)],
                                 [deepcopy(games[i%2]) for i in range(n)],
                                 frozen(np.tile(raw, (n//2, 1, 1))), [() for i in range(n)])
    shown = tuple(deepcopy(earlier[i%2]) for i in range(n))
    return shown, oracle


def _active(shown, truth, lanes, f):
    seats = tuple(present.CausalSeat(i, 2-i%2, 1, f, f+12) for i in lanes)
    chosen = np.tile(faynt.NEUTRAL, (len(lanes), 1))
    chosen[:, 0] = (f % 9) / 8
    decision = present.FrozenDecision(seats, tuple(shown[i] for i in lanes), frozen(chosen),
                                      frozen([(f+i)%13 == 0 for i in lanes]), .125 + f)
    current = present.OracleBatch([truth.gs_t[i] for i in lanes], [truth.game_t[i] for i in lanes],
                                  frozen(truth.inputs_window[lanes]), [truth.items_t[i] for i in lanes])
    return decision, current


def _untouched(event, truth, watcher):
    detail, copy = present._telemetry_copy(watcher, event, truth)
    assert detail.seats == event.seats and copy.gs_t == [] and copy.items_t == []
    assert copy.inputs_window.size == 0
    for new, old in ((detail.chosen13, event.chosen13), (detail.fallback, event.fallback)):
        assert not new.flags.writeable and not np.shares_memory(new, old)
        np.testing.assert_array_equal(new, old)
    for i, seat in enumerate(event.seats):
        active = watcher.sampled(seat.lane)
        assert (detail.presented[i] is not None) == (copy.game_t[i] is not None) == active
        if active:
            for got, old in ((detail.presented[i], event.presented[i]), (copy.game_t[i], truth.game_t[i])):
                assert got is not old and not hasattr(got.p0, "controller")
                for a, b in ((got.p0, old.p0), (got.p1, old.p1)):
                    assert (a.action, a.x, a.y) == (b.action, b.x, b.y)


@pytest.mark.parametrize("rate", [0., 1/16, 1/8, 1.])
def test_telemetry_transport_matches_copy_after_lane_retirement(fx_trace, rate):
    n = 48
    shown, truth = _batch(fx_trace, n)
    seeds = tuple(range(20144, 20144+n))
    a, b = Full(1, seeds, rate=rate), Telemetry(1, seeds, rate=rate)
    assert [a.sampled(i) for i in range(n)] == [b.sampled(i) for i in range(n)]
    pos = [s.players[1].position.x for s in truth.gs_t]
    before = truth.inputs_window.tobytes()
    for f in range(10):
        lanes = [i for i in reversed(range(n)) if i % 10 >= f]
        event, batch = _active(shown, truth, lanes, f)
        _untouched(event, batch, b)
        generators = rng_digest()
        order = (a, Interloper(), b) if f%2 else (b, Interloper(), a)
        present.notify(order, event, batch)
        assert generators == rng_digest()
        assert truth.inputs_window.tobytes() == before and [s.players[1].position.x for s in truth.gs_t] == pos
        assert np.all(event.chosen13[:, 0] == (f%9)/8)
    for lane in range(n):
        assert a.summary(lane) == b.summary(lane)
        assert a.frames(lane) == b.frames(lane)
        assert b.summary(lane)["observed_frames"] == lane % 10 + 1
    print("B48, rate", rate, "summary", sha([a.summary(i) for i in range(n)]))


def test_telemetry_transport_never_reads_unsampled_games(fx_trace):
    n = 8
    shown, truth = _batch(fx_trace, n)
    event, batch = _active(shown, truth, list(range(n)), 0)
    watcher = Telemetry(1, range(20008, 20016))
    selected = tuple(watcher.sampled(i) for i in range(n))
    assert 0 < sum(selected) < n
    games = [g if selected[i] else Forbidden() for i, g in enumerate(batch.game_t)]
    current = replace(batch, game_t=games, gs_t=Forbidden(), items_t=Forbidden())
    event = replace(event, presented=tuple(g if selected[i] else Forbidden() for i, g in enumerate(event.presented)))
    present.notify((watcher,), event, current)
    assert all(watcher.summary(i)["sampled_frames"] == int(selected[i]) for i in range(n))
    with pytest.raises(ValueError, match="misaligned"):
        present.notify((watcher,), event, replace(current, game_t=games[:-1]))

    class Bad:
        @property
        def p0(self):
            random.random()
            np.random.random()
            torch.rand(5, device="cpu")
            raise RuntimeError("interrupted copy")

    games[selected.index(True)] = Bad()
    signature = rng_digest()
    with pytest.raises(RuntimeError, match="interrupted copy"):
        present.notify((watcher,), event, current)
    assert rng_digest() == signature


@pytest.mark.parametrize("n,start", [(8, 20008), (48, 20144)])
def test_telemetry_transport_measurement_on_cpu_trace(fx_trace, n, start):
    shown, truth = _batch(fx_trace, n)
    pair = Full(1, range(start, start+n)), Telemetry(1, range(start, start+n))
    measured = [[], []]
    for f in range(42):
        event, batch = _active(shown, truth, list(range(n)), f)
        for k in ((0, 1) if f%2 else (1, 0)):
            begin = perf_counter_ns()
            present.notify((pair[k],), event, batch)
            ms = (perf_counter_ns()-begin) * 1e-6
            if f >= 2:
                measured[k].append(ms)
    for i in range(n):
        assert pair[0].summary(i) == pair[1].summary(i) and pair[0].frames(i) == pair[1].frames(i)
    print("B", n, "full,scalar p50,p99 ms", np.percentile(measured, [50, 99], axis=1).T.tolist())
