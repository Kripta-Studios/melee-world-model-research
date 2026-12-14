"""D0 telemetry clocks, isolation, batch shape and true-parser parity."""
from dataclasses import replace
from itertools import islice
import random
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from dwm.farm import reference
from dwm.farm.rngtape import Tape, choose, tape_uniform


SEEDS = (20008, 20009)
SEATS = ((1, 2), (0, 1))  # mask, game seed and outputs use lanes, not batch rows


def _frame(t, active=(True, True)):
    obs = np.zeros(2, dtype=[("frame_id", "<i4")])
    obs["frame_id"] = t - 123
    return SimpleNamespace(obs=obs, inputs=np.zeros(2), fresh=np.full(2, t == 0),
                           has_input=np.full(2, t > 0), active=np.asarray(active, bool))


def _rng():
    name, keys, pos, gauss, cached = np.random.get_state()
    devices = torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else []
    return (random.getstate(), name, keys.tobytes(), pos, gauss, cached,
            torch.get_rng_state().numpy().tobytes(),
            tuple(state.cpu().numpy().tobytes() for state in devices))


def _noise():
    random.random()
    np.random.random()
    torch.rand(1, device="cpu")


class _Heads:
    """CPU conditional buttons -> stick with a genuine, row-indexed policy tape."""

    def __init__(self, seats, campaign_seed, game_seeds, delay, temperature):
        _noise()
        self.seats, self.delay, self.temperature = seats, delay, temperature
        self.tape = Tape(campaign_seed, [game_seeds[lane] for lane, _ in seats], "policy")
        self.step = SimpleNamespace(uniforms=None, logical_frame=np.full(len(seats), -1))
        self.queued = np.zeros((len(seats), 1, 13), np.float32)
        self.consumed = np.zeros(len(seats), bool)
        self.physical = []

    def act(self, frame):
        _noise()
        f = len(self.physical) - self.delay
        self.physical.append(tuple(int(frame.obs[lane]["frame_id"]) for lane, _ in self.seats))
        self.consumed[:] = [f >= 0 and frame.active[lane] for lane, _ in self.seats]
        if f < 0:
            return
        self.step.logical_frame[:] = f
        u = self.step.uniforms = self.tape.at(self.step.logical_frame)
        logits = torch.tensor([[.2, -.1]] * len(self.seats), device="cpu")
        buttons = choose(logits, u[:, 0], self.temperature)
        stick = choose(logits + torch.stack((buttons, -buttons), 1), u[:, 1], self.temperature)
        self.queued[:, -1, 5] = buttons.numpy()
        self.queued[:, -1, 0] = stick.numpy()


def test_reference_no_sample_never_loads(monkeypatch):
    monkeypatch.setattr(reference, "_new_brain", lambda *args: pytest.fail("unused reference"))
    ref = reference.D0Reference(1, SEEDS, SEATS, [False, False])
    assert not ref.observe(_frame(0))
    assert not ref.report()["model_loaded"] and ref.report()["model_rows"] == 0


def test_reference_conditional_heads_mask_cost_and_rng(monkeypatch):
    monkeypatch.setattr(reference, "_new_brain", _Heads)
    sample = np.array([True, False])
    ref = reference.D0Reference(1, SEEDS, SEATS, sample, delay=6, temperature=.7)
    sample[:] = ~sample
    before = _rng()
    first = None
    for t in range(18):
        frame = _frame(t)
        frame.obs["frame_id"][1] = -999
        got = ref.observe(frame)
        assert before == _rng()
        assert ref._brain.seats == ((0, 1), (0, 1))
        assert ref._brain.physical[-1] == (t-123, t-123)
        if t < 6:
            assert not got and ref._brain.step.uniforms is None
            continue
        f = t - 6
        assert tuple(got) == (0,) and got[0][0] == f
        ub, us = [tape_uniform(1, SEEDS[0], f, "policy", h, 0) for h in ("buttons", "main_stick")]
        # Independent binary CDF oracle. The conditional logits differ by 2b.
        b = int(ub >= 1 / (1 + np.exp(-.3 / .7)))
        s = int(us >= 1 / (1 + np.exp(-(.3 + 2*b) / .7)))
        assert len(got[0][1]) == 13 and (got[0][1][5], got[0][1][0]) == (b, s)
        if f == 0:
            first = got
            with pytest.raises(TypeError):
                first[0] = (99, ())
            with pytest.raises(TypeError):
                first[0][1][0] = 9.
    ref._brain.queued.fill(10)
    assert first[0][0] == 0 and max(first[0][1]) <= 1
    assert not ref.observe(_frame(18, (False, True)))
    assert len(ref._brain.physical) == 18
    assert ref.report() == dict(batch_size=2, sampled_seats=1, model_loaded=True,
                                model_steps=12, model_rows=24, reference_frames=12,
                                padding_rows=12, delay=6, temperature=.7)
    with pytest.raises(ValueError, match="restarted"):
        ref.observe(_frame(19))


def test_reference_retirement_and_discontinuity(monkeypatch):
    monkeypatch.setattr(reference, "_new_brain", _Heads)
    ref = reference.D0Reference(1, SEEDS, SEATS, [True, True])
    assert tuple(ref.observe(_frame(0))) == (1, 0)
    assert tuple(ref.observe(_frame(1, (True, False)))) == (0,)
    assert ref.report()["reference_frames"] == 3 and ref.report()["padding_rows"] == 1
    with pytest.raises(ValueError, match="skipped"):
        ref.observe(_frame(3, (True, False)))


def test_reference_failure_restores_rng(monkeypatch):
    def fail(*args):
        _noise()
        raise RuntimeError("failed load")

    monkeypatch.setattr(reference, "_new_brain", fail)
    ref = reference.D0Reference(1, SEEDS, SEATS, [True, True])
    before = _rng()
    with pytest.raises(RuntimeError, match="failed load"):
        ref.observe(_frame(0))
    assert _rng() == before


@pytest.mark.sim
@pytest.mark.weights
@pytest.mark.parametrize("delay,sampled", [(0, (True, True)), (0, (True, False)), (6, (False, True))])
def test_reference_matches_arena_on_bf_fd(fx_trace, delay, sampled):
    """Only the fixed exogenous FX-TRACE prefix. No interactive match or scoring."""
    from dwm.fixtures import frames
    from farm.faynt import FayntBrain, TapeStep

    args = dict(check=False, graph=False, dwm=True, campaign_seed=1, game_seeds=SEEDS, role="policy")
    spec = "faynt:10M-Arena,delay=0,own=1,tape=1" + (",warmup=6" if delay else "")
    oracle = FayntBrain(spec, list(SEATS), **args)
    ref = reference.D0Reference(1, SEEDS, SEATS, sampled, delay=delay)
    elapsed = []
    for t, frame in enumerate(islice(frames(fx_trace), delay + 16)):
        oracle.act(frame)
        detached = replace(frame, obs=frame.obs.copy(), inputs=frame.inputs.copy(),
                           fresh=frame.fresh.copy(), active=frame.active.copy(),
                           has_input=frame.has_input.copy(), events=None)
        # If an excluded lane is parsed this invalid stage will fail the test.
        detached.obs["stage_id"][~np.asarray(sampled)] = 0
        before = _rng()
        start = perf_counter()
        result = ref.observe(detached)
        elapsed.append(1000 * (perf_counter() - start))
        assert before == _rng()
        brain = ref._brain
        if t == 0:
            assert isinstance(brain.step, TapeStep)
            assert brain.step.cache.keys.data_ptr() != oracle.step.cache.keys.data_ptr()
            assert brain.model is not oracle.model and not brain.model.training
            assert all(not p.requires_grad for p in brain.model.parameters())
            assert next(brain.model.parameters()).data_ptr() != next(oracle.model.parameters()).data_ptr()
        for i, (lane, _) in enumerate(SEATS):
            if not sampled[lane]:
                assert lane not in result and lane not in brain.builders
                continue
            assert brain.parsers[i].__self__ is not oracle.parsers[i].__self__
            assert brain.last_read[i] == oracle.last_read[i]
            if t < delay:
                assert not result and brain.step.uniforms is None
                continue
            f, pad = result[lane]
            assert f == t - delay
            np.testing.assert_array_equal(pad, oracle.queued[i, -1])
            expected = [tape_uniform(1, SEEDS[lane], f, "policy", h, 0)
                        for h in ("buttons", "main_stick")]
            np.testing.assert_array_equal(brain.step.uniforms[i], expected)
            for h in ("buttons", "main_stick"):
                assert torch.equal(brain.step.logits[h][i], oracle.step.logits[h][i])
    report = ref.report()
    assert report["model_steps"] == 16 and report["model_rows"] == 32
    assert report["reference_frames"] == sum(sampled) * 16
    assert report["padding_rows"] == (2 - sum(sampled)) * 16
    print("D0Reference FX-TRACE", report, dict(first_call_ms=elapsed[0],
          median_call_ms_after_first_decision=float(np.median(elapsed[delay+1:]))))
