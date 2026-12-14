"""T-CAUS-01/02/03. Feed the recorded CPU trace through the production routing boundary."""
from copy import deepcopy
from dataclasses import replace
import gc
import inspect
import weakref

import numpy as np
import pytest
import torch

from causal_cases import DELAY, Telemetry, causal_specs, decision, frozen, rng_digest, synthetic, tensor_digest
from dwm.farm.rngtape import Tape, choose
from dwm.fixtures import COUNT, SEEDS, frames
from farm import faynt, present
from farm.specs import parse_policy


class _CPUModel:
    """Intercept the pretrained model load and device transfer, leaving the brain intact."""

    def __init__(self, toy):
        self.encoder, self.transition = toy

    def eval(self):
        return self

    def cuda(self):
        return self


class _ToyStep:
    """A two-head CPU consumer of both players and the last logical own controller."""

    def __init__(self, model, batch, temperature, campaign_seed, game_seeds, role, name):
        self.model, self.temperature = model, temperature
        self.tape = Tape(campaign_seed, game_seeds, role)
        self.logical_frame = np.full(batch, -1, np.int64)
        self.uniforms = None

    def __call__(self, games, reset):
        self.logical_frame = np.where(reset, 0, self.logical_frame + 1)
        self.uniforms = self.tape.at(self.logical_frame)
        state = self.model.encoder(np.array([[g.p0.x, g.p1.x] for g in games], np.float32) / 32.)
        pads = np.array([[g.p0.controller.main_stick.x, g.p0.controller.shoulder] for g in games],
                        np.float32)
        logits = torch.from_numpy(self.model.transition.predict(state, pads[:, None, :]))
        button = choose(logits, self.uniforms[:, 0], self.temperature)
        conditional = logits.flip(1) + torch.stack((button, -button), dim=1)
        stick = choose(conditional, self.uniforms[:, 1], self.temperature)
        actions = np.tile(faynt.NEUTRAL, (len(games), 1))
        actions[:, 5] = button.numpy()
        actions[:, 0] = .25 + .5 * stick.numpy()
        return actions


class _Counter:
    def __init__(self):
        self.calls = 0

    def observe(self, decision, truth):
        assert isinstance(decision, present.FrozenDecision) and isinstance(truth, present.OracleBatch)
        self.calls += 1


def _perturb(seats, truth, rng):
    """Intervene only at t>F and on the opponent's applied F+1..t inputs."""
    from melee_llm.sim.state import controller_state_from_raw

    states = deepcopy(truth.gs_t)
    window = truth.inputs_window.copy()
    games = []
    for i, (_, own_port) in enumerate(seats):
        rival = window[i, :, 2-own_port]
        rival["buttons"] ^= np.uint16(0x100)
        for axis in ("main_x", "main_y", "c_x", "c_y"):
            rival[axis] = rng.integers(-80, 81, size=DELAY)
        for trigger in ("l", "r"):
            rival[trigger] = rng.integers(0, 256, size=DELAY)
        assert np.array_equal(window[i, :, own_port-1], truth.inputs_window[i, :, own_port-1])
        assert (rival["buttons"] != truth.inputs_window[i, :, 2-own_port]["buttons"]).all()
        states[i].players[3-own_port].controller_state = controller_state_from_raw(rival[-1])
        game = truth.game_t[i]
        changed = []
        for port, player in ((own_port, game.p0), (3-own_port, game.p1)):
            x, y = rng.uniform(-75., 75., size=2).astype(np.float32)
            states[i].players[port].position.x = x
            states[i].players[port].position.y = y
            changed.append(player._replace(x=x, y=y))
        assert changed[1].x != game.p1.x or changed[1].y != game.p1.y
        games.append(game._replace(p0=changed[0], p1=changed[1]))
    return replace(truth, gs_t=states, game_t=games, inputs_window=frozen(window),
                   items_t=[tuple(rng.normal(size=4)) for _ in games])


def _replay(spec, trace, tape, monkeypatch):
    seats = [(0, 1), (1, 2)]  # verify both physical port orientations

    def brain():
        # The observer requests the true physical batch even for A.
        return present.FayntPresentBrain(spec, seats, graph=False, dwm=True, campaign_seed=1,
                                         game_seeds=SEEDS, role="policy", observers=(_Counter(),))

    reference, intervened = brain(), brain()
    dispatch = present.dispatch
    rng = np.random.default_rng(SEEDS[1])
    calls = [0, 0]
    actual_oracle = intervened._oracle

    def oracle(ids, states, games):
        # Replace the privileged batch at its source, before _decide or dispatch.
        batch = actual_oracle(ids, states, games)
        return _perturb([seats[i] for i in ids], batch, rng)

    monkeypatch.setattr(intervened, "_oracle", oracle)

    def route(arm, ctx, truth):
        assert isinstance(truth, present.OracleBatch)
        assert all(not x.flags.writeable for x in vars(ctx).values() if isinstance(x, np.ndarray))
        f = ctx.seats[0].logical_frame
        assert [s.logical_frame for s in ctx.seats] == [f, f]
        assert [s.physical_frame for s in ctx.seats] == [f+DELAY, f+DELAY]
        assert [s.frame for s in truth.gs_t] == (ctx.frame_id_F + DELAY).tolist()
        expected = trace["applied"]["players"][f+1:f+1+DELAY, :, :2].transpose(1, 0, 2)
        if arm is intervened.arm:
            calls[1] += 1
            for i, (_, port) in enumerate(seats):
                assert np.array_equal(truth.inputs_window[i, :, port-1], expected[i, :, port-1])
                assert (truth.inputs_window["buttons"][i, :, 2-port] != expected["buttons"][i, :, 2-port]).all()
        else:
            assert arm is reference.arm
            assert np.array_equal(truth.inputs_window, expected)
            calls[0] += 1
        return dispatch(arm, ctx, truth)

    monkeypatch.setattr(present, "dispatch", route)
    compared = 0
    for t, frame in enumerate(frames(trace)):
        left, right = reference.act(frame).copy(), intervened.act(frame).copy()
        assert np.array_equal(left, right), t
        a, b = reference.decision, intervened.decision
        if t < DELAY:
            assert a is None and b is None
            continue
        assert a.seats == b.seats and a.presented == b.presented
        assert not a.fallback.any() and not b.fallback.any()
        assert np.array_equal(a.chosen13, b.chosen13)
        assert np.array_equal(reference.step.uniforms, tape[t-DELAY])
        assert np.array_equal(intervened.step.uniforms, tape[t-DELAY])
        compared += len(a.seats)
    assert calls == [COUNT-DELAY, COUNT-DELAY]
    assert compared == 2*(COUNT-DELAY) > 0
    assert reference.observers[0].calls == intervened.observers[0].calls == COUNT-DELAY


def test_truth_perturbation_does_not_change_causal_decision(fx_trace, fx_toy, fx_tape, monkeypatch):
    """T-CAUS-01. Same physical history, different privileged batch, same games and commands."""
    from transformers import AutoModel

    assert fx_trace["obs"].shape == (COUNT, 2) and fx_tape.shape == (COUNT, 2, 2)
    monkeypatch.setattr(AutoModel, "from_pretrained", lambda *a, **k: _CPUModel(fx_toy))
    monkeypatch.setattr(faynt, "TapeStep", _ToyStep)
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        for spec in causal_specs().values():
            with monkeypatch.context() as patch:
                _replay(spec, fx_trace, fx_tape, patch)
    finally:
        torch.set_num_threads(threads)


def _arms():
    for spec in causal_specs().values():
        _, options = parse_policy(spec)
        yield present.make_arm(options, DELAY)


def test_sentinel_detects_known_perturbation(fx_sentinel):
    """T-CAUS-02. The known intervention straddles both sentinel cut points."""
    ctx, truth = synthetic()
    assert ctx.seats[0].physical_frame > ctx.seats[0].logical_frame
    assert truth.gs_t[0].frame > ctx.frame_id_F[0]
    assert fx_sentinel(ctx.game_F[0]) == 1

    def at(x):
        current, = truth.game_t
        return replace(truth, game_t=[current._replace(p1=current.p1._replace(x=np.float32(x)))])

    before, after = at(-16.), at(16.)
    def command(arm, future):
        result = present.dispatch(arm, ctx, future)
        assert not result.fallback.any()
        return fx_sentinel(result.games[0])

    for original, changed in zip(_arms(), _arms(), strict=True):
        assert command(original, before) == command(changed, after)
    assert command(present.ArmEMatched(), before) == 0
    assert command(present.ArmEMatched(), after) == 2
    assert fx_sentinel(ctx.game_F[0]) == 1


class _State:
    """Stand-in for a mutable environment-owned observation, including aliased storage."""


class _Intrusive(Telemetry):
    def observe(self, decision, truth):
        super().observe(decision, truth)
        self.saved = decision, truth
        for a in (decision.chosen13, decision.fallback, truth.inputs_window):
            try:
                a.setflags(write=True)
            except ValueError:
                assert not a.flags.writeable
            else:
                a.view(np.uint8).fill(0)
        truth.gs_t[0].cache.add_(100.)
        torch.rand(3, generator=truth.gs_t[0].generator, device="cpu")
        truth.game_t.clear()


def test_interfaces_are_separate_and_non_interfering():
    """T-CAUS-03. Check callable boundaries and adversarial observer isolation."""
    ctx, truth = synthetic()
    assert tuple(inspect.signature(present.CausalArm.present).parameters) == ("self", "ctx")
    assert tuple(inspect.signature(present.OracleArm.present).parameters) == ("self", "ctx", "truth")
    assert tuple(inspect.signature(present.Observer.observe).parameters) == ("self", "decision", "truth")
    for arm in _arms():
        signature = inspect.signature(arm.present)
        assert tuple(signature.parameters) == ("ctx",)
        signature.bind(ctx)
        with pytest.raises(TypeError):
            signature.bind(ctx, truth)
    for oracle in (present.ArmEFull(), present.ArmEMatched(), present.ArmEAdapt()):
        signature = inspect.signature(oracle.present)
        assert len(signature.parameters) == 2
        signature.bind(ctx, truth)
        with pytest.raises(TypeError):
            signature.bind(ctx)

    cache = torch.arange(16., device="cpu")
    generator = torch.Generator(device="cpu").manual_seed(1)
    source = _State()
    source.cache, source.generator = cache, generator
    original = weakref.ref(source)
    truth = replace(truth, gs_t=[source])
    event = replace(decision(ctx, ctx.game_F[0], ctx.last_chosen13), chosen13=ctx.last_chosen13)
    before = rng_digest(), tensor_digest(ctx, cache, generator)
    observer, second = _Intrusive(), Telemetry()
    assert present.notify((observer, second), event, truth) is None
    assert (rng_digest(), tensor_digest(ctx, cache, generator)) == before
    assert len(observer.log) == 1 and observer.log == second.log
    copied_event, copied_truth = observer.saved
    assert not np.shares_memory(copied_event.chosen13, ctx.last_chosen13)
    assert not np.shares_memory(copied_event.fallback, event.fallback)
    assert not np.shares_memory(copied_truth.inputs_window, truth.inputs_window)
    assert copied_truth.gs_t[0].cache.data_ptr() != cache.data_ptr()
    assert copied_truth.gs_t[0].generator is not generator
    assert len(truth.game_t) == 1
    del truth, source
    gc.collect()
    assert original() is None
