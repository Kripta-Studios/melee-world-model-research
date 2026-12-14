"""CPU-only T-LEAK-08. Two F0 smoke seats, twenty physical steps at D=0."""
from dataclasses import replace
import gc
import json
import weakref

import numpy as np
import pytest
import torch

from causal_cases import decision, frozen, rng_digest, synthetic
from dwm.data import leak, simlog
from dwm.data.raw_control import PhysicalCodec, decode_raw
from dwm.farm.rngtape import Tape, choose, tape_uniform
from dwm.farm.telemetry import Telemetry
from dwm.fixtures import SEEDS
from dwm.registry import access
from farm import present
from farm.faynt import NEUTRAL


class _Observation:
    def __init__(self, frame):
        self.frame = frame


def _logger(root):
    return simlog.SimLog(
        root, match_configs=[dict(seed=s, stage=31) for s in SEEDS], delays=[[0, 0], [0, 0]],
        kinds=[["present", "scripted"], ["scripted", "present"]],
        metadata=[dict(seed=s, policy_port=i+1) for i, s in enumerate(SEEDS)],
        rival_spec="scripted:neutral/FOX", chunk_frames=8)


def _run(ctx, truth, fx_toy, tape, *, root=None, rate=None):
    """Keep weights, policy tape and generator private to the toy learner."""
    telemetry = Telemetry(1, SEEDS, rate=rate) if rate is not None else None
    log = _logger(root) if root is not None else None
    observers = tuple(x for x in (telemetry, log) if x is not None)
    if log is not None:
        log.reset(np.full(2, 27, dtype=np.int32))

    identity, add = fx_toy
    policy = Tape(1, SEEDS, "policy")
    generator = torch.Generator(device="cpu").manual_seed(7)
    weight = torch.tensor([[.3, -.2], [-.1, .4]], requires_grad=True, device="cpu")
    previous = np.tile(NEUTRAL, (2, 1))
    codecs = [PhysicalCodec(1), PhysicalCodec(2)]
    raw_dtype = ctx.own_queue_raw.dtype
    raw = np.zeros(2, dtype=[("players", raw_dtype, (2,))])
    game, = ctx.game_F
    games = (game, game._replace(p0=game.p1, p1=game.p0))
    history = []
    for f in range(20):
        state = identity(np.asarray([[g.p0.x, g.p1.x] for g in games], np.float32))
        x = add.predict(state / 32., previous[:, None, :2])
        features = torch.from_numpy(x) + torch.rand(2, 2, generator=generator, device="cpu")
        logits = features @ weight
        draws = policy.at(np.full(2, f))
        np.testing.assert_array_equal(draws, tape[f])
        button = choose(logits.detach(), draws[:, 0], 1.)
        stick = choose(logits.detach() + torch.stack((button, -button), dim=1), draws[:, 1], 1.)
        pads = np.tile(NEUTRAL, (2, 1))
        pads[:, 5] = button.numpy()
        pads[:, 0] = .25 + .5 * stick.numpy()
        seats = tuple(present.CausalSeat(i, i+1, 1, f, f) for i in range(2))
        event = present.FrozenDecision(seats, games, frozen(pads), frozen([False, False]), .125)
        oracle = replace(truth, gs_t=[_Observation(27+f), _Observation(27+f)], game_t=list(games),
                         inputs_window=frozen(np.zeros((2, 0, 2), dtype=raw_dtype)), items_t=[(), ()])
        for i, codec in enumerate(codecs):
            for name, value in codec.raw(pads[i]).items():
                raw["players"][i, i][name] = value
        before = rng_digest()
        if observers:
            assert present.notify(observers, event, oracle) is None
        if log is not None:
            log.pre_step(raw.copy())
            log.post_step(np.full(2, 28+f, dtype=np.int32), raw.copy(), np.full(2, f == 19))
        assert before == rng_digest()
        np.testing.assert_array_equal(event.chosen13, pads)
        target = torch.rand(2, 2, device="cpu", generator=generator)
        (logits - target).square().mean().backward()
        with torch.no_grad():
            weight.add_(weight.grad, alpha=-.05)
            weight.grad = None
        previous = pads
        history.append((event.chosen13.tobytes(), raw.tobytes(), draws.tobytes(),
                        weight.detach().numpy().tobytes(), generator.get_state().numpy().tobytes()))

    if log is not None:
        log.close()
        for lane in range(2):
            recording = simlog.read_game(root, lane=lane, generation=1)
            np.testing.assert_array_equal(recording["frame_age"], np.arange(21))
            np.testing.assert_array_equal(recording["done"], np.arange(21) == 20)
            available = recording["available_mask"]["chosen13"]
            np.testing.assert_array_equal(available[:, lane], np.arange(21) < 20)
            assert not available[:, 1-lane].any()
            np.testing.assert_array_equal(recording["sent_raw"][:-1], recording["applied_raw"][1:])
            for f, (chosen, sent, *_) in enumerate(history):
                archived = recording["chosen13"][f, lane]
                expected = np.frombuffer(chosen, dtype=NEUTRAL.dtype).reshape(2, 13)
                np.testing.assert_array_equal(archived, expected[lane])
                assert recording["sent_raw"][f].tobytes() == np.frombuffer(sent, dtype=raw.dtype)[lane].tobytes()
    if telemetry is not None:
        for lane, seed in enumerate(SEEDS):
            sampled = tape_uniform(1, seed, 0, "telemetry", "tele", 0) < rate
            summary = telemetry.summary(lane)
            assert summary["sampled"] == sampled and summary["observed_frames"] == 20
            assert summary["sampled_frames"] == (20 if sampled else 0)
            assert [r["logical_frame"] for r in telemetry.frames(lane)] == (list(range(20)) if sampled else [])
            assert summary["anim_acc_opp"] == (1. if sampled else None)
            assert summary["pos_rmse_self"] == (0. if sampled else None)
            assert summary["cmd_agree_d0"] is None and summary["unavailable"]["cmd_agree_d0"]
            json.dumps(summary, allow_nan=False)
    return history


def compare_observers(fx_toy, fx_tape, tmp_path, monkeypatch):
    ctx, truth = synthetic()
    ctrl = leak.authority().CTRL0
    initial = ctx.hist_rows[0, -1].copy()
    items = ctx.hist_items[0, -1].copy()
    registry = tmp_path / "registry"
    registry.mkdir()
    (registry / "rivals.json").write_text(json.dumps(
        {"neutral": dict(sha256="f"*64, reserved=False, delay=0)}))
    monkeypatch.setattr(access, "registry", lambda: registry)
    monkeypatch.setenv("DWM_SIMLOG_DIR", str(tmp_path))

    # Replace only the native-state decoder. Decision matching, real press,
    # pre/post-step accounting, chunk boundaries and publication are production.
    def frame(state_row, applied_row):
        rows = initial.copy()
        if applied_row is not None:
            for p in (0, 1):
                rows[p, ctrl:ctrl+14] = decode_raw(applied_row["players"][p])
        return int(state_row), rows, items.copy()

    monkeypatch.setattr(simlog, "_frame", frame)
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        args = (ctx, truth, fx_toy, fx_tape)
        baseline = _run(*args)
        assert len(baseline) == 20 and len({step[3] for step in baseline}) == 20
        assert len({step[0] for step in baseline}) > 1
        assert _run(*args, rate=1) == baseline
        for index, rate in enumerate((None, 0, 1/16, 1)):
            assert _run(*args, root=tmp_path / f"attempt-{index}", rate=rate) == baseline
    finally:
        torch.set_num_threads(threads)


def mixed_sample():
    ctx, truth = synthetic()
    game, = ctx.game_F
    # Find a mixed technical example without conditioning on a policy outcome.
    seed = next(c for c in range(256)
                if sum(tape_uniform(c, s, 0, "telemetry", "tele", 0) < 1/16 for s in SEEDS) == 1)
    for rate in (1/16, 1/8):
        a = Telemetry(seed, SEEDS, rate=rate)
        b = Telemetry(seed, reversed(SEEDS)) if rate == 1/8 else Telemetry(seed, reversed(SEEDS), rate=rate)
        # Feed one valid seat at a time. The lane that stops at 8 is never
        # notified again, even as the other game advances through frame 19.
        for f in range(20):
            for lane in range(2):
                if lane == 1 and f >= 8:
                    continue
                p = game.p1._replace(x=game.p1.x + lane + 1)
                event = decision(ctx, game._replace(p1=p), ctx.last_chosen13)
                for t, i in ((a, lane), (b, 1-lane)):
                    seat = present.CausalSeat(i, lane+1, 1, f, f+6)
                    t.observe(replace(event, seats=(seat,)), truth)
        for lane, s in enumerate(SEEDS):
            expected = tape_uniform(seed, s, 0, "telemetry", "tele", 0) < rate
            summary = a.summary(lane)
            n = 8 if lane else 20
            assert summary == b.summary(1-lane)
            assert summary["sampled"] == expected and summary["observed_frames"] == n
            assert summary["pos_rmse_opp"] == (lane+1 if expected else None)
            assert a.frames(lane) == b.frames(1-lane)
            assert len(a.frames(lane)) == (n if expected else 0)
        with pytest.raises(ValueError):
            a.observe(replace(event, seats=(present.CausalSeat(0, 1, 2, 20, 26),)), truth)
    for bad in (-1, 1.5, True, float("nan")):
        with pytest.raises(ValueError):
            Telemetry(seed, SEEDS, rate=bad)
    with pytest.raises(ValueError):
        Telemetry(seed, [SEEDS[0], SEEDS[0]])


def sampling_and_metrics():
    ctx, truth = synthetic()
    truth = replace(truth, gs_t=[_Observation(33)])
    game, = ctx.game_F
    t = Telemetry(1, SEEDS, rate=1)
    altered = game._replace(p0=game.p0._replace(x=game.p0.x+3, y=game.p0.y+4),
                            p1=game.p1._replace(action=game.p1.action+1))
    for f in range(3):
        pad = np.tile(NEUTRAL, (1, 1))
        pad[0, 0] = .5 if not f else 1.
        event = replace(decision(ctx, altered, pad),
                        seats=(present.CausalSeat(0, 2, 1, f, f+6),),
                        fallback=frozen([f == 1]), wm_ms=float(f))
        ref = pad[0].copy()
        if f == 1:
            ref[5] = 1.
        pred, observed = np.zeros((2, 2, 3), dtype=bool)
        pred[0, 0] = f in (0, 1)
        observed[0, 0] = f in (0, 2)
        before = rng_digest()
        t.observe(event, truth)
        t.supplement(0, f, reference13=ref, predicted_events=pred, true_events=observed,
                     sd=f == 1, recovery=("none", "ok", "fail")[f])
        assert rng_digest() == before
        with pytest.raises(ValueError):
            t.supplement(0, f, sd=False)
        refs = [weakref.ref(x) for x in (event.chosen13, event.fallback, ref, observed, pred)]
        del event, ref, observed, pred
        assert all(r() is None for r in refs)
    with pytest.raises(ValueError):
        t.supplement(0, 1, sd=True)
    summary = t.summary(0)
    assert summary["anim_acc_self"] == 1. and summary["anim_acc_opp"] == 0.
    assert summary["pos_rmse_self"] == 5. and summary["pos_rmse_opp"] == 0.
    assert summary["wm_ms_p50"] == 1. and summary["wm_ms_p99"] == pytest.approx(1.98)
    assert summary["cmd_agree_d0"] == 2/3 and summary["stick_change_rate"] == .5
    assert summary["event_f1"] == .5 and not summary["unavailable"]
    assert summary["sd_count"] == summary["recoveries_ok"] == summary["recoveries_fail"] == 1
    assert summary["fallback_frames"] == 1 and t.summary(1)["observed_frames"] == 0
    detail = t.frames(0)
    assert [r["physical_frame"] for r in detail] == [6, 7, 8]
    detail[0]["pos_sqerr_self"] = 0.
    assert t.frames(0)[0]["pos_sqerr_self"] == 25.
    refs = [weakref.ref(x) for x in (truth.gs_t[0], truth.inputs_window, ctx.hist_rows)]
    del truth, ctx
    gc.collect()
    assert all(r() is None for r in refs)
    json.dumps([t.summary(0), t.summary(1), t.frames(0)], allow_nan=False)
