"""T-F0-12 technical startup prefixes. No campaign, terminal result or score.

Run serially with pytest -s. One JSON row per passing configuration. Timings
are for batches of eight lanes. The last 128 ticks are common to all arms.
"""
from contextlib import ExitStack
from hashlib import sha256
import json
import os
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import pytest

from dwm import contract as rules
from dwm.farm.rngtape import tape_uniform
from dwm.farm.tracking import Trajectories
from dwm.registry import access, runtime
from dwm.registry.records import file_sha


pytestmark = [pytest.mark.sim, pytest.mark.weights, pytest.mark.slow]
_ARMS = ("A", "A0", "E-full", "E-matched", "Ea", "Es", "Xp", "Xz", "N2")
_SEEDS = tuple(range(20008, 20016))
_N = len(_SEEDS)
_WINDOW = 128


def _admit(arm, d):
    """Same technical seed and resource checks as T-DET-02, before loading."""
    assert arm in _ARMS and d == (0 if arm == "A0" else 12)
    assert rules.SEED_RANGES["F0-smoke"] == (_SEEDS[0], _SEEDS[-1])
    access.require("F0", phase="T-F0-12", record=False)
    rules.assert_d_allowed(d, "T-F0-12")
    access.require_seeds("F0-smoke", _SEEDS[0], _N, phase="T-F0-12")
    runtime.preflight(1)

    from dwm.farm.historical import _EXPECTED
    from farm.common import LIVE, REPO, SIM

    assert LIVE.resolve(strict=True) == REPO == Path(os.environ["MD"]).resolve(strict=True)
    lib = SIM / "build/melee_core/python-release/libmelee_core.so"
    assert Path(os.environ["MSL_CORE_LIBRARY"]) == lib
    folder = LIVE / "vendor/Faynt-Tournament/weights/Faynt-10M-Arena"
    files = {"MB": lib, "Arena/config.json": folder / "config.json",
             "Arena/model.safetensors": folder / "model.safetensors"}
    hashes = {key: file_sha(path) for key, path in files.items()}
    expected = {key: _EXPECTED[key] for key in files}
    if os.environ.get("DWM_CLOUD_WORKER"):
        from dwm.cloud.runtime import BINARY, TRACE, ROOT, worker
        doc = worker()
        assert doc["source"]["sim_binary_sha"] == expected["MB"]
        assert (ROOT / "trace.sha256").read_text() == TRACE
        assert doc["files"]["farm/melee-brute/build/melee_core/python-release/libmelee_core.so"]["sha256"] == BINARY
        expected["MB"] = BINARY
    assert hashes == expected
    return hashes


def _start(stack, arm, d):
    from farm.run import DATA, RING, STAGES, TIMER, Player, brain, seat_groups, stage_of
    from farm.checkpoint_es import CheckpointES
    from farm.faynt import FayntBrain, TapeStep
    from farm.present import (ArmA, ArmEAdapt, ArmEFull, ArmEMatched, ArmEShadow,
                              ArmX, FayntPresentBrain)
    from farm.scripted import ScriptedBrain
    import melee
    import melee_sim as msl
    from melee_llm.sim.state import SIM_STAGE

    prefix = ("neutral2:10M-Arena" if arm == "N2" else
              "present:10M-Arena,arm=" + rules.ARM_SPECS[arm])
    a = Player.parse(f"{prefix},delay={d},own=1,pseed=1,tape=1/FOX")
    b = Player.parse("scripted:walk/FOX")
    ports, groups = seat_groups(a, b, _N, dwm=True)
    assert ports == [1 + i % 2 for i in range(_N)]
    roles = {}
    for (kind, spec), seats in groups.items():
        role = "policy" if spec == a.spec else "rival"
        bot = brain(kind, spec, seats, _SEEDS[0], False, False, dwm=True,
                    campaign_seed=1, game_seeds=_SEEDS, role=role)
        if hasattr(bot, "close"):
            stack.callback(bot.close)
        roles[role] = (seats, bot)
    actor = roles["policy"][1]
    assert roles["policy"][0] == list(enumerate(ports))
    assert roles["rival"][0] == [(lane, 3 - p) for lane, p in enumerate(ports)]
    assert isinstance(roles["rival"][1], ScriptedBrain)
    assert actor.own and actor.delay == d and actor.pseed == 1
    assert isinstance(actor.step, TapeStep) and actor.neutral2 == (arm == "N2")
    if arm == "N2":
        assert type(actor) is FayntBrain
    else:
        types = {"A": ArmA, "A0": ArmA, "E-full": ArmEFull, "E-matched": ArmEMatched,
                 "Ea": ArmEAdapt, "Es": ArmEShadow, "Xp": ArmX, "Xz": ArmX}
        assert type(actor) is FayntPresentBrain and type(actor.arm) is types[arm]
        assert actor.observation_delay == (0 if arm == "E-full" else d)

    shadow = None
    if arm in {"Xp", "Xz"}:
        assert actor.arm.mode == ("persist" if arm == "Xp" else "zero")
        actor.attach_shadow(_N, DATA, True)
        shadow = actor.shadow
    env = stack.enter_context(msl.EnvBatch(batch_size=_N, length=RING, action_format="raw",
                                          data_dir=str(DATA), ucf_cardinals_1_0_enabled=True))
    if arm == "Es":
        shadow = stack.enter_context(CheckpointES(env, d, True))
        actor.attach_shadow(_N, DATA, True, sim=shadow.delivery)
    stages = [stage_of(i, STAGES) for i in range(_N)]
    for lane, seed in enumerate(_SEEDS):
        config = msl.MatchConfig(
            stage=SIM_STAGE[melee.Stage[stages[lane]]], seed=seed, max_frame=TIMER,
            ucf_cardinals_1_0_enabled=True,
            players=tuple(msl.PlayerConfig(melee.Character.FOX.value, controller_port=i)
                          for i in range(2)))
        env.configure_matches([config], env_ids=[lane])
        if shadow is not None:
            shadow.configure(lane, config)
    env.reset_all()
    if shadow is not None:
        shadow.reset(range(_N))
    return env, roles, shadow, dict(policy=a.name, rival=b.name, stages=stages, policy_ports=ports)


def _check_choice(actor, t, f):
    """f is the index into the tape. A negative value means no decision."""
    assert np.all(actor.consumed == (f >= 0))
    assert np.all(actor.step.logical_frame == max(f, -1))
    assert np.isfinite(actor.queued).all()
    if f >= 0:
        expected = [[tape_uniform(1, seed, f, "policy", head, 0)
                     for head in ("buttons", "main_stick")] for seed in _SEEDS]
        np.testing.assert_array_equal(actor.step.uniforms, expected)
    else:
        assert actor.step.uniforms is None
    if actor.neutral2:
        return
    decision = actor.decision
    assert (decision is not None) == (f >= 0)
    if decision is not None:
        assert not decision.fallback.any() and np.isfinite(decision.wm_ms) and decision.wm_ms >= 0
        assert [(s.lane, s.port, s.generation, s.logical_frame, s.physical_frame)
                for s in decision.seats] == [(i, p, 1, f, t) for i, p in actor.seats]
        np.testing.assert_array_equal(decision.chosen13, actor.queued[:, -1])
        np.testing.assert_array_equal(decision.chosen13, actor.last_chosen13)


def _prefix(arm, d, env, roles, shadow):
    from dwm.data.raw_control import PhysicalCodec
    from farm.common import Frame
    from farm.faynt import NEUTRAL
    from farm.scripted import pad

    actor, other = roles["policy"][1], roles["rival"][1]
    hist = Trajectories(_N, None, roles)
    first = 0 if arm in {"E-full", "N2"} else d
    queue = d if arm == "N2" else 0
    ticks = d + _WINDOW
    chosen = np.tile(NEUTRAL, (ticks, _N, 1))
    codecs = {p: PhysicalCodec(p) for p in (1, 2)}
    active = np.ones(_N, bool)
    fresh, has_input = active.copy(), np.zeros(_N, bool)
    inputs = np.zeros(_N, env.raw_action_view.dtype)
    tick_ms = np.empty(ticks)
    for t in range(ticks):
        assert env.t == t
        then = perf_counter_ns()
        if arm == "Es":
            shadow.prepare(inputs, has_input, fresh, active)
        frame = Frame(env.current_frame, inputs, has_input, fresh, active)
        raw = env.raw_action_view[t]
        for seats, bot in roles.values():
            for (lane, port), row in zip(seats, bot.act(frame), strict=True):
                raw[lane]["players"][port - 1] = row
        hist.record(raw["players"], active)
        if arm == "Es":
            assert shadow.ready.any() == (actor.decision is not None)
            mismatch = shadow.verify()
            assert not mismatch.any()
        env.step(active.astype(np.uint8))
        np.copyto(inputs, raw, where=active)
        has_input |= active
        fresh[:] = False
        tick_ms[t] = (perf_counter_ns() - then) / 1e6

        assert not env.terminal_view[t]["done"].any()
        _check_choice(actor, t, t - first)
        if t >= first:
            chosen[t] = actor.queued[:, -1]
        assert other.indices == [t + 1] * _N and np.isfinite(other.chosen).all()
        for lane, port in actor.seats:
            sent = chosen[t - queue, lane] if t >= first + queue else NEUTRAL
            walk = pad("walk", t, 3 - port)
            assert np.array_equal(other.chosen[lane], walk)
            for p, action in ((port, sent), (3 - port, walk)):
                actual = inputs[lane]["players"][p - 1]
                for key, value in codecs[p].raw(action).items():
                    assert actual[key] == value, (arm, lane, t, p, key)
        if shadow is not None:
            assert np.all(shadow.ready == (t >= d)) and not shadow.terminal.any()
            if t >= d and arm != "Es":
                assert np.all(shadow._last.steps == d) and not shadow._last.done.any()

    assert np.all(hist.frames == ticks) and np.all(hist.logical == ticks - first)
    assert actor.pressed == ticks * _N and np.all(tick_ms > 0)
    assert all(sum(actor.gate_by_lane[i].values()) == (ticks if arm == "N2" else 0)
               for i in range(_N))
    assert sum(actor.gate.values()) == (_N * ticks if arm == "N2" else 0)
    # TapeStep synchronously returns CPU pads. Tick latency includes physical
    # stepping, raw trajectory accounting and any mandatory Es verification.
    common = tick_ms[d:]
    p50, p99 = np.percentile(common, [50, 99])
    return dict(ticks=ticks, observation_delay=first, actuation_delay=queue,
                physical_frames=int(hist.frames.sum()), policy_decisions=int(hist.logical.sum()),
                pending_choices=queue * _N, emitted_choices=int(hist.logical.sum()) - queue * _N,
                first_decision_tick=first, first_decision_tick_ms=float(tick_ms[first]),
                prefix_ms=float(tick_ms.sum()), prefix_fps=float(_N * ticks * 1000 / tick_ms.sum()),
                window_ticks=_WINDOW, fps=float(_N * _WINDOW * 1000 / common.sum()),
                tick_ms_p50=float(p50), tick_ms_p99=float(p99), gate=dict(actor.gate),
                trajectory_sha256=sha256(b"".join(h.digest() for h in hist.commands)).hexdigest(),
                tape_sha256=sha256(b"".join(s["policy"].digest() for s in hist.streams)).hexdigest())


def _diagnostics(arm, actor, ticks):
    counts = dict(fallback_frames=0, wm_fail=0, es_mismatch_frames=0, pad_fill_steps=0)
    shadow = None
    if arm != "N2":
        assert np.all(actor.truth_counts == ticks)
        for lane in range(_N):
            result = actor.lane_diagnostics(lane)
            for key in ("fallback_frames", "wm_fail", "es_mismatch_frames"):
                counts[key] += result[key]
            tele = result["telemetry"]
            counts["pad_fill_steps"] += tele["pad_fill_steps"]
            if arm in {"Es", "Xp", "Xz"}:
                assert tele["shadow_rollouts"] == dict(total=_WINDOW, terminal=0, early_terminal=0,
                                                        native_steps=_WINDOW * actor.observation_delay)
            if arm == "Es":
                native = tele["native_images"]
                assert native["method"] == "checkpoint/full/v1" and native["pairs"] == _WINDOW
                assert native["reference"]["original"] == native["projected"]["original"]
        assert counts["pad_fill_steps"] == actor.pad_fill_steps
        assert not any(counts.values())
    if arm in {"Es", "Xp", "Xz"}:
        # A rollout is timed once per batch. Do not sum identical lane copies.
        ms = np.asarray(actor.shadow_ms)
        assert ms.shape == (_N, _WINDOW) and np.isfinite(ms).all() and (ms >= 0).all()
        assert np.all(ms == ms[0])
        p50, p99 = np.percentile(ms[0], [50, 99])
        shadow = dict(frames=_WINDOW * _N, batches=_WINDOW, ms_total=float(ms[0].sum()),
                      ms_p50=float(p50), ms_p99=float(p99),
                      verified_pairs=_N * _WINDOW if arm == "Es" else None)
    return dict(shadow=shadow, **counts)


def _requested_arms():
    # All nine built-ins use the same local Arena weights. Extra learned
    # checkpoints are gated separately when those policies are integrated.
    requested = os.environ.get("DWM_ARMS")
    if requested is None:
        return _ARMS
    values = requested.split(",")
    if len(set(values)) != len(values) or any(not v or v.strip() != v for v in values):
        raise ValueError("invalid DWM_ARMS request")
    supported = [v for v in values if v in _ARMS]
    if not supported:
        raise ValueError("no technical arm requested")
    return supported


@pytest.mark.parametrize("arm", _requested_arms())
def test_arm_startup(arm, tmp_path, monkeypatch, request):
    assert not hasattr(request.config, "workerinput"), "technical prefixes require serial pytest"
    d = 0 if arm == "A0" else 12
    hashes = _admit(arm, d)
    monkeypatch.chdir(tmp_path)
    with ExitStack() as stack:
        started = perf_counter_ns()
        env, roles, shadow, setup = _start(stack, arm, d)
        import torch
        torch.cuda.synchronize()
        load_ms = (perf_counter_ns() - started) / 1e6
        stats = _prefix(arm, d, env, roles, shadow)
        diag = _diagnostics(arm, roles["policy"][1], stats["ticks"])
    row = dict(kind="technical_prefix", arm=arm, design_D=d, lanes=_N, seeds=_SEEDS,
               campaign_seed=1, ucf=True, load_ms=load_ms, hashes=hashes, **setup, **stats, **diag)
    line = json.dumps(row, sort_keys=True, allow_nan=False)
    (tmp_path / "startup.json").write_text(line + "\n", encoding="utf-8")
    print("\n" + line, flush=True)
