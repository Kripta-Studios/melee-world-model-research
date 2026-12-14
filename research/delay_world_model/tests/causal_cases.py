"""CPU fixtures for the observation-delay boundary. No model or replay I/O."""
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import pickle
import random
from types import SimpleNamespace

import numpy as np
import torch

from dwm.contract import ARM_SPECS
from dwm.data import leak
from dwm.farm.rngtape import Tape, choose, tape_uniform
from dwm.fixtures import SEEDS
from farm import present
from farm.faynt import NEUTRAL, controller_of


DELAY = 6


def causal_specs():
    """Always exercise the fixture baseline. Ready causal models join the same tests."""
    names = os.environ.get("DWM_ARMS", "")
    entries = {}
    if "DWM_REG" in os.environ and (not names or any(ARM_SPECS.get(a) == "M" for a in names.split(","))):
        path = Path(os.environ["DWM_REG"]) / "arms.json"
        if path.is_symlink():
            raise ValueError("unapproved arm registry")
        for item in json.loads(path.read_bytes()):
            if item["ready"] is True:
                entries[item["arm"]] = item
    requested = names.split(",") if names else list(entries)
    direct = {"N2", "C0", "CD1", "CD2", "CD4", "CD6", "CD12", "CM", "CQ-pad", "CQ-full",
              "CDAG", "CQ-full-DAG", "C18", "R", "P"}
    if len(set(requested)) != len(requested) or set(requested) - ARM_SPECS.keys() - direct:
        raise ValueError("unexpected scientific arm list")
    opts = {"A": "arm=A"}
    for arm in requested:
        if ARM_SPECS.get(arm) == "M":
            if arm not in entries or not entries[arm]["checkpoint"]:
                raise ValueError(f"missing ready causal checkpoint for {arm}")
            opts[arm] = f"arm=M,wm={entries[arm]['checkpoint']},opp=persist"
    return {name: f"present:10M-Arena,{spec},delay={DELAY},own=1,tape=1" for name, spec in opts.items()}


def frozen(x):
    a = np.array(x, copy=True)
    a.setflags(write=False)
    return a


def synthetic():
    """One FX-SYNTH seat. The three pad sources and both players are distinct."""
    import slippi_ai.types as types

    ad = leak.e1_module("adapter_faynt")
    e = leak.authority()
    row = np.zeros((2, 33), np.float32)
    row[:, e.CONT.index("percent")] = [12.75, 38.5]
    row[:, e.CONT.index("pos_x")] = [-4, 0]
    row[:, e.CONT.index("pos_y")] = [1, 2]
    row[:, e.CONT.index("shield")] = [10, 20]
    row[:, e.I_ACT] = [14, 33]
    row[:, e.I_FAC] = [1, -1]
    row[:, e.I_AIR] = [0, 1]
    row[:, e.I_HRT] = [1, 0]
    row[:, e.I_JMP] = [2, 1]
    row[:, e.I_STK] = 4
    game = ad.to_slippi(ad.game_from_row(row, characters=(1, 1), stage_external=31, frame_id=27), types)
    pad = NEUTRAL.copy()
    pad[[0, 1, 4, 9]] = [.12345, .89765, .337, 1.]
    game = game._replace(p0=game.p0._replace(controller=controller_of(pad)))
    rows = np.tile(row, (1, 16, 1, 1))
    rows[0, :, :, e.CONT.index("action_frame")] = np.arange(16)[:, None]
    queue = np.zeros((1, DELAY, 14), np.float32)
    queue[0, :, 8] = np.arange(DELAY) + 1
    raw = np.zeros((1, DELAY, 2), dtype=[("buttons", "<u2"), ("main_x", "i1"), ("main_y", "i1"),
                                         ("c_x", "i1"), ("c_y", "i1"), ("l", "u1"), ("r", "u1")])
    raw["main_x"][0, :, 0] = queue[0, :, 8]
    seat = present.CausalSeat(0, 1, 1, 150, 150+DELAY)
    ctx = present.CausalBatch(
        game_F=[game], last_chosen13=frozen(pad[None]), hist_rows=frozen(rows),
        hist_items=frozen(np.zeros((1, 16, 4, 7), np.float32)), history_mask=frozen(np.ones((1, 16), bool)),
        own_queue14=frozen(queue), own_queue_raw=frozen(raw[:, :, 0]), queue_mask=frozen(np.ones((1, DELAY), bool)),
        D=frozen([DELAY]), opp_last14=frozen(np.zeros((1, 14), np.float32)), stage=frozen([4]),
        frame_id_F=frozen([27]), items_state=[present.ItemCausalState((), (), (), tuple(reversed(range(15))))],
        reset=frozen([False]), seats=(seat,))
    truth = present.OracleBatch([SimpleNamespace(frame=27+DELAY)], [game], frozen(raw), [()])
    return ctx, truth


def decision(ctx, game, pad):
    return present.FrozenDecision(ctx.seats, (game,), frozen(pad), frozen([False]), 0.)


def rng_digest():
    state = random.getstate(), np.random.get_state(), torch.get_rng_state().numpy()
    return hashlib.sha256(pickle.dumps(state, protocol=5)).digest()


def tensor_digest(ctx, cache, generator):
    arrays = [(name, value.dtype.descr, value.shape, value.tobytes(), value.flags.writeable)
              for name, value in vars(ctx).items() if isinstance(value, np.ndarray)]
    return hashlib.sha256(pickle.dumps((arrays, cache.numpy(), generator.get_state().numpy()),
                                       protocol=5)).digest()


class Telemetry:
    """Exercise the real Observer interface with a private stream and noisy diagnostics."""

    def __init__(self):
        self.log = []

    def observe(self, decision, truth):
        frame = decision.seats[0].logical_frame
        uniform = tape_uniform(1, SEEDS[0], frame, "telemetry", "tele", 0)
        err = float(decision.presented[0].p1.x - truth.game_t[0].p1.x)
        self.log.append((frame, uniform, err))
        # A third-party diagnostic may also touch the process-global generators.
        random.random()
        np.random.random()
        torch.rand(3, device="cpu")


def telemetry_run(ctx, truth, fx_toy, tape, period):
    """Twenty real CPU gradient updates interleaved with frozen decision notifications."""
    python, numpy = random.getstate(), np.random.get_state()
    observer = Telemetry()
    policy = Tape(1, [SEEDS[0]], "policy")
    identity, add = fx_toy
    history = []
    try:
        with torch.random.fork_rng(devices=[]):
            random.seed(1)
            np.random.seed(1)
            torch.default_generator.manual_seed(1)
            weight = torch.tensor([[.3, -.2], [-.1, .4]], requires_grad=True, device="cpu")
            for f in range(20):
                seat = replace(ctx.seats[0], logical_frame=f, physical_frame=f+DELAY)
                step = replace(ctx, seats=(seat,))
                game, = present.dispatch(present.ArmA(), step, truth).games
                draws = policy.at(np.asarray([f]))
                np.testing.assert_array_equal(draws, tape[f, :1])
                x = identity(np.asarray([[game.p0.x, game.p1.x]], dtype=np.float32))
                x = add.predict(x, step.own_queue14[:, :, 8:10])
                features = torch.from_numpy(x / 32.) + torch.rand(1, 2, device="cpu")
                logits = features @ weight
                button = choose(logits.detach(), draws[:, 0], 1.)
                stick = choose(logits.detach() + torch.stack((button, -button), dim=1), draws[:, 1], 1.)
                pad = NEUTRAL.copy()
                pad[5], pad[0] = int(button[0]), int(stick[0])
                event = decision(step, game, pad[None])
                if period and not f % period:
                    present.notify((observer,), event, truth)
                # All three global RNGs influence updates. A leaking observer
                # changes the weight trace even if sampled labels coincide.
                target = torch.tensor([[random.random(), np.random.random()]], dtype=torch.float32)
                (logits - target).square().mean().backward()
                with torch.no_grad():
                    weight.add_(weight.grad, alpha=-.05)
                    weight.grad = None
                history.append((event.chosen13.tobytes(), draws.tobytes(), weight.detach().numpy().tobytes()))
    finally:
        random.setstate(python)
        np.random.set_state(numpy)
    return history, observer.log
