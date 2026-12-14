"""True-state command comparator for R3 §06.9.

Feed one detached physical Frame after both decisions on *every* tick, starting
at reset. Compare the returned pad with the choice sent at that tick. A direct
actor must retain its chosen13 until emission. A Present actor has already
waited. Neither path compares the applied controller in the observation.
"""
from __future__ import annotations

from contextlib import contextmanager
import math
from numbers import Real
import random
from types import MappingProxyType

import numpy as np

from dwm.farm.rngtape import integer


_EMPTY = MappingProxyType({})


@contextmanager
def _isolated():
    """Include lazy construction, parser calls and failures in RNG isolation."""
    import torch

    python, numpy = random.getstate(), np.random.get_state()
    try:
        devices = range(torch.cuda.device_count()) if torch.cuda.is_initialized() else []
        with torch.random.fork_rng(devices=devices), torch.no_grad():
            yield
    finally:
        random.setstate(python)
        np.random.set_state(numpy)


def _new_brain(seats, campaign_seed, game_seeds, delay, temperature):
    """Reuse the official A0/A0w parser, own feedback and conditional TapeStep."""
    import torch
    from farm.faynt import FayntBrain

    spec = f"faynt:10M-Arena,delay=0,own=1,tape=1,temperature={temperature}"
    if delay:
        spec += f",warmup={delay}"
    # Normally the actor has already created its CUDA context. Cover a
    # standalone reference which is the first GPU client as well.
    devices = [] if torch.cuda.is_initialized() else range(torch.cuda.device_count())
    with torch.random.fork_rng(devices=devices):
        brain = FayntBrain(spec, list(seats), check=False, graph=False, dwm=True,
                           campaign_seed=campaign_seed, game_seeds=game_seeds, role="policy")
        brain.model.requires_grad_(False)
    return brain


class D0Reference:
    """A private Arena with an immutable lane -> (logical F, packed pad) result.

    game_seeds and the boolean sampled mask are indexed by lane. seats follows
    the actor's exact batch order. delay is the *effective* warm-up (zero for
    E-full). DWM starts all lanes together and never reuses a finished lane.

    A sampled batch keeps all B model rows, even at rate 1/8. Replacing omitted
    seats by duplicates of a sampled seat keeps shapes and selected row offsets
    identical to A0/A0w without parsing any unsampled observations. Duplicates
    have independent parser and cache rows and never enter the denominator.
    The private brain sees no actor, simulator, policy tensors or generators.
    """

    def __init__(self, campaign_seed, game_seeds, seats, sampled, *, delay=0, temperature=1.0):
        self._campaign = integer(campaign_seed)
        self._seeds = tuple(map(integer, game_seeds))
        self._delay = integer(delay)
        if self._delay > 18:
            raise ValueError("invalid reference warm-up")
        if (isinstance(temperature, (bool, np.bool_)) or not isinstance(temperature, Real)
                or not math.isfinite(temperature) or temperature <= 0):
            raise ValueError("invalid reference temperature")
        self._temperature = float(temperature)
        seats = tuple((integer(lane), integer(port)) for lane, port in seats)
        n = len(self._seeds)
        mask = np.asarray(sampled)
        if (not n or len(set(self._seeds)) != n or len(seats) != n
                or {lane for lane, _ in seats} != set(range(n))
                or any(port not in (1, 2) for _, port in seats)
                or mask.dtype != np.bool_ or mask.shape != (n,)):
            raise ValueError("one game seed, policy seat and boolean sample flag per lane")
        self._selected = tuple((i, lane) for i, (lane, _) in enumerate(seats) if mask[lane])
        filler = seats[self._selected[0][0]] if self._selected else None
        self._seats = tuple(s if mask[s[0]] else filler for s in seats) if self._selected else ()
        self._brain = None
        self._last = {}
        self._t = self._steps = self._references = 0

    def _active(self, frame):
        n = len(self._seeds)
        if any(a.shape != (n,) for a in (frame.obs, frame.inputs)) or any(
                a.shape != (n,) or a.dtype != np.bool_
                for a in (frame.active, frame.has_input, frame.fresh)):
            raise ValueError("misaligned physical frame")
        live = {}
        for i, lane in self._selected:
            if not frame.active[lane]:
                continue
            if frame.fresh[lane] != (self._t == 0) or frame.has_input[lane] != (self._t > 0):
                raise ValueError("unexpected reference reset or missing input")
            fid = int(frame.obs[lane]["frame_id"])
            if self._t and (lane not in self._last or fid != self._last[lane] + 1):
                raise ValueError("reference lane restarted or physical frame skipped")
            live[lane] = fid
        self._last = live
        return tuple((i, lane) for i, lane in self._selected if lane in live)

    def observe(self, frame):
        """Return selected live choices at t >= D, keyed by lane with F=t-D."""
        if not self._selected:
            return _EMPTY
        live = self._active(frame)
        f = self._t - self._delay
        self._t += 1
        if not live:
            return _EMPTY
        # A partial start would leave empty rows in the native all-at-once
        # parser batch. A lane can finish at any later physical tick.
        if self._t == 1 and len(live) != len(self._selected):
            raise ValueError("sampled reference seats must start together")
        with _isolated():
            if self._brain is None:
                self._brain = _new_brain(self._seats, self._campaign, self._seeds,
                                         self._delay, self._temperature)
            brain = self._brain
            brain.act(frame)
            if f < 0:
                if brain.consumed.any() or brain.step.uniforms is not None:
                    raise RuntimeError("reference advanced during neutral warm-up")
                return _EMPTY
            out = {}
            for i, lane in live:
                if not brain.consumed[i] or brain.step.logical_frame[i] != f:
                    raise RuntimeError("reference tape clock disagrees with emission")
                pad = brain.queued[i, -1]
                if pad.shape != (13,) or not np.isfinite(pad).all():
                    raise RuntimeError("invalid packed reference")
                out[lane] = (f, tuple(map(float, pad)))
            self._steps += 1
            self._references += len(out)
            return MappingProxyType(out)

    def report(self):
        """JSON-friendly accounting for this batch, excluding parser-only warm-up."""
        rows = len(self._seeds) * self._steps
        return dict(batch_size=len(self._seeds), sampled_seats=len(self._selected),
                    model_loaded=self._brain is not None, model_steps=self._steps,
                    model_rows=rows, reference_frames=self._references,
                    padding_rows=rows - self._references, delay=self._delay,
                    temperature=self._temperature)
