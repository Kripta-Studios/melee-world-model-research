"""Post-decision diagnostics for one policy in a DWM batch (R3 04 §3, 06 §9)."""
from __future__ import annotations

from array import array
from dataclasses import dataclass, field
import math
from numbers import Real
from typing import NamedTuple

import numpy as np

from dwm.farm.rngtape import integer, tape_uniform


class _Player(NamedTuple):
    action: int
    x: float
    y: float


class _Reading(NamedTuple):
    p0: _Player
    p1: _Player


def _reading(game):
    """Copy only the six physical scalars required by telemetry."""
    return _Reading(*(_Player(int(p.action), float(p.x), float(p.y)) for p in (game.p0, game.p1)))


class _Frame(NamedTuple):
    """Only scalars cross the lifetime of an observer call."""
    logical_frame: int
    physical_frame: int
    fallback: bool
    wm_ms: float
    anim_match_self: bool
    anim_match_opp: bool
    pos_sqerr_self: float
    pos_sqerr_opp: float


@dataclass(slots=True)
class _Game:
    sampled: bool
    port: int | None = None
    generation: int | None = None
    logical: int | None = None
    physical: int | None = None
    command: tuple = ()
    fallback: int = 0
    changes: int = 0
    latency: array = field(default_factory=lambda: array("d"))
    detail: list[_Frame] = field(default_factory=list)
    supplied: set = field(default_factory=set)
    commands: int = 0
    matches: int = 0
    event_frames: int = 0
    true_positives: int = 0
    positives: int = 0
    sd_frames: int = 0
    self_destructs: int = 0
    recovery_frames: int = 0
    recovered: int = 0
    failed: int = 0


def _distance2(a, b):
    dx, dy = float(a.x) - float(b.x), float(a.y) - float(b.y)
    result = dx*dx + dy*dy
    if not math.isfinite(result):
        raise ValueError("nonfinite telemetry position")
    return result


class Telemetry:
    """One seed per physical lane, one valid policy seat per game, no lane reuse.

    The private tape draw is fixed for the whole game, independent of lane order,
    port, delay and arm. Only selected games retain frame detail or read truth.
    All games have compact latency samples for exact quantiles and counters for
    reliability and main-stick changes. No policy, environment or tensor is held.
    """

    def __init__(self, campaign_seed, game_seeds, *, rate=1/8):
        if (isinstance(rate, (bool, np.bool_)) or not isinstance(rate, Real)
                or not 0 <= rate <= 1):
            raise ValueError("invalid game sampling probability")
        seed = integer(campaign_seed)
        seeds = tuple(map(integer, game_seeds))
        if not seeds or len(set(seeds)) != len(seeds):
            raise ValueError("expected one distinct game seed per lane")
        self.rate = float(rate)
        self._games = tuple(_Game(bool(tape_uniform(seed, s, 0, "telemetry", "tele", 0) < rate))
                            for s in seeds)

    def _game(self, lane):
        i = integer(lane)
        if i >= len(self._games):
            raise ValueError("unknown telemetry lane")
        return self._games[i]

    def sampled(self, lane):
        """Return the original immutable selection, indexed by physical lane."""
        return self._game(lane).sampled

    def observe(self, decision, truth) -> None:
        """Receive copied FrozenDecision and OracleBatch from present.notify."""
        n = len(decision.seats)
        pads, fb = np.asarray(decision.chosen13), np.asarray(decision.fallback)
        ms = float(decision.wm_ms)
        if (len(decision.presented) != n or pads.shape != (n, 13) or fb.shape != (n,)
                or fb.dtype != np.bool_ or not np.isfinite(pads).all()
                or not math.isfinite(ms) or ms < 0):
            raise ValueError("malformed frozen decision")
        seen = set()
        for i, seat in enumerate(decision.seats):
            lane, port, generation = map(integer, (seat.lane, seat.port, seat.generation))
            f, t = map(integer, (seat.logical_frame, seat.physical_frame))
            game = self._game(lane)
            if lane in seen or port not in (1, 2) or t < f:
                raise ValueError("invalid telemetry routing")
            seen.add(lane)
            if game.logical is not None and (
                    (port, generation) != (game.port, game.generation)
                    or f != game.logical + 1 or t != game.physical + 1):
                raise ValueError("changed game or discontinuous telemetry frames")
            if game.sampled:
                if len(truth.game_t) != n:
                    raise ValueError("oracle batch not aligned with valid seats")
                a, b = decision.presented[i], truth.game_t[i]
                game.detail.append(_Frame(
                    f, t, bool(fb[i]), ms, bool(a.p0.action == b.p0.action),
                    bool(a.p1.action == b.p1.action), _distance2(a.p0, b.p0), _distance2(a.p1, b.p1)))
            command = tuple(map(float, pads[i]))
            if game.command:
                game.changes += game.command[:2] != command[:2]
            game.port, game.generation = port, generation
            game.logical, game.physical, game.command = f, t, command
            game.fallback += int(fb[i])
            game.latency.append(ms)
            game.supplied.clear()

    def supplement(self, lane, logical_frame, *, reference13=None, predicted_events=None,
                   true_events=None, sd=None, recovery=None) -> None:
        """Attach external measurements after observe, before the next decision.

        reference13 is the same-tape D0 reference command. Event masks are
        [self, opp] × [action change, hitstun onset, stock loss] as in E1.
        sd is a self-destruct flag, recovery is 'none', 'ok' or 'fail'.
        Omission indicates an unavailable measurement. Each source may report
        once per valid frame. No supplied arrays or external readers are kept.
        """
        g = self._game(lane)
        if g.logical != integer(logical_frame):
            raise ValueError("supplement must match the current frozen decision")
        sources = {key for key, value in (("command", reference13), ("events", predicted_events),
                                           ("sd", sd), ("recovery", recovery)) if value is not None}
        if (not sources or g.supplied & sources
                or (predicted_events is None) != (true_events is None)):
            raise ValueError("empty, duplicate or unpaired telemetry supplement")
        if reference13 is not None:
            ref = np.asarray(reference13)
            if ref.shape != (13,) or not np.isfinite(ref).all():
                raise ValueError("invalid D0 reference")
        if predicted_events is not None:
            pred, actual = np.asarray(predicted_events), np.asarray(true_events)
            if any(a.shape != (2, 3) or a.dtype != np.bool_ for a in (pred, actual)):
                raise ValueError("expected boolean [2,3] event masks")
        if sd is not None and not isinstance(sd, (bool, np.bool_)):
            raise ValueError("expected an explicit self-destruct flag")
        if recovery is not None and recovery not in ("none", "ok", "fail"):
            raise ValueError("invalid recovery outcome")
        g.supplied.update(sources)
        if reference13 is not None:
            g.commands += 1
            g.matches += tuple(map(float, ref)) == g.command
        if predicted_events is not None:
            g.event_frames += 1
            g.true_positives += int(np.count_nonzero(pred & actual))
            g.positives += int(np.count_nonzero(pred) + np.count_nonzero(actual))
        if sd is not None:
            g.sd_frames += 1
            g.self_destructs += int(sd)
        if recovery is not None:
            g.recovery_frames += 1
            g.recovered += int(recovery == "ok")
            g.failed += int(recovery == "fail")

    def frames(self, lane):
        """Detached, regenerable detail, separate from the compact result row."""
        return [frame._asdict() for frame in self._game(lane).detail]

    def summary(self, lane):
        """JSON values in policy perspective, with explicit missingness and coverage."""
        g = self._game(lane)
        n, m = len(g.latency), len(g.detail)
        out = dict(sampled=g.sampled, telemetry_rate=self.rate, observed_frames=n,
                   sampled_frames=m, fallback_frames=g.fallback, stick_transitions=max(n-1, 0),
                   cmd_reference_frames=g.commands, event_frames=g.event_frames,
                   sd_frames=g.sd_frames, recovery_frames=g.recovery_frames, unavailable={})

        def metric(key, value, reason):
            out[key] = value
            if value is None:
                out["unavailable"][key] = reason

        p50, p99 = map(float, np.percentile(g.latency, (50, 99))) if n else (None, None)
        metric("wm_ms_p50", p50, "no_decisions")
        metric("wm_ms_p99", p99, "no_decisions")
        metric("stick_change_rate", g.changes/(n-1) if n > 1 else None, "no_transitions")
        missing = "game_not_sampled" if not g.sampled else "no_decisions"
        for role in ("self", "opp"):
            acc = sum(getattr(r, "anim_match_"+role) for r in g.detail) / m if m else None
            rms = math.sqrt(math.fsum(getattr(r, "pos_sqerr_"+role) for r in g.detail) / m) if m else None
            metric("anim_acc_"+role, acc, missing)
            metric("pos_rmse_"+role, rms, missing)
        metric("cmd_agree_d0", g.matches/g.commands if g.commands else None, "no_d0_reference")
        metric("event_f1", 2*g.true_positives/g.positives if g.positives else None,
               "no_positive_events" if g.event_frames else "no_event_labels")
        metric("sd_count", g.self_destructs if g.sd_frames else None, "no_sd_labels")
        metric("recoveries_ok", g.recovered if g.recovery_frames else None, "no_recovery_labels")
        metric("recoveries_fail", g.failed if g.recovery_frames else None, "no_recovery_labels")
        return out
