"""Reversible causal action selector for Faynt farm matches.

``risk1`` is deliberately small: it only vetoes an outward stick proposal in
two high-risk positions.  It reads the same current-frame ``Game`` that Faynt
already receives and edits Faynt's proposed packed controller before the
normal delay queue.  It does not inspect future simulator state or the rival's
policy internals.

Run through ``run_faynt_tactical.py``.  No melee-llm checkout files are edited.
"""
from __future__ import annotations

import atexit
from collections import Counter
import json
import os
from pathlib import Path

import numpy as np


SUPPORTED = {"risk1"}


def tactical_mode(spec):
    """Return the explicitly requested selector, rejecting unknown modes."""
    options = spec.partition(":")[2].split(",")[1:]
    parsed = dict(option.split("=", 1) for option in options if "=" in option)
    mode = parsed.get("tactical")
    if mode is not None and mode not in SUPPORTED:
        raise ValueError(f"unsupported tactical selector: {mode}")
    return mode


def _outward(x, main_x):
    return (x > 0 and main_x > 0.5) or (x < 0 and main_x < 0.5)


def select_risk1(game, proposal):
    """Select a controller from current state and Faynt's proposed controller.

    The returned array is always a copy, so observation and upstream proposal
    remain immutable evidence.  Buttons/shoulder are never synthesized.
    """
    selected = np.asarray(proposal, dtype=np.float32).copy()
    player = game.p0
    x, y = float(player.x), float(player.y)
    outward = _outward(x, float(selected[0]))

    if not bool(player.on_ground) and y < 0 and abs(x) >= 55 and outward:
        selected[0] = 0.0 if x > 0 else 1.0
        selected[2:4] = 0.5
        return selected, "offstage_inward"

    if bool(player.on_ground) and float(player.percent) >= 110 and abs(x) >= 55 and outward:
        selected[:4] = 0.5
        return selected, "high_percent_edge"

    return selected, "unchanged"


class SelectorMetrics:
    def __init__(self):
        self.frames = 0
        self.reasons = Counter()

    def observe(self, reason):
        self.frames += 1
        self.reasons[reason] += 1

    def summary(self):
        return {"frames": self.frames, "reasons": dict(sorted(self.reasons.items()))}


def _write_metrics(brain):
    target = os.environ.get("FARM_TACTICAL_METRICS")
    if not target or not getattr(brain, "tactical_mode", None):
        return
    payload = {
        "schema": "faynt_tactical_metrics.v1",
        "mode": brain.tactical_mode,
        "causal_inputs": ["current_game.p0.x", "current_game.p0.y",
                          "current_game.p0.percent", "current_game.p0.on_ground",
                          "current_faynt_proposal.main_stick"],
        "policy_mask": ["main_stick", "c_stick"],
        **brain.tactical_metrics.summary(),
    }
    path = Path(target)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def install():
    """Patch FayntBrain only in this runner process; ordinary specs pass through."""
    from farm import faynt

    if getattr(faynt.FayntBrain, "_tactical_override", False):
        return
    original_init = faynt.FayntBrain.__init__
    original_report = faynt.FayntBrain.report

    def init(self, spec, seats, seed=0, check=False, graph=True):
        original_init(self, spec, seats, seed, check, graph)
        self.tactical_mode = tactical_mode(spec)
        self.tactical_metrics = SelectorMetrics()
        if self.tactical_mode:
            atexit.register(_write_metrics, self)

    def decide(self, states, frame):
        reset = np.zeros(len(self.seats), bool)
        active = np.zeros(len(self.seats), bool)
        for i, (lane, port) in enumerate(self.seats):
            if lane not in states:
                continue
            active[i] = True
            if frame.fresh[lane] or self.parsers[i] is None:
                self.parsers[i], reset[i] = self.reader(port), True
            game = self.parsers[i](states[lane])
            if self.own:
                game = game._replace(p0=game.p0._replace(
                    controller=faynt.controller_of(faynt.NEUTRAL if reset[i] else self.queued[i, -1])))
            self.last_read[i] = game

        actions = self.step(self.last_read, reset)
        if self.tactical_mode == "risk1":
            actions = np.asarray(actions).copy()
            for i in np.flatnonzero(active):
                actions[i], reason = select_risk1(self.last_read[i], actions[i])
                self.tactical_metrics.observe(reason)

        self.queued[reset] = faynt.NEUTRAL
        self.queued = np.concatenate([self.queued[:, 1:], actions[:, None]], axis=1)
        for i, (lane, _) in enumerate(self.seats):
            if lane in states:
                faynt.press(self.controllers[i], self.queued[i, 0])

    def report(self):
        base = original_report(self)
        if not self.tactical_mode:
            return base
        return {"tactical": self.tactical_mode,
                "metrics": self.tactical_metrics.summary(), "upstream": base}

    faynt.FayntBrain.__init__ = init
    faynt.FayntBrain.decide = decide
    faynt.FayntBrain.report = report
    faynt.FayntBrain._tactical_override = True

