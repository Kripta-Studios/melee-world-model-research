"""Reversible two-proposal confidence selector for neutral Fox play on Mac CPU.

The frozen temperature-1 sample remains proposal A.  Proposal B is the
autoregressive greedy decode from the same hidden state.  The backbone and KV
cache advance exactly once; this module only runs the controller head again.
"""
from __future__ import annotations

import atexit
from collections import Counter
import json
import math
import os
from pathlib import Path

import numpy as np
import torch


MODE = "neutral2"
MARGIN_NATS = 2.0


def neutral2_requested(spec: str) -> bool:
    options = spec.partition(":")[2].partition("/")[0].split(",")[1:]
    parsed = dict(option.split("=", 1) for option in options if "=" in option)
    value = parsed.get(MODE)
    if value not in (None, "0", "1"):
        raise ValueError("neutral2 must be 0 or 1")
    return value == "1"


def _eligible(game) -> bool:
    player = game.p0
    return (bool(player.on_ground) and float(player.percent) < 100.0
            and abs(float(player.x)) < 45.0 and float(player.y) >= -5.0
            and float(game.p1.y) >= -5.0)


def select_neutral2(game, sampled, greedy, sampled_logp, greedy_logp,
                    margin_nats: float = MARGIN_NATS):
    """Choose between current-frame proposals using current model confidence."""
    sampled = np.asarray(sampled, dtype=np.float32)
    greedy = np.asarray(greedy, dtype=np.float32)
    if not _eligible(game):
        return sampled.copy(), "ineligible_context"
    if np.array_equal(sampled, greedy):
        return sampled.copy(), "same_proposal"
    if not all(math.isfinite(float(x)) for x in (sampled_logp, greedy_logp)):
        return sampled.copy(), "nonfinite_confidence"
    if float(greedy_logp) - float(sampled_logp) < margin_nats:
        return sampled.copy(), "confidence_margin_below_threshold"
    return greedy.copy(), "greedy_low_confidence"


def _joint_logp(output) -> np.ndarray:
    terms = []
    for name in ("buttons", "main_stick"):
        logits = output.logits[name].float()
        labels = getattr(output.labels, name).long()
        terms.append(torch.log_softmax(logits, -1).gather(-1, labels[:, None])[:, 0])
    return (terms[0] + terms[1]).detach().cpu().numpy()


class SelectorMetrics:
    def __init__(self):
        self.frames = 0
        self.reasons = Counter()
        self.advantages = []

    def observe(self, reason, sampled_logp, greedy_logp):
        self.frames += 1
        self.reasons[reason] += 1
        if reason in {"greedy_low_confidence", "confidence_margin_below_threshold"}:
            self.advantages.append(float(greedy_logp) - float(sampled_logp))

    def summary(self):
        return {
            "frames": self.frames,
            "reasons": dict(sorted(self.reasons.items())),
            "selected": self.reasons["greedy_low_confidence"],
            "mean_logp_advantage_on_eligible_disagreement": (
                float(np.mean(self.advantages)) if self.advantages else None),
        }


def _write_metrics(brain):
    target = os.environ.get("FARM_NEUTRAL2_METRICS")
    if not target or not getattr(brain, "neutral2_enabled", False):
        return
    payload = {
        "schema": "faynt_neutral2_metrics.v1",
        "mode": MODE,
        "margin_nats": MARGIN_NATS,
        "proposals": ["faynt_temperature_1_sample", "same_hidden_state_greedy_decode"],
        "causal_inputs": ["current_game.p0.{x,y,percent,on_ground}",
                          "current_game.p1.y", "current_model_head_outputs"],
        **brain.neutral2_metrics.summary(),
    }
    path = Path(target)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def install():
    """Patch only this runner process; ordinary Faynt specs remain unchanged."""
    from farm import faynt

    if getattr(faynt.FayntBrain, "_neutral2_override", False):
        return
    original_init = faynt.FayntBrain.__init__
    original_report = faynt.FayntBrain.report

    def init(self, spec, seats, seed=0, check=False, graph=True):
        original_init(self, spec, seats, seed, check, graph)
        self.neutral2_enabled = neutral2_requested(spec)
        self.neutral2_metrics = SelectorMetrics()
        if self.neutral2_enabled:
            if not hasattr(self.step, "last_hidden_states"):
                raise RuntimeError("neutral2 requires the Mac portable eager backend")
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
                    controller=faynt.controller_of(
                        faynt.NEUTRAL if reset[i] else self.queued[i, -1])))
            self.last_read[i] = game

        actions = np.asarray(self.step(self.last_read, reset)).copy()
        if self.neutral2_enabled:
            with torch.inference_mode():
                greedy = self.model.policy.controller_head(
                    self.step.last_hidden_states, self.step.state.p0.controller)
            greedy_actions = (greedy.controller_state.as_packed_tensor()
                              .reshape(len(reset), -1).float().cpu().numpy())
            sampled_output = type("HeadOutput", (), {
                "logits": self.step.last_logits, "labels": self.step.last_labels})
            sampled_logp = _joint_logp(sampled_output)
            greedy_logp = _joint_logp(greedy)
            for i in np.flatnonzero(active):
                actions[i], reason = select_neutral2(
                    self.last_read[i], actions[i], greedy_actions[i],
                    sampled_logp[i], greedy_logp[i])
                self.neutral2_metrics.observe(reason, sampled_logp[i], greedy_logp[i])

        self.queued[reset] = faynt.NEUTRAL
        self.queued = np.concatenate([self.queued[:, 1:], actions[:, None]], axis=1)
        for i, (lane, _) in enumerate(self.seats):
            if lane in states:
                faynt.press(self.controllers[i], self.queued[i, 0])

    def report(self):
        base = original_report(self)
        if not self.neutral2_enabled:
            return base
        return {"neutral2": self.neutral2_metrics.summary(), "upstream": base}

    faynt.FayntBrain.__init__ = init
    faynt.FayntBrain.decide = decide
    faynt.FayntBrain.report = report
    faynt.FayntBrain._neutral2_override = True

