"""Private experimental selector: frozen neutral2 versus greedy on every frame."""
from __future__ import annotations

import atexit
from collections import Counter
import json
import math
import os
from pathlib import Path

import numpy as np
import torch


MARGIN_NATS = 2.0


def requested_mode(spec: str) -> str | None:
    options = spec.partition(":")[2].partition("/")[0].split(",")[1:]
    parsed = dict(option.split("=", 1) for option in options if "=" in option)
    neutral2 = parsed.get("neutral2", "0")
    greedyall = parsed.get("greedyall", "0")
    if neutral2 not in ("0", "1") or greedyall not in ("0", "1"):
        raise ValueError("neutral2 and greedyall must be 0 or 1")
    if neutral2 == greedyall == "1":
        raise ValueError("neutral2 and greedyall are mutually exclusive")
    return "neutral2" if neutral2 == "1" else ("greedyall" if greedyall == "1" else None)


def _eligible(game) -> bool:
    player = game.p0
    return (bool(player.on_ground) and float(player.percent) < 100.0
            and abs(float(player.x)) < 45.0 and float(player.y) >= -5.0
            and float(game.p1.y) >= -5.0)


def select_neutral2(game, sampled, greedy, sampled_logp, greedy_logp):
    if not _eligible(game):
        return sampled.copy(), "ineligible_context"
    if np.array_equal(sampled, greedy):
        return sampled.copy(), "same_proposal"
    if not all(math.isfinite(float(x)) for x in (sampled_logp, greedy_logp)):
        return sampled.copy(), "nonfinite_confidence"
    if float(greedy_logp) - float(sampled_logp) < MARGIN_NATS:
        return sampled.copy(), "confidence_margin_below_threshold"
    return greedy.copy(), "greedy_low_confidence"


def _joint_logp(output) -> np.ndarray:
    terms = []
    for name in ("buttons", "main_stick"):
        logits = output.logits[name].float()
        labels = getattr(output.labels, name).long()
        terms.append(torch.log_softmax(logits, -1).gather(-1, labels[:, None])[:, 0])
    return (terms[0] + terms[1]).detach().cpu().numpy()


class Metrics:
    def __init__(self, mode):
        self.mode = mode
        self.frames = 0
        self.reasons = Counter()
        self.advantages = []

    def observe(self, reason, sampled_logp, greedy_logp):
        self.frames += 1
        self.reasons[reason] += 1
        if math.isfinite(float(sampled_logp)) and math.isfinite(float(greedy_logp)):
            self.advantages.append(float(greedy_logp) - float(sampled_logp))

    def summary(self):
        selected_reason = "always_greedy" if self.mode == "greedyall" else "greedy_low_confidence"
        return {
            "frames": self.frames,
            "reasons": dict(sorted(self.reasons.items())),
            "selected": self.reasons[selected_reason],
            "selection_rate": self.reasons[selected_reason] / self.frames if self.frames else None,
            "mean_greedy_minus_sampled_logp": (
                float(np.mean(self.advantages)) if self.advantages else None),
        }


def _write_metrics(brain):
    target = os.environ.get("FARM_NEUTRAL2_METRICS")
    if not target or getattr(brain, "selector_mode", None) is None:
        return
    payload = {
        "schema": "faynt_greedy_ablation_metrics.v1",
        "mode": brain.selector_mode,
        "margin_nats": MARGIN_NATS,
        "proposals": ["faynt_temperature_1_sample", "same_hidden_state_greedy_decode"],
        **brain.selector_metrics.summary(),
    }
    path = Path(target)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def install():
    """Patch only this private runner process; control Faynt remains unchanged."""
    from farm import faynt

    if getattr(faynt.FayntBrain, "_greedy_ablation_override", False):
        return
    original_init = faynt.FayntBrain.__init__
    original_report = faynt.FayntBrain.report

    def init(self, spec, seats, seed=0, check=False, graph=True):
        original_init(self, spec, seats, seed, check, graph)
        self.selector_mode = requested_mode(spec)
        self.selector_metrics = Metrics(self.selector_mode)
        if self.selector_mode is not None:
            if not hasattr(self.step, "last_hidden_states"):
                raise RuntimeError("greedy ablation requires the portable eager backend")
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
        if self.selector_mode is not None:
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
                if self.selector_mode == "greedyall":
                    actions[i], reason = greedy_actions[i].copy(), "always_greedy"
                else:
                    actions[i], reason = select_neutral2(
                        self.last_read[i], actions[i], greedy_actions[i],
                        sampled_logp[i], greedy_logp[i])
                self.selector_metrics.observe(reason, sampled_logp[i], greedy_logp[i])

        self.queued[reset] = faynt.NEUTRAL
        self.queued = np.concatenate([self.queued[:, 1:], actions[:, None]], axis=1)
        for i, (lane, _) in enumerate(self.seats):
            if lane in states:
                faynt.press(self.controllers[i], self.queued[i, 0])

    def report(self):
        base = original_report(self)
        if self.selector_mode is None:
            return base
        return {"selector_ablation": self.selector_metrics.summary(), "upstream": base}

    faynt.FayntBrain.__init__ = init
    faynt.FayntBrain.decide = decide
    faynt.FayntBrain.report = report
    faynt.FayntBrain._greedy_ablation_override = True

