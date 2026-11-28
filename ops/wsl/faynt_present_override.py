"""Reversible exploratory present-state estimator for ``train/farm/faynt.py``.

The farm calls a policy after observing simulator frame F.  With ``delay=1``
the controller selected there is applied on F+2.  This override lets the policy
read a one-frame estimate of the rival at F+1.  It changes only ``Game.p1.x``
and ``Game.p1.y``; all other fields, including both controllers, remain the
values observed on F.  ``own=1`` is still handled by the upstream Faynt brain.

Run through ``run_faynt_present.py``.  No melee-llm checkout files are edited.
"""
from __future__ import annotations

import atexit
import hashlib
import json
import math
import os
from pathlib import Path


class ConstantVelocityEstimator:
    """Causal F+1 baseline: repeat the displacement observed from F-1 to F."""

    def __init__(self):
        self.previous = None

    def reset(self):
        self.previous = None

    def predict(self, x, y, game=None):
        current = (float(x), float(y))
        if self.previous is None:
            delta = (0.0, 0.0)
        else:
            delta = (current[0] - self.previous[0], current[1] - self.previous[1])
        self.previous = current
        return delta


class PredictionMetrics:
    """Scores a prediction only after its target frame has been observed."""

    def __init__(self):
        self.pending = {}
        self.n = 0
        self.abs_x = 0.0
        self.abs_y = 0.0
        self.euclidean = 0.0
        self.squared_coordinates = 0.0
        self.persistence_abs_x = 0.0
        self.persistence_abs_y = 0.0
        self.persistence_euclidean = 0.0
        self.persistence_squared_coordinates = 0.0

    def observe(self, seat, x, y, reset=False):
        if reset:
            self.pending.pop(seat, None)
            return
        prediction = self.pending.pop(seat, None)
        if prediction is None:
            return
        predicted, baseline = prediction
        ex, ey = float(predicted[0]) - float(x), float(predicted[1]) - float(y)
        bx, by = float(baseline[0]) - float(x), float(baseline[1]) - float(y)
        self.n += 1
        self.abs_x += abs(ex)
        self.abs_y += abs(ey)
        self.euclidean += math.hypot(ex, ey)
        self.squared_coordinates += ex * ex + ey * ey
        self.persistence_abs_x += abs(bx)
        self.persistence_abs_y += abs(by)
        self.persistence_euclidean += math.hypot(bx, by)
        self.persistence_squared_coordinates += bx * bx + by * by

    def set_prediction(self, seat, x, y, baseline_x, baseline_y):
        self.pending[seat] = ((float(x), float(y)), (float(baseline_x), float(baseline_y)))

    def summary(self):
        d = max(1, self.n)
        return {
            "evaluated": self.n,
            "mae_x": self.abs_x / d,
            "mae_y": self.abs_y / d,
            "mean_euclidean": self.euclidean / d,
            "rmse_coordinate": math.sqrt(self.squared_coordinates / (2 * d)),
            "persistence_mae_x": self.persistence_abs_x / d,
            "persistence_mae_y": self.persistence_abs_y / d,
            "persistence_mean_euclidean": self.persistence_euclidean / d,
            "persistence_rmse_coordinate": math.sqrt(self.persistence_squared_coordinates / (2 * d)),
        }


def with_predicted_rival_position(game, dx, dy):
    """Return an otherwise identical Game with only rival x/y projected."""
    return game._replace(p1=game.p1._replace(x=float(game.p1.x) + float(dx),
                                             y=float(game.p1.y) + float(dy)))


def _write_metrics(brain):
    target = os.environ.get("FARM_PRESENT_METRICS")
    if not target or not hasattr(brain, "present_metrics"):
        return
    payload = {
        "schema": "faynt_present_metrics.v1",
        "mode": brain.present_mode,
        "horizon_frames": 1,
        "source_observation": "rival p1.x/y observed on frame F",
        "target": "rival p1.x/y observed on frame F+1",
        "policy_mask": ["p1.x", "p1.y"],
        "policy_decision_after_observation": "F",
        "controller_application_frame_at_delay_1": "F+2",
        **brain.present_metrics.summary(),
    }
    if getattr(brain, "present_model_path", None):
        model_path = Path(brain.present_model_path)
        payload["model_path"] = str(model_path)
        payload["model_sha256"] = hashlib.sha256(model_path.read_bytes()).hexdigest()
    path = Path(target)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def install():
    """Patch only FayntBrain in this process; modes are ``simple`` and ``learned``."""
    from farm import faynt

    if getattr(faynt.FayntBrain, "_present_override", False):
        return
    original_init = faynt.FayntBrain.__init__
    original_report = faynt.FayntBrain.report

    def init(self, spec, seats, seed=0, check=False, graph=True):
        original_init(self, spec, seats, seed, check, graph)
        _, *options = spec.partition(":")[2].split(",")
        parsed = dict(x.split("=", 1) for x in options)
        self.present_mode = parsed.get("present")
        if self.present_mode not in (None, "simple", "learned"):
            raise ValueError(f"unsupported present estimator: {self.present_mode}")
        self.present_estimators = ([ConstantVelocityEstimator() for _ in self.seats]
                                   if self.present_mode == "simple" else None)
        self.present_predictor = None
        self.present_model_path = None
        if self.present_mode == "learned":
            from pilot.fox_displacement import FoxDisplacementPredictor
            model_path = parsed.get("present_model") or os.environ.get("FARM_PRESENT_MODEL")
            if not model_path:
                raise ValueError("present=learned needs present_model=PATH or FARM_PRESENT_MODEL")
            self.present_model_path = model_path
            self.present_predictor = FoxDisplacementPredictor(model_path)
        self.present_metrics = PredictionMetrics()
        if self.present_mode:
            atexit.register(_write_metrics, self)

    def decide(self, states, frame):
        import numpy as np

        reset = np.zeros(len(self.seats), bool)
        for i, (lane, port) in enumerate(self.seats):
            if lane not in states:
                continue
            if frame.fresh[lane] or self.parsers[i] is None:
                self.parsers[i], reset[i] = self.reader(port), True
                if self.present_estimators:
                    self.present_estimators[i].reset()
                if self.present_predictor:
                    self.present_predictor.reset(lane)
            game = self.parsers[i](states[lane])
            if self.own:
                game = game._replace(p0=game.p0._replace(
                    controller=faynt.controller_of(faynt.NEUTRAL if reset[i] else self.queued[i, -1])))
            if self.present_mode:
                # The previous prediction is scored only now, after F has arrived.
                self.present_metrics.observe(i, game.p1.x, game.p1.y, bool(reset[i]))
                if self.present_estimators:
                    dx, dy = self.present_estimators[i].predict(game.p1.x, game.p1.y, game)
                else:
                    dx, dy = self.present_predictor.predict_game_player(game.p1, stream_id=lane)
                self.present_metrics.set_prediction(i, float(game.p1.x) + dx, float(game.p1.y) + dy,
                                                    baseline_x=game.p1.x, baseline_y=game.p1.y)
                game = with_predicted_rival_position(game, dx, dy)
            self.last_read[i] = game
        actions = self.step(self.last_read, reset)
        self.queued[reset] = faynt.NEUTRAL
        self.queued = np.concatenate([self.queued[:, 1:], actions[:, None]], axis=1)
        for i, (lane, _) in enumerate(self.seats):
            if lane in states:
                faynt.press(self.controllers[i], self.queued[i, 0])

    def report(self):
        base = original_report(self)
        if not self.present_mode:
            return base
        return {"present": self.present_mode, "metrics": self.present_metrics.summary(), "upstream": base}

    faynt.FayntBrain.__init__ = init
    faynt.FayntBrain.decide = decide
    faynt.FayntBrain.report = report
    faynt.FayntBrain._present_override = True

