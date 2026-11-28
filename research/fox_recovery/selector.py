"""Lightweight abstaining runtime selector for a Faynt proposal.

Observational association only: this is a game candidate, not a causal policy
improvement claim. Outside supported recovery cells it is exact passthrough.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np

import model as M


def proposal_class(x: float, main_x: float) -> int:
    return int(M.action_class([x], [(float(main_x) - .5) * 160])[0])


def apply_action(proposal, action: int, x: float):
    out = np.asarray(proposal, np.float32).copy()
    if out.shape != (13,):
        raise ValueError("Faynt proposal must be packed float32[13]")
    if action == 0:
        out[0] = 0.5
    elif action == 1:
        out[0] = 0.0 if x > 0 else 1.0
    else:
        raise ValueError(action)
    return out


class RecoverySelector:
    def __init__(self, weights=Path(__file__).with_name("weights_v2.npz"), min_support=30, margin=.05):
        z = np.load(weights, allow_pickle=False)
        self.model = M.Logistic(l2=3.0)
        self.model.coef, self.model.mean, self.model.sd = z["coef"], z["mean"], z["sd"]
        self.support = {(int(c), int(a)): int(n) for c, a, n in z["support"]}
        self.min_support, self.margin = int(min_support), float(margin)
        self.previous = {}
        self.frames = self.considered = self.intervened = self.abstained = 0

    def reset(self, stream_id):
        self.previous.pop(stream_id, None)

    def __call__(self, game, proposal, stream_id=0):
        self.frames += 1
        p = game.p0
        x, y = float(p.x), float(p.y)
        prev = self.previous.get(stream_id)
        self.previous[stream_id] = (x, y)
        original = np.asarray(proposal, np.float32)
        if prev is None or bool(p.on_ground) or not (abs(x) > 45 or y < 0):
            self.abstained += 1
            return original
        current = proposal_class(x, original[0])
        if current < 0:  # offline action comparison has no support for other proposals
            self.abstained += 1
            return original
        vx, vy = x - prev[0], y - prev[1]
        joy_y = (float(p.controller.main_stick.y) - .5) * 2
        f = np.array([[abs(x), y, vx * -np.sign(x), vy, float(p.jumps_left),
                       float(p.percent) / 100, float(p.action) / 400, joy_y]], np.float64)
        cell = int(M.cells([x], [y], [p.jumps_left])[0])
        risks = self.model.predict(np.repeat(f, 2, axis=0), np.array([0, 1]))
        choice = M.select_action(risks[0], risks[1], cell=cell, support=self.support,
                                 min_support=self.min_support, margin=self.margin)
        self.considered += 1
        if choice < 0:
            self.abstained += 1
            return original
        if current == choice:
            return original
        self.intervened += 1
        return apply_action(original, choice, x)

    def report(self):
        return {"frames": self.frames, "considered": self.considered, "intervened": self.intervened,
                "abstained": self.abstained,
                "intervention_per_frame": self.intervened / max(1, self.frames),
                "intervention_per_considered": self.intervened / max(1, self.considered),
                "abstention_per_frame": self.abstained / max(1, self.frames)}
