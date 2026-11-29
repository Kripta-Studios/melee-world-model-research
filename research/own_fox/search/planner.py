"""Short deterministic E2 branching for an own-Fox meleebot policy.

The simulator score is transparent and is not a learned value. A live Dolphin
state cannot be rolled back, so this selector is for melee-sim evaluation.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import time

import numpy as np
import torch
import torch.nn.functional as F

HEADS = ("shoulder", "cstick", "stick", "buttons")


@dataclass(frozen=True)
class Candidate:
    choice: dict[str, int]
    logp: float


@torch.inference_mode()
def joint_topk(model, hidden: torch.Tensor, k: int = 4) -> list[Candidate]:
    """Deterministic width-k beam through meleebot's autoregressive heads."""
    if hidden.ndim != 1 or k < 1:
        raise ValueError("hidden must be one vector and k must be positive")
    beams: list[tuple[float, torch.Tensor, dict[str, int]]] = [(0.0, hidden, {})]
    for i, name in enumerate(HEADS):
        expanded = []
        for score, h, prefix in beams:
            lp = F.log_softmax(model.out[i](h[None]).float(), -1)[0]
            values, indices = torch.topk(lp, min(k, lp.numel()), sorted=True)
            for value, index in zip(values.tolist(), indices.tolist()):
                choice = {**prefix, name: int(index)}
                h_next = h if i == len(model.given) else h + model.given[i](
                    torch.as_tensor(index, device=h.device))
                expanded.append((score + float(value), h_next, choice))
        expanded.sort(key=lambda x: (-x[0], tuple(x[2].get(h, -1) for h in HEADS)))
        beams = expanded[:k]
    return [Candidate(choice=choice, logp=score) for score, _, choice in beams]


def _slot_score(root, end, side: int = 0) -> float:
    """Stock/damage/stage-safety proxy from native simulator slot records."""
    me, opp = side, 1 - side
    stock = ((int(root[opp]["stocks"]) - int(end[opp]["stocks"]))
             - (int(root[me]["stocks"]) - int(end[me]["stocks"])))
    damage = ((float(end[opp]["percent"]) - float(root[opp]["percent"]))
              - (float(end[me]["percent"]) - float(root[me]["percent"])))

    def danger(p) -> float:
        x, y = float(p["pos_x"]), float(p["pos_y"])
        return max(abs(x) - 65.0, 0.0) * 0.002 + max(-y, 0.0) * 0.004

    return 10.0 * stock + 0.01 * damage + danger(end[opp]) - danger(end[me])


class E2Selector:
    """Rank controller candidates by exact short branches from EnvBatch lane 0."""

    def __init__(self, env, horizon: int = 8, commit: int = 3,
                 prior_weight: float = 0.02, min_margin: float = 0.0):
        if not 1 <= commit <= horizon:
            raise ValueError("require 1 <= commit <= horizon")
        self.env, self.horizon, self.commit = env, horizon, commit
        self.prior_weight, self.min_margin = prior_weight, min_margin
        self.workspace = env.checkpoint(0)

    def _restore(self) -> None:
        self.env.rollback(0, self.workspace)
        if self.env.t >= self.env.length:
            self.env.reset_cursor()
        self.env.observe()

    def _step(self, pair) -> None:
        if self.env.t >= self.env.length:
            self.env.reset_cursor()
        self.env.raw_action_view[self.env.t]["players"][0, :2] = pair
        self.env.step()

    def select(self, candidates: list[Candidate], decoded: list[np.ndarray],
               opponent: np.ndarray) -> tuple[int, dict]:
        if len(candidates) != len(decoded) or not candidates:
            raise ValueError("candidates and decoded must have equal nonzero length")
        t0 = time.perf_counter_ns()
        self.env.checkpoint(0, out=self.workspace)
        root = self.env.current_frame[0]["slots"][:2].copy()
        scores = []
        pair = np.zeros(2, dtype=self.env.raw_action_view.dtype["players"].base)
        for candidate, action in zip(candidates, decoded):
            self._restore()
            for frame in range(self.horizon):
                pair[0] = action if frame < self.commit else decoded[0]
                pair[1] = opponent
                self._step(pair)
            end = self.env.current_frame[0]["slots"][:2]
            tactical = _slot_score(root, end)
            regularized = tactical + self.prior_weight * (candidate.logp - candidates[0].logp)
            scores.append((regularized, tactical))
        self._restore()
        best = max(range(len(scores)), key=lambda i: (scores[i][0], -i))
        if best and scores[best][0] < scores[0][0] + self.min_margin:
            best = 0
        return best, {
            "selected": best, "changed": best != 0,
            "regularized": [x[0] for x in scores],
            "tactical_proxy": [x[1] for x in scores],
            "candidate_logp": [c.logp for c in candidates],
            "latency_ns": time.perf_counter_ns() - t0,
            "simulated_frames": len(candidates) * self.horizon,
        }


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    x = sorted(values)
    p = (len(x) - 1) * q
    lo, hi = int(math.floor(p)), int(math.ceil(p))
    return x[lo] if lo == hi else x[lo] * (hi - p) + x[hi] * (p - lo)
