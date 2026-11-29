"""Dependency-light tests for beam correctness and selector invariants."""
from pathlib import Path
import sys
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from planner import Candidate, E2Selector, joint_topk


class ToyModel:
    def __init__(self):
        self.out = nn.ModuleList([nn.Linear(2, n, bias=False) for n in (3, 2, 2, 2)])
        self.given = nn.ModuleList([nn.Embedding(n, 2) for n in (3, 2, 2)])
        torch.manual_seed(4)
        for module in (*self.out, *self.given):
            for p in module.parameters():
                nn.init.uniform_(p, -0.4, 0.4)


def test_joint_topk_is_sorted_unique_and_deterministic():
    model, hidden = ToyModel(), torch.tensor([0.3, -0.7])
    a, b = joint_topk(model, hidden, 4), joint_topk(model, hidden, 4)
    assert a == b
    assert [x.logp for x in a] == sorted((x.logp for x in a), reverse=True)
    assert len({tuple(x.choice.values()) for x in a}) == 4


SLOT = np.dtype([("stocks", "i1"), ("percent", "f4"), ("pos_x", "f4"), ("pos_y", "f4")])
PLAYER = np.dtype([("power", "f4")])


class FakeEnv:
    length = 128
    raw_action_view = np.zeros(128, dtype=np.dtype([("players", PLAYER, (1, 2))]))

    def __init__(self):
        self.t = 0
        self.state = np.zeros(2, SLOT)
        self.state["stocks"] = 4

    @property
    def current_frame(self):
        out = np.zeros(1, dtype=np.dtype([("slots", SLOT, (2,))]))
        out[0]["slots"] = self.state
        return out

    def checkpoint(self, lane, out=None):
        if out is not None:
            out[:] = self.state
            return out
        return self.state.copy()

    def rollback(self, lane, saved): self.state[:] = saved
    def observe(self): pass
    def reset_cursor(self): self.t = 0

    def step(self):
        pair = self.raw_action_view[self.t]["players"][0]
        self.state[1]["percent"] += pair[0]["power"]
        self.state[0]["percent"] += pair[1]["power"]
        self.t += 1


def test_selector_changes_to_causally_better_action_and_restores_root():
    env = FakeEnv()
    selector = E2Selector(env, horizon=3, commit=2, prior_weight=0.01)
    candidates = [Candidate({"a": 0}, -0.1), Candidate({"a": 1}, -0.2)]
    decoded = [np.array((0.0,), dtype=PLAYER), np.array((5.0,), dtype=PLAYER)]
    before = env.state.copy()
    chosen, diag = selector.select(candidates, decoded, np.array((0.0,), dtype=PLAYER))
    assert chosen == 1 and diag["changed"]
    assert np.array_equal(env.state, before)
