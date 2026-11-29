"""Deploy the learned far-entry Q selector while preserving Counter-v3 elsewhere."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np

from research.fox_contact.arena_exchanges.policy_v3_counter import ExchangeCounterPolicy
from research.fox_contact.duelist.policy import _xy
from melee_llm.state import edge_x


class ApproachQPolicy(ExchangeCounterPolicy):
    def __init__(self, port: int, opponent_port: int, model_path: str | Path):
        super().__init__(port, opponent_port)
        model = json.loads(Path(model_path).read_text())
        self.q_weights = {k: np.asarray(v, float) for k, v in model["weights"].items()}
        self.q_counts = {k: 0 for k in self.q_weights}

    def _context(self, gs):
        me, opp = gs.players[self.port], gs.players[self.opponent_port]
        mx, my = _xy(me); ox, oy = _xy(opp); gap = abs(ox - mx)
        return np.asarray((1., np.clip((gap - 30.) / 35., -1., 1.),
                           np.clip((oy - my) / 25., -1., 1.), float(my > 8),
                           float(abs(mx) > 38)))

    def decide(self, gs):
        base = super().decide(gs)
        me, opp = gs.players[self.port], gs.players[self.opponent_port]
        mx, my = _xy(me); ox, _ = _xy(opp); gap = abs(ox - mx)
        # Recovery, defense, conversions and all close combat stay unchanged.
        if (not me.on_ground or me.off_stage or gap < 27 or abs(mx) > float(edge_x(gs.stage)) - 8 or
                base["action"] not in ("approach", "laser", "dash_dance", "retreat")):
            return base
        ctx = self._context(gs)
        arm = max(self.q_weights, key=lambda a: float(self.q_weights[a] @ ctx))
        self.q_counts[arm] += 1
        if arm == "ground": return {"action":"approach", "frames":10}
        if arm == "sh_nair": return {"action":"nair", "jump":"short", "dir":"toward", "fastfall":True}
        if arm == "overshoot_front": return {"action":"approach", "frames":15}
        if arm == "overshoot_cross": return {"action":"nair", "jump":"short", "dir":"toward", "fastfall":False}
        if arm == "shield_advance":
            return {"action":"shield", "frames":10} if gap < 35 else {"action":"approach", "frames":7}
        return ({"action":"laser", "jump":"short", "count":1} if abs(float(opp.position.y) - my) > 5
                else {"action":"nair", "jump":"full", "dir":"toward", "fastfall":False})

    def telemetry(self):
        out = super().telemetry(); out["approach_q"] = dict(sorted(self.q_counts.items())); return out
