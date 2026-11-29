"""Contextual selector over complete Duelist macros."""
from __future__ import annotations
import numpy as np
from melee_llm.state import SHIELDING, actionable, attack_phase, edge_x, in_hitstun
from research.fox_contact.duelist.policy import DuelistPolicy, _xy

TACTICS = ("duelist", "approach", "nair", "usmash", "grab", "laser", "shield", "dash_dance")
N_FEATURES = 10


def prior_weights():
    w = np.zeros((len(TACTICS), N_FEATURES), np.float64)
    w[0, 0] = 3.0
    return w


class ContextMacroPolicy(DuelistPolicy):
    def __init__(self, port, opponent_port, weights, style="context_macro"):
        super().__init__(port, opponent_port, style)
        self.weights = np.asarray(weights, np.float64).reshape(len(TACTICS), N_FEATURES)

    def decide(self, gs):
        me, opp = gs.players[self.port], gs.players[self.opponent_port]
        mx, my = _xy(me); ox, oy = _xy(opp); dx, dy = ox - mx, oy - my
        gap = abs(dx); edge = float(edge_x(gs.stage)); phase = attack_phase(opp)
        if me.off_stage or (not me.on_ground and (abs(mx) > edge + 1 or my < -5)):
            return {"action": "recover"}
        if not actionable(me): return {"action": "wait", "frames": 2}
        f = np.asarray([1., min(gap / 45, 1.5), min(float(opp.percent) / 120, 1.5),
                        float(phase == "ACTIVE"), float(phase == "startup"),
                        float(in_hitstun(opp) or phase == "endlag"), float(opp.action in SHIELDING),
                        float(abs(mx) < edge - 15), np.clip(dy / 20, -1, 1),
                        float((dx >= 0) == bool(me.facing))])
        score = self.weights @ f
        valid = np.ones(len(TACTICS), bool)
        valid[2] = me.on_ground and abs(mx) < edge - 12 and gap < 34
        valid[3] = me.on_ground and opp.on_ground and gap < 22 and abs(dy) < 11
        valid[4] = me.on_ground and gap < 15 and abs(dy) < 10
        valid[5] = me.on_ground and bool(f[-1]) and gap > 24
        valid[6] = me.on_ground and float(me.shield_strength) > 16
        valid[7] = me.on_ground and abs(mx) < edge - 10
        score[~valid] = -1e9
        tactic = TACTICS[int(score.argmax())]
        if tactic == "duelist": return super().decide(gs)
        if tactic == "approach": return {"action": "approach", "frames": 8}
        if tactic == "nair": return {"action": "nair", "jump": "short", "dir": "toward", "fastfall": True}
        if tactic == "usmash": return {"action": "usmash", "dir": "toward"}
        if tactic == "grab": return {"action": "grab", "throw": "u", "dir": "toward"}
        if tactic == "laser": return {"action": "laser", "jump": "none", "count": 1}
        if tactic == "shield": return {"action": "shield", "frames": 12}
        return {"action": "dash_dance", "frames": 9}
