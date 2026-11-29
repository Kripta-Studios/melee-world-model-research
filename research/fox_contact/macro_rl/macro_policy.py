"""Parameterized macro scheduler over the complete Duelist action library."""
from __future__ import annotations
from dataclasses import dataclass

from melee_llm.state import SHIELDING, actionable, attack_phase, edge_x, in_hitstun
from research.fox_contact.duelist.policy import DuelistPolicy, _xy


@dataclass(frozen=True)
class MacroParams:
    punish_gap: float = 17.0
    kill_percent: float = 62.0
    entry_min: float = 12.0
    entry_max: float = 29.0
    laser_gap: float = 42.0
    shield_gap: float = 18.0
    approach_frames: int = 9

    @classmethod
    def from_vector(cls, x):
        return cls(float(x[0]), float(x[1]), float(x[2]), float(x[3]),
                   float(x[4]), float(x[5]), int(round(x[6])))

    def vector(self):
        return [self.punish_gap, self.kill_percent, self.entry_min, self.entry_max,
                self.laser_gap, self.shield_gap, self.approach_frames]


BOUNDS = ((9, 25), (35, 105), (6, 20), (20, 40), (28, 60), (10, 28), (4, 14))


class LearnedMacroPolicy(DuelistPolicy):
    """The macros are frozen; CEM learns only their causal scheduling regions."""
    def __init__(self, port, opponent_port, params: MacroParams, style="macro_cem"):
        super().__init__(port, opponent_port, style)
        self.params = params

    def decide(self, gs):
        me, opp = gs.players[self.port], gs.players[self.opponent_port]
        mx, my = _xy(me); ox, oy = _xy(opp)
        dx, dy, gap = ox - mx, oy - my, abs(ox - mx)
        edge = float(edge_x(gs.stage))
        facing = (dx >= 0) == bool(me.facing)

        # Recovery remains the highest-priority shared scheduler state.
        if me.off_stage or (not me.on_ground and (abs(mx) > edge + 1 or my < -5)):
            return {"action": "recover"}
        if not actionable(me):
            return {"action": "wait", "frames": 2}

        phase = attack_phase(opp)
        threatened = ((mx >= ox) == bool(opp.facing)) and (
            (phase == "ACTIVE" and gap < self.params.shield_gap) or
            (phase == "startup" and gap < self.params.shield_gap * .72))
        if me.action in SHIELDING and gap < min(13, self.params.punish_gap):
            return {"action": "grab", "throw": "u", "dir": "toward"}
        if me.on_ground and threatened and float(me.shield_strength) > 16:
            return {"action": "shield", "frames": 12}

        punish = in_hitstun(opp) or phase == "endlag"
        if me.on_ground and opp.on_ground and gap < self.params.punish_gap and abs(dy) < 10:
            if punish or float(opp.percent) >= self.params.kill_percent:
                return {"action": "usmash", "dir": "toward"}
            return {"action": "grab", "throw": "u", "dir": "toward"}
        if (in_hitstun(opp) and dy > 6 and gap < self.params.punish_gap + 4):
            return {"action": "uair", "jump": "full", "dir": "toward", "fastfall": False}

        central = abs(mx) < edge - 15
        if me.on_ground and central and self.params.entry_min <= gap <= self.params.entry_max and abs(dy) < 13:
            if phase not in ("startup", "ACTIVE"):
                return {"action": "nair", "jump": "short", "dir": "toward", "fastfall": True}
        if me.on_ground and gap >= self.params.laser_gap and facing and central:
            return {"action": "laser", "jump": "none", "count": 1}
        if abs(mx) > edge - 14:
            return {"action": "dash_dance", "frames": 6}
        return {"action": "approach", "frames": self.params.approach_frames}
