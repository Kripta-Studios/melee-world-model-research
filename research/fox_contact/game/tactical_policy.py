"""Small deterministic Fox control policy for real-Dolphin comparisons.

This is deliberately a control policy, not a claimed strong agent.  It only
uses the current libmelee GameState and emits melee-llm's physical controller
dictionary.  Keeping it here makes selector comparisons independent of Faynt
weights and gives recovery/approach/punish failures a readable baseline.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import math

import melee


NEUTRAL = {"main": (0.5, 0.5), "c": (0.5, 0.5), "l": 0.0, "r": 0.0,
           "buttons": []}


def _pad(*, x: float = .5, y: float = .5, cx: float = .5, cy: float = .5,
         l: float = 0.0, buttons=()) -> dict:
    return {"main": (float(x), float(y)), "c": (float(cx), float(cy)),
            "l": float(l), "r": 0.0, "buttons": list(buttons)}


def stage_edge(stage) -> float:
    try:
        return float(melee.stages.EDGE_POSITION[stage])
    except (KeyError, TypeError):
        # Conservative for the only two validation stages.
        return 68.0


def _x(player) -> float:
    """libmelee uses position.x; tiny unit fixtures may expose x directly."""
    return float(player.position.x if hasattr(player, "position") else player.x)


def _y(player) -> float:
    return float(player.position.y if hasattr(player, "position") else player.y)


@dataclass
class TacticalPolicy:
    """Readable current-state Fox: recover, approach, shine/jab, punish."""

    port: int
    opponent_port: int

    def __post_init__(self) -> None:
        self.frames = 0
        self.counts = Counter()
        self.last_mode = "neutral"

    @property
    def metadata(self) -> dict:
        return {"schema": "fox_contact_tactical.v1", "deterministic": True}

    def _recovery(self, me, edge: float) -> dict:
        inward = 1.0 if _x(me) < 0 else 0.0
        dx = abs(_x(me)) - edge
        y = _y(me)
        jumps = int(getattr(me, "jumps_left", 0) or 0)
        # Jump first when it can still put Fox above the ledge.  Alternating the
        # press avoids holding X across the whole airborne recovery.
        if jumps > 0 and y > -38 and self.frames % 8 < 2:
            self.last_mode = "recovery_jump"
            return _pad(x=inward, y=.78, buttons=("BUTTON_X",))
        # Illusion is fast and safe near ledge height when horizontally far.
        if dx > 17 and -16 < y < 10 and self.frames % 14 < 5:
            self.last_mode = "recovery_illusion"
            return _pad(x=inward, y=.5, buttons=("BUTTON_B",))
        # Up-B angled inward.  Repeating the direction also aims the charge.
        self.last_mode = "recovery_firefox"
        return _pad(x=.82 if inward > .5 else .18, y=.88,
                    buttons=("BUTTON_B",))

    def act(self, gs) -> dict | None:
        self.frames += 1
        if self.port not in gs.players or self.opponent_port not in gs.players:
            self.counts["missing_player"] += 1
            return None
        me, opp = gs.players[self.port], gs.players[self.opponent_port]
        if not math.isfinite(_x(me)) or not math.isfinite(_y(me)):
            self.counts["nonfinite_state"] += 1
            return dict(NEUTRAL)
        edge = stage_edge(gs.stage)
        airborne = not bool(getattr(me, "on_ground", False))
        offstage = (abs(_x(me)) > edge + .5 or _y(me) < -1.0 or
                    (airborne and abs(_x(me)) > edge - 5.0))
        if offstage:
            out = self._recovery(me, edge)
            self.counts[self.last_mode] += 1
            return out

        dx = _x(opp) - _x(me)
        distance = abs(dx)
        toward = 1.0 if dx > 0 else 0.0
        inward = 1.0 if _x(me) < 0 else 0.0
        facing_toward = bool(getattr(me, "facing", True)) == (dx >= 0)
        opp_hitstun = float(getattr(opp, "hitstun_frames_left", 0) or 0)
        opp_percent = float(getattr(opp, "percent", 0) or 0)
        me_grounded = bool(getattr(me, "on_ground", False))

        # Never chase the CPU past the ledge.  The initial version's blind
        # approach made a readable combat baseline but lost all four stocks;
        # this explicit stage-boundary rule is the first development change.
        outward = (toward > .5 and _x(me) > 0) or (toward < .5 and _x(me) < 0)
        opp_offstage = abs(_x(opp)) > edge or _y(opp) < 0
        if abs(_x(me)) > edge - 10 and (outward or opp_offstage):
            self.last_mode = "ledge_safety"
            out = _pad(x=inward, buttons=("BUTTON_A",) if distance < 10 else ())
            self.counts[self.last_mode] += 1
            return out

        if airborne:
            self.last_mode = "aerial_drift"
            # Drift toward the rival only in the safe inner stage, with a
            # neutral aerial close enough to connect.
            drift = inward if abs(_x(me)) > edge - 18 else toward
            out = _pad(x=drift, buttons=("BUTTON_A",) if distance < 11 else ())
            self.counts[self.last_mode] += 1
            return out

        # Take guaranteed space during hitstun; use an outward C-stick finisher
        # at high percent and shine/jab at low percent.
        if opp_hitstun > 0 and distance < 17:
            if opp_percent >= 75 and distance < 11:
                self.last_mode = "punish_smash"
                out = _pad(x=toward, cx=toward)
            elif distance < 6 and me_grounded:
                self.last_mode = "punish_shine"
                out = _pad(x=.5, y=0.0, buttons=("BUTTON_B",))
            else:
                self.last_mode = "punish_jab"
                out = _pad(x=toward, buttons=("BUTTON_A",))
        elif distance < 5.5 and me_grounded:
            # Alternating shine/jab produces separate presses and keeps the
            # control understandable in replay rather than mashing both.
            if (self.frames // 3) % 2 == 0:
                self.last_mode = "close_shine"
                out = _pad(x=.5, y=0.0, buttons=("BUTTON_B",))
            else:
                self.last_mode = "close_jab"
                out = _pad(x=toward if facing_toward else .5,
                           buttons=("BUTTON_A",))
        elif distance < 12:
            self.last_mode = "dash_attack"
            out = _pad(x=toward, buttons=("BUTTON_A",))
        elif distance > 38 and me_grounded and self.frames % 45 < 3:
            self.last_mode = "approach_short_hop"
            out = _pad(x=toward, buttons=("BUTTON_X",))
        else:
            self.last_mode = "approach"
            out = _pad(x=toward)
        self.counts[self.last_mode] += 1
        return out

    def telemetry(self) -> dict:
        return {"schema": "fox_contact_tactical_metrics.v1",
                "controller_frames": self.frames,
                "mode_counts": dict(sorted(self.counts.items()))}
