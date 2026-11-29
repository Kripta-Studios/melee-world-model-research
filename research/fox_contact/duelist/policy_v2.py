"""Anti-entry Duelist variant; keeps the frozen CPU9 policy untouched."""
from __future__ import annotations

from melee_llm.state import SHIELDING, actionable, attack_phase, edge_x, in_hitstun

from research.fox_contact.duelist.policy import DuelistPolicy, GRABS, THROWS, _speed_x, _xy


class AntiEntryDuelistPolicy(DuelistPolicy):
    """Camp the threat boundary and convert shield contact into up-throw."""

    style = "anti_entry"

    def decide(self, gs) -> dict:
        me, opp = gs.players[self.port], gs.players[self.opponent_port]
        mx, my = _xy(me)
        ox, oy = _xy(opp)
        dx, dy, gap = ox - mx, oy - my, abs(ox - mx)
        edge = float(edge_x(gs.stage))
        phase = attack_phase(opp)
        toward = 1 if dx >= 0 else -1
        opp_toward = (mx >= ox) == bool(opp.facing)
        closing = _speed_x(opp) * toward < -0.15

        if me.off_stage or (not me.on_ground and (abs(mx) > edge + 1 or my < -5)):
            return {"action": "recover"}

        # Never let a retreat command run us offstage.  Return to centre while
        # the rival must cross the whole spacing band again.
        outward = (mx > 0 and dx > 0) or (mx < 0 and dx < 0)
        if abs(mx) > edge - 19:
            if me.on_ground and outward:
                return {"action": "approach", "frames": 10}
            if opp.off_stage and (dx >= 0) == bool(me.facing):
                return {"action": "laser", "jump": "none", "count": 1}

        # Shield-grab is the main conversion.  Anticipate Arena's entry rather
        # than waiting for the hitbox to already overlap Fox.
        if me.action in SHIELDING:
            if gap < 13 and not opp.invulnerable:
                return {"action": "grab", "throw": "u", "dir": "toward"}
            return {"action": "shield", "frames": 8}
        threatened = opp_toward and ((phase == "ACTIVE" and gap < 23) or
                                     (phase == "startup" and gap < 18) or
                                     (closing and gap < 20))
        if me.on_ground and threatened and float(me.shield_strength) > 15:
            return {"action": "shield", "frames": 18}

        if not actionable(me):
            return {"action": "wait", "frames": 2}

        opp_busy = (in_hitstun(opp) or phase == "endlag" or
                    (opp.action in GRABS and int(opp.action_frame) >= 5))
        if me.on_ground and opp.on_ground and gap < 18 and abs(dy) < 10 and opp_busy:
            return {"action": "usmash", "dir": "toward"}
        if opp.action in SHIELDING and me.on_ground and gap < 13:
            return {"action": "grab", "throw": "u", "dir": "toward"}
        if (opp.action in THROWS or in_hitstun(opp)) and dy > 6 and gap < 20:
            return {"action": "uair", "jump": "full", "dir": "toward", "fastfall": False}

        # No speculative nair: make the rival enter through laser and dash
        # dance, shield the entry, then use only confirmed punish windows.
        facing = (dx >= 0) == bool(me.facing)
        central = abs(mx) < edge - 22
        if me.on_ground and gap >= 34 and facing:
            return {"action": "laser", "jump": "none", "count": 1}
        if me.on_ground and gap < 25 and central:
            return {"action": "retreat", "frames": 9}
        if me.on_ground and 25 <= gap < 42:
            return {"action": "dash_dance", "frames": 10}
        return {"action": "approach", "frames": 8}

