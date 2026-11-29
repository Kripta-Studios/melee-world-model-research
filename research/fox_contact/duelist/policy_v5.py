"""V4 contact plan with a wider anticipatory shield window."""
from __future__ import annotations

from melee_llm.state import SHIELDING, attack_phase

from research.fox_contact.duelist.policy import _speed_x, _xy
from research.fox_contact.duelist.policy_v4 import ContactDuelistPolicy


class GuardedContactDuelistPolicy(ContactDuelistPolicy):
    """Keep v4 attacks/recovery; shield Arena/Base entries before overlap."""

    def decide(self, gs) -> dict:
        me, opp = gs.players[self.port], gs.players[self.opponent_port]
        mx, _ = _xy(me); ox, _ = _xy(opp)
        dx, gap = ox - mx, abs(ox - mx)
        toward = 1 if dx >= 0 else -1
        phase = attack_phase(opp)
        opp_toward = (mx >= ox) == bool(opp.facing)
        closing = _speed_x(opp) * toward < -0.15

        # V4's ledge/recovery decision remains first-class.
        base = super().decide(gs)
        if base["action"] in ("ledge", "recover"):
            return base
        if me.action in SHIELDING:
            if gap < 13 and not opp.invulnerable:
                return {"action": "grab", "throw": "u", "dir": "toward"}
            return {"action": "shield", "frames": 8}
        threatened = opp_toward and ((phase == "ACTIVE" and gap < 23) or
                                     (phase == "startup" and gap < 18) or
                                     (closing and gap < 20))
        if me.on_ground and threatened and float(me.shield_strength) > 15:
            return {"action": "shield", "frames": 18}
        return base

