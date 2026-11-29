"""Narrow Duelist-v3 adjustment derived from aggregate Arena exchange evidence."""
from __future__ import annotations

from melee_llm.state import actionable, attack_phase, edge_x, in_hitstun

from research.fox_contact.duelist.policy import GRABS, _xy
from research.fox_contact.duelist.policy_v2 import AntiEntryDuelistPolicy


class ExchangeCounterPolicy(AntiEntryDuelistPolicy):
    """Convert verified close punish windows with shine, up-smash and back-air.

    It does not imitate replay controller sequences.  The only replay-derived
    inputs are aggregate facts: successful openings were overwhelmingly melee,
    their median distance was about 12, and the common recorded final hitboxes
    were up-smash, back-air and shine.
    """

    style = "arena_exchange_counter_v3"

    def decide(self, gs) -> dict:
        me, opp = gs.players[self.port], gs.players[self.opponent_port]
        mx, my = _xy(me); ox, oy = _xy(opp)
        dx, dy, gap = ox - mx, oy - my, abs(ox - mx)
        edge = float(edge_x(gs.stage))
        base = super().decide(gs)

        # Never override recovery or the v2 ledge safety envelope.
        if base["action"] == "recover" or abs(mx) > edge - 17:
            return base
        if not actionable(me):
            return base

        phase = attack_phase(opp)
        punish = (in_hitstun(opp) or phase == "endlag" or
                  (opp.action in GRABS and int(opp.action_frame) >= 5))

        # Verified kill families, conditioned on state rather than copied
        # actions.  Up-smash is reserved for high-percent grounded confirms.
        if me.on_ground and opp.on_ground and gap < 15 and abs(dy) < 9 and punish:
            if float(opp.percent) >= 58:
                return {"action": "usmash", "dir": "toward"}
            return {"action": "shine", "dir": "toward", "then": "jump"}

        # Back-air is a continuation/edge conversion, never a blind neutral
        # entry.  The opponent must already be airborne and vulnerable.
        if (not opp.on_ground and punish and gap < 17 and abs(dy) < 12 and
                float(opp.percent) >= 48):
            return {"action": "bair", "jump": "short" if me.on_ground else "none",
                    "dir": "toward", "fastfall": False}

        # At the observed opening band, punish whiffs with shine rather than
        # retreating into another long-range laser-only exchange.
        if me.on_ground and opp.on_ground and gap < 13 and abs(dy) < 8 and phase == "endlag":
            return {"action": "shine", "dir": "toward", "then": "jump"}
        return base
