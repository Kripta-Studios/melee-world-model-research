"""Frozen v4 with one isolated recovery correction near ledge height."""
from __future__ import annotations

from melee import Button as B

from melee_llm.actions import (ACTIONS, Input, Spec, air_jump, recover, stick)
from melee_llm.state import actionable, ledge_x

from research.fox_contact.duelist.policy_v4 import ContactDuelistPolicy


def reserved_jump_recover(c):
    """Spend the reserved jump inward before up-B from the ledge-height lip.

    The stock-loss replay exposed two identical failures: Fox was only about
    one unit inside the ledge horizontally at y=0 with a jump, yet the generic
    recovery selected up-B because its Euclidean distance was below reach.
    Firefox charged while momentum carried Fox outward, crossed under the lip,
    then ended in special fall.  This prefix handles only that narrow state;
    all hitstun, far/low, no-jump and later recovery logic remains upstream.
    """
    me = c.me
    lx = float(ledge_x(c.stage))
    x, y = float(me.position.x), float(me.position.y)
    near_lip = abs(x) < lx + 15 and -12 < y < 12
    if (me.off_stage and me.jumps_left > 0 and near_lip and actionable(me)):
        inward = c.sign("center")
        yield from air_jump(c, inward)
        # Give the jump time to clear Battlefield's underside/lip.  Stop as
        # soon as stage/ledge is secured; do not consume up-B speculatively.
        for _ in range(12):
            if c.me.on_ground or not c.me.off_stage:
                return "reserved jump returned"
            yield Input(stick(inward, .25))
    return (yield from recover(c))


RECOVERY_NAME = "duelist_recover"
ACTIONS[RECOVERY_NAME] = Spec(reserved_jump_recover,
                              "Reserved inward jump at ledge height, then standard recovery.",
                              max_frames=300)


class ReservedRecoveryDuelistPolicy(ContactDuelistPolicy):
    """Exactly v4 decisions except its recovery macro name."""

    def decide(self, gs) -> dict:
        out = super().decide(gs)
        return {"action": RECOVERY_NAME} if out["action"] == "recover" else out

