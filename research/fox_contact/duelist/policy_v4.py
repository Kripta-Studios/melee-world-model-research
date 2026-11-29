"""Contact-first Duelist: keep v1 spacing, replace low-value grabs with hits."""
from __future__ import annotations

from datetime import datetime, timezone

from melee_llm.state import LEDGE, SHIELDING, attack_phase, edge_x, in_hitstun

from research.fox_contact.duelist.policy import DuelistPolicy, GRABS, _xy


class ContactDuelistPolicy(DuelistPolicy):
    """V1 neutral/recovery with shine and up-smash as default contact."""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.ledge_events = []
        self._was_on_ledge = False

    def step(self, gs) -> None:
        me = gs.players[self.port]
        frame = int(gs.frame)
        on_ledge = me.action in LEDGE
        if on_ledge and not self._was_on_ledge:
            self.ledge_events.append({
                "detected_frame": frame,
                "detected_utc": datetime.now(timezone.utc).isoformat(),
                "detected_action": me.action.name,
                "next_frame": None,
                "next_action": None,
                "cleared_frame": None,
            })
        if self.ledge_events:
            event = self.ledge_events[-1]
            if event["next_frame"] is None and frame > event["detected_frame"]:
                event["next_frame"] = frame
                event["next_action"] = me.action.name
            if self._was_on_ledge and not on_ledge and event["cleared_frame"] is None:
                event["cleared_frame"] = frame
        self._was_on_ledge = on_ledge
        super().step(gs)

    def telemetry(self) -> dict:
        out = super().telemetry()
        out["ledge_guard"] = {
            "schema": "fox_contact_ledge_guard.v1",
            "activations": len(self.ledge_events),
            "events": self.ledge_events,
        }
        return out

    def decide(self, gs) -> dict:
        me, opp = gs.players[self.port], gs.players[self.opponent_port]
        base = super().decide(gs)
        mx, my = _xy(me); ox, oy = _xy(opp)
        gap, dy = abs(ox - mx), oy - my
        edge = float(edge_x(gs.stage))

        # The executor's recovery correctly returns after grabbing ledge, but
        # v1 then had no explicit ledge state and could hang until forced off.
        # Clear EDGE_CATCHING/HANGING with a centre-facing get-up before any
        # neutral decision (the ledge macro first neutralizes the stick).
        if me.action in LEDGE:
            return {"action": "ledge", "ledge": "getup"}

        # Preserve all recovery, ledge safety, shield reactions and confirmed
        # vertical conversions from v1.
        if (base["action"] in ("recover", "shield", "uair") or
                abs(mx) > edge - 13 or not me.on_ground):
            return base

        phase = attack_phase(opp)
        punish = (in_hitstun(opp) or phase == "endlag" or
                  (opp.action in GRABS and int(opp.action_frame) >= 5))

        # Shield remains a grab target.  Everywhere else, v1's repeated low-
        # percent grab attempts are converted into immediate hitboxes: shine
        # adjacent, up-smash at the observed 8-17 unit opening band.
        if opp.action in SHIELDING and gap < 12:
            return {"action": "grab", "throw": "u", "dir": "toward"}
        if opp.on_ground and abs(dy) < 9 and gap < 7.5:
            return {"action": "shine", "then": "jump", "dir": "toward"}
        if opp.on_ground and abs(dy) < 10 and gap < 18 and (punish or gap >= 7.5):
            return {"action": "usmash", "dir": "toward"}
        return base

