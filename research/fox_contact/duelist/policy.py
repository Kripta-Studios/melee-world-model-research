"""State-aware Fox policy built around spacing, shield-grab and up-smash.

The policy chooses named, frame-accurate macros from melee-llm's public action
executor.  It has no learned weights and never reads the opponent controller.
Decision making is kept separate from execution so it can be tested without
Dolphin and audited from the per-game telemetry.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import math

import melee
from melee import Action as A

from melee_llm.actions import Executor
from melee_llm.state import AERIALS, DAMAGED, DEAD, SHIELDING, actionable, attack_phase, edge_x, in_hitstun


GRABS = {A.GRAB, A.GRAB_RUNNING, A.GRAB_PULLING, A.GRAB_RUNNING_PULLING, A.GRAB_WAIT}
THROWS = {A.THROW_FORWARD, A.THROW_BACK, A.THROW_UP, A.THROW_DOWN}


def _xy(ps) -> tuple[float, float]:
    return float(ps.position.x), float(ps.position.y)


def _speed_x(ps) -> float:
    return float((ps.speed_ground_x_self if ps.on_ground else ps.speed_air_x_self) + ps.speed_x_attack)


@dataclass
class DuelistPolicy:
    """Choose a compact Fox game plan from current observable state only."""

    port: int
    opponent_port: int
    style: str = "balanced"

    def __post_init__(self) -> None:
        self.executor: Executor | None = None
        self.decisions = Counter()
        self.outcomes = Counter()
        self.frames = 0
        self.first_damage = None
        self._prev_percent = None
        self._prev_opp_percent = None

    def setup(self, controller) -> None:
        self.executor = Executor(controller, self.port, self.opponent_port, reflexes=True)

    def _record_damage(self, me, opp) -> None:
        if self._prev_percent is not None and self.first_damage is None:
            took = float(me.percent) > self._prev_percent + .25
            dealt = float(opp.percent) > self._prev_opp_percent + .25
            if dealt or took:
                self.first_damage = "dealt" if dealt else "taken"
        self._prev_percent = float(me.percent)
        self._prev_opp_percent = float(opp.percent)

    def decide(self, gs) -> dict:
        """Return one named macro decision; this function has no side effects."""
        me, opp = gs.players[self.port], gs.players[self.opponent_port]
        mx, my = _xy(me)
        ox, oy = _xy(opp)
        dx, dy = ox - mx, oy - my
        gap = abs(dx)
        toward = 1 if dx >= 0 else -1
        edge = float(edge_x(gs.stage))
        me_central = abs(mx) < edge - 16
        opp_central = abs(ox) < edge - 7
        opp_phase = attack_phase(opp)
        opp_toward = (mx >= ox) == bool(opp.facing)
        closing = _speed_x(opp) * toward < -0.35

        # Recovery is reserved before combat.  Starting it as soon as Fox is
        # genuinely outside/below the stage avoids spending the double jump in
        # neutral and gives the executor time to select side-B versus up-B.
        if me.off_stage or (not me.on_ground and (abs(mx) > edge + 1 or my < -5)):
            return {"action": "recover"}

        # Ledge discipline: don't pursue an offstage opponent and don't dash
        # outward from the last safe strip.  Lasers force their recovery.
        outward = (mx > 0 and dx > 0) or (mx < 0 and dx < 0)
        if abs(mx) > edge - 13 and outward:
            if opp.off_stage and (dx >= 0) == bool(me.facing):
                return {"action": "laser", "jump": "none", "count": 1}
            return {"action": "approach", "frames": 7} if not outward else {"action": "dash_dance", "frames": 8}

        # Escape a vulnerable platform by dropping toward centre when the
        # opponent is underneath; otherwise retain stage height.
        if me.on_ground and my > 8 and oy < my - 8 and gap < 15:
            return {"action": "drop_platform"}

        # Shield imminent grounded/aerial contact, then grab out of shield.
        # Startup is included only at close range; active moves get more reach.
        threatened = opp_toward and ((opp_phase == "ACTIVE" and gap < 18) or
                                     (opp_phase == "startup" and gap < 12) or
                                     (closing and gap < 8))
        if me.action in SHIELDING and gap < 10 and not opp.invulnerable:
            return {"action": "grab", "throw": "u", "dir": "toward"}
        if me.on_ground and threatened and float(me.shield_strength) > 18:
            return {"action": "shield", "frames": 12}

        # Do not launch a fresh combat macro during landing/attack/hitstun.
        # Executor reflexes own damage, grabs and recovery; this small wait is
        # naturally superseded as soon as Fox becomes actionable.
        if me.action in DEAD or not actionable(me):
            return {"action": "wait", "frames": 2}

        # Up-throw creates the vertical Fox mirror conversion.  Track the
        # opponent, full-hop up-air only when they are actually overhead.
        if (opp.action in THROWS or in_hitstun(opp)) and dy > 7 and gap < 18:
            return {"action": "uair", "jump": "full", "dir": "toward", "fastfall": False}

        opp_busy = (in_hitstun(opp) or opp_phase == "endlag" or
                    (opp.action in GRABS and int(opp.action_frame) >= 5))
        if me.on_ground and opp.on_ground and gap < 17 and abs(dy) < 9 and opp_busy:
            return {"action": "usmash", "dir": "toward"}

        # Grabs beat shield and produce up-throw -> up-air.  At kill percent,
        # a dash up-smash is preferable to a low-value throw.
        if opp.action in SHIELDING and me.on_ground and gap < 12:
            return {"action": "grab", "throw": "u", "dir": "toward"}
        if me.on_ground and opp.on_ground and gap < 14 and abs(dy) < 8:
            if float(opp.percent) >= 62 or opp_busy:
                return {"action": "usmash", "dir": "toward"}
            return {"action": "grab", "throw": "u", "dir": "toward"}

        # Nair is the principal safe entry.  Use a short hop only from the
        # central stage and when the opponent is not already swinging.
        if me.on_ground and me_central and opp_central and 12 <= gap <= 29 and abs(dy) < 13:
            if opp_phase not in ("startup", "ACTIVE"):
                return {"action": "nair", "jump": "short", "dir": "toward", "fastfall": True}

        # When close but airborne, a direct aerial can continue pressure.
        if not me.on_ground and gap < 11 and abs(dy) < 12 and me.action not in AERIALS:
            return {"action": "nair", "jump": "none", "dir": "toward", "fastfall": True}

        # At range fire a single grounded laser when already facing the rival.
        # Single shots keep recovery/defense available instead of committing to
        # a full short-hop laser cycle.
        facing = (dx >= 0) == bool(me.facing)
        if me.on_ground and gap >= 42 and facing and me_central:
            return {"action": "laser", "jump": "none", "count": 1}

        # Bait at mid-range if they approach; otherwise close to nair/up-smash
        # range.  Both macros are interruptible and are reconsidered each frame.
        if me.on_ground and 25 < gap < 43 and (closing or opp_phase == "startup"):
            return {"action": "dash_dance", "frames": 10}
        return {"action": "approach", "frames": 9}

    def step(self, gs) -> None:
        if self.executor is None:
            raise RuntimeError("DuelistPolicy.setup() was not called")
        self.frames += 1
        me, opp = gs.players[self.port], gs.players[self.opponent_port]
        self._record_damage(me, opp)
        for name, outcome, _ in self.executor.drain():
            self.outcomes[f"{name}:{outcome}"] += 1

        # Recovery and shield-grab may pre-empt an interruptible neutral macro.
        decision = self.decide(gs)
        reflex = bool(self.executor.cur and self.executor.cur.reflex)
        urgent = (not reflex and decision["action"] == "recover") or (
            me.action in SHIELDING and decision["action"] == "grab")
        current = self.executor.cur.name if self.executor.cur else None
        if (not reflex and self.executor.idle) or (urgent and current != decision["action"]) or (
                self.executor.interruptible and decision["action"] not in (current, "approach", "dash_dance")):
            name = self.executor.start(decision)
            self.decisions[name] += 1
        self.executor.step(gs)

    def telemetry(self) -> dict:
        return {"schema": "fox_contact_duelist_metrics.v1", "style": self.style,
                "frames": self.frames, "first_damage": self.first_damage,
                "decisions": dict(sorted(self.decisions.items())),
                "outcomes": dict(sorted(self.outcomes.items()))}

