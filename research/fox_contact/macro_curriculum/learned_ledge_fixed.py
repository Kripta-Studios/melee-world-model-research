"""Learned-ledge policy with a neutral-stick nair attack frame.

The upstream executor presses A while retaining the requested horizontal
drift for a named ``nair``.  In Melee that produces fair/bair, depending on
the stick direction.  This module changes only the A frame: jump and landing
drift remain identical to the frozen learned_ledge policy.
"""
from __future__ import annotations

from melee import Action as A, Button as B

from melee_llm.actions import (
    ACTIONS,
    AERIALS,
    Executor,
    Input,
    Running,
    air_jump,
    stick,
    wait_free,
    jump,
)
from melee_llm.state import actionable

from research.fox_contact.macro_curriculum.ledge_policy import LedgeContextPolicy


def fixed_nair(c, jump_: str = "short", dir: str = "toward", fastfall: bool = True,
               lcancel: bool = True):
    """Execute nair while neutralizing horizontal drift for the A frame only."""
    d = c.sign(dir)
    if c.me.on_ground or c.me.action == A.KNEE_BEND:
        if not (yield from jump(c, jump_ != "full", d)):
            return "failed: no jump"
    elif not actionable(c.me):
        return "invalid: busy"
    elif jump_ == "double" and c.me.jumps_left:
        yield from air_jump(c, d)

    # Causal intervention: upstream uses Input(stick(d, 0), A) here.
    yield Input(buttons=frozenset({B.BUTTON_A}))
    ff = lc = False
    for _ in range(80):
        me = c.me
        if me.on_ground:
            break
        if me.action not in AERIALS and actionable(me) and me.off_stage:
            return "airborne"
        y = -1 if ff else 0
        buttons = frozenset()
        if fastfall and not ff and me.speed_y_self < 0 and me.hitlag_left == 0:
            ff, y = True, -1
        if lcancel and not lc and me.action in AERIALS and c.frames_to_land() <= 3:
            lc, buttons = True, frozenset({B.BUTTON_L})
        yield Input(stick(d * .8, y), buttons=buttons)
    yield from wait_free(c, 40)
    return "landed" + (" (l-cancel pressed)" if lc else "")


class FixedNairExecutor(Executor):
    """Executor identical to upstream except for construction of named nair."""

    def start(self, decision: dict, reflex: bool = False) -> str:
        if decision.get("action") != "nair":
            return super().start(decision, reflex)
        if self.cur:
            self._finish("interrupted")
        jump_ = decision.get("jump", "short")
        if jump_ not in ("short", "full", "double", "none"):
            jump_ = "short"
        direction = decision.get("dir", "toward")
        if direction not in ("toward", "away", "left", "right", "center", "in_place"):
            direction = "toward"
        fastfall = decision.get("fastfall", True)
        if not isinstance(fastfall, bool):
            fastfall = True
        spec = ACTIONS["nair"]
        self.cur = Running("nair", fixed_nair(self.ctx, jump_, direction, fastfall), spec,
                           int(self.ctx.gs.frame) if self.ctx.gs else 0, reflex=reflex)
        return "nair"


class FixedNairLedgePolicy(LedgeContextPolicy):
    """Frozen learned_ledge selector with the one-frame nair correction."""

    def setup(self, controller) -> None:
        self.executor = FixedNairExecutor(controller, self.port, self.opponent_port, reflexes=True)
