"""Student-local recovery executor with a Battlefield underside correction.

The learned selector is deliberately left untouched.  Only the implementation
of its existing ``recover`` action differs from the upstream executor.
"""
from __future__ import annotations

import math
from collections import Counter

import melee
from melee import Action as A, Button as B

from melee_llm.actions import (
    Input, Executor, Running, Spec, UPB_REACH, air_jump, press, side_b, stick,
    wait_free,
)
from melee_llm.state import DEAD, LEDGE, SPACIES, UPB_IDS, actionable, ledge_x


# Battlefield's native ledge root comes from libmelee (71.30785...).  A Firefox
# trajectory coming from below must cross the underside plane outside that
# root; otherwise it hits the sloped belly and loses all horizontal motion.
BF_UNDERSIDE_Y = -12.0
LEDGE_CLEARANCE = 4.0
VELOCITY_LOOKAHEAD = 6.0


def _velocity(me) -> tuple[float, float]:
    """Actual total velocity fields exposed by libmelee's PlayerState ABI."""
    vx = float(getattr(me, "speed_air_x_self", 0.0) + getattr(me, "speed_x_attack", 0.0))
    vy = float(getattr(me, "speed_y_self", 0.0) + getattr(me, "speed_y_attack", 0.0))
    return vx, vy


def recovery_aim(c, target: str = "ledge", telemetry: dict | None = None) -> tuple[float, float]:
    """Aim at the native ledge root, clearing Battlefield's underside first.

    Everywhere outside the narrow Battlefield-below-stage frontier this calls
    the upstream aim function, preserving the prior executor exactly.
    """
    # Kept local to tolerate older melee-llm packages without exporting it.
    from melee_llm.actions import _aim as upstream_aim

    me = c.me
    x, y = float(me.position.x), float(me.position.y)
    lx = float(ledge_x(c.stage))
    is_battlefield = c.stage == melee.Stage.BATTLEFIELD
    # Fox latches the Firefox direction during SWORD_DANCE_3_LOW (value 354).
    # Inputs after launch cannot change the trajectory and must not inflate the
    # measured intervention rate.
    aiming_firefox = getattr(me, "action", None) == A.SWORD_DANCE_3_LOW
    below_inside = (target == "ledge" and is_battlefield and aiming_firefox
                    and y < BF_UNDERSIDE_Y and abs(x) < lx - 2.0)
    if not below_inside:
        return upstream_aim(c, target)

    sign = 1.0 if x >= 0 else -1.0
    vx, vy = _velocity(me)
    # Lead against inward momentum while charging Firefox.  Vertical lead is
    # intentionally short: its launch velocity is large and direction is
    # already latched by then, whereas charge drift persists for many frames.
    predicted_x = x + vx * VELOCITY_LOOKAHEAD
    predicted_y = y + max(-2.0, min(2.0, vy)) * 2.0
    tx, ty = sign * (lx + LEDGE_CLEARANCE), -8.0
    dx, dy = tx - predicted_x, ty - predicted_y
    n = math.hypot(dx, dy) or 1.0
    ux, uy = dx / n, dy / n

    if telemetry is not None:
        telemetry["corrected_aim_frames"] += 1
        # Crossing estimate uses the actual position (not the velocity-lead
        # origin) and is the directly falsifiable collision-safety measure.
        cross_x = x + ux * ((BF_UNDERSIDE_Y - y) / max(uy, 1e-6))
        telemetry["min_crossing_clearance"] = min(
            telemetry.get("min_crossing_clearance", math.inf), abs(cross_x) - (lx - 1.0)
        )
        if len(telemetry["aim_events"]) < 128:
            telemetry["aim_events"].append({
                "frame": int(c.gs.frame), "xy": [x, y], "velocity": [vx, vy],
                "unit_aim": [ux, uy], "underside_cross_x": cross_x,
                "native_ledge_x": lx,
            })
    return stick(ux, uy)


def student_up_b(c, target: str = "ledge", telemetry: dict | None = None):
    yield press(B.BUTTON_B, main=(0, 1))
    for _ in range(120):
        me = c.me
        if me.action in LEDGE or (me.on_ground and actionable(me)):
            return "ledge" if me.action in LEDGE else "landed"
        if me.action in DEAD:
            return "died"
        if me.action in (A.DEAD_FALL, A.SPECIAL_FALL_FORWARD, A.SPECIAL_FALL_BACK) or (
                me.action.value not in UPB_IDS and me.character in SPACIES and not me.on_ground):
            yield Input(stick(c.sign("center"), 0))
        else:
            yield Input(recovery_aim(c, target, telemetry))
    yield from wait_free(c, 30)
    return "ok"


def student_recover(c, telemetry: dict | None = None):
    """Upstream recovery with only its up-B aimer replaced."""
    if telemetry is not None:
        telemetry["recoveries"] += 1
    for _ in range(300):
        me = c.me
        if me.action in DEAD:
            if telemetry is not None:
                telemetry["outcomes"]["died"] += 1
            return "died"
        if me.on_ground or me.action in LEDGE:
            outcome = "ledge" if me.action in LEDGE else "ground"
            if telemetry is not None:
                telemetry["outcomes"][outcome] += 1
            return "safe"
        if not actionable(me):
            yield Input(stick(c.sign("center"), .3))
            continue
        x, y = float(me.position.x), float(me.position.y)
        dx = ledge_x(c.stage) - abs(x)
        if dx > 5 and y > -5:
            if telemetry is not None:
                telemetry["outcomes"]["over_stage"] += 1
            return "over stage"
        dist = math.hypot(dx, y)
        reach = UPB_REACH.get(me.character, 45)
        if me.jumps_left > 0 and (y < -15 or dist > reach * .9):
            yield from air_jump(c, c.sign("center"))
            for _ in range(8):
                yield Input(stick(c.sign("center"), 0))
            continue
        if me.character in SPACIES and 25 < -dx < reach * .8 and -12 < y < 10:
            return f"side-b: {(yield from side_b(c, 'center'))}"
        if dist < reach or y < -25 or me.speed_y_self < 0 and me.jumps_left == 0:
            r = yield from student_up_b(c, "ledge", telemetry)
            if telemetry is not None:
                telemetry["outcomes"][r] += 1
            return f"up-b: {r}"
        yield Input(stick(c.sign("center"), 0))
    if telemetry is not None:
        telemetry["outcomes"]["timeout"] += 1
    return "timeout"


STUDENT_RECOVER_SPEC = Spec(
    student_recover, "Student-local Battlefield underside-safe recovery.", {}, max_frames=300
)


class StudentRecoveryExecutor(Executor):
    """Executor preserving upstream scheduling/reflexes with local recovery."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.recovery_metrics = {
            "schema": "fox-contact-student-recovery-v1", "recoveries": 0,
            "corrected_aim_frames": 0, "min_crossing_clearance": math.inf,
            "outcomes": Counter(), "aim_events": [],
        }

    def _running_recovery(self, reflex: bool) -> Running:
        gen = student_recover(self.ctx, self.recovery_metrics)
        frame = int(self.ctx.gs.frame) if self.ctx.gs else 0
        return Running("recover", gen, STUDENT_RECOVER_SPEC, frame, reflex=reflex)

    def start(self, decision: dict, reflex: bool = False) -> str:
        if decision.get("action") != "recover":
            return super().start(decision, reflex)
        if self.cur:
            self._finish("interrupted")
        self.cur = self._running_recovery(reflex)
        return "recover"

    def _start_reflex(self, name, gen, spec):
        if name == "recover":
            # Ignore the already-created upstream generator from Executor._reflex.
            gen.close()
            self.cur = self._running_recovery(True)
        else:
            super()._start_reflex(name, gen, spec)

    def recovery_telemetry(self) -> dict:
        m = dict(self.recovery_metrics)
        m["outcomes"] = dict(m["outcomes"])
        if math.isinf(m["min_crossing_clearance"]):
            m["min_crossing_clearance"] = None
        return m
