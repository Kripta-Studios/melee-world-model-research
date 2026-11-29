from types import SimpleNamespace as S

import melee
from melee import Button as B

from melee_llm.actions import _aim as upstream_aim
from research.fox_contact.student.recovery_executor import recovery_aim, student_up_b


class Ctx:
    def __init__(self, me, stage=melee.Stage.BATTLEFIELD):
        self.me, self.stage, self.gs = me, stage, S(frame=3182)
    def sign(self, direction):
        return -1 if self.me.position.x > 0 else 1


def fox(x, y, vx=0.0, vy=0.0):
    return S(position=S(x=x, y=y), speed_air_x_self=vx, speed_x_attack=0.0,
             speed_y_self=vy, speed_y_attack=0.0,
             action=melee.Action.SWORD_DANCE_3_LOW, on_ground=False,
             character=melee.Character.FOX)


def unit(inp):
    return 2 * inp[0] - 1, 2 * inp[1] - 1


def crossing_x(x, y, inp, plane=-12.0):
    ux, uy = unit(inp)
    return x + ux * (plane - y) / uy


def test_replay_frontier_clears_battlefield_native_ledge_root():
    c = Ctx(fox(51.349, -33.133, vx=-.124, vy=-.18))
    old, new = upstream_aim(c, "ledge"), recovery_aim(c, "ledge")
    assert abs(crossing_x(51.349, -33.133, old)) < 55
    assert crossing_x(51.349, -33.133, new) > 70.307


def test_inward_velocity_increases_outward_aim():
    still = unit(recovery_aim(Ctx(fox(60.169, -31.963)), "ledge"))[0]
    inward = unit(recovery_aim(Ctx(fox(60.169, -31.963, vx=-.604)), "ledge"))[0]
    assert inward > still > 0


def test_left_side_is_symmetric():
    right = unit(recovery_aim(Ctx(fox(53, -32)), "ledge"))[0]
    left = unit(recovery_aim(Ctx(fox(-53, -32), melee.Stage.BATTLEFIELD), "ledge"))[0]
    assert abs(right + left) < 1e-9


def test_outside_frontier_and_final_destination_are_unchanged():
    for c in (Ctx(fox(72, -30)), Ctx(fox(51, -10)),
              Ctx(fox(51, -33), melee.Stage.FINAL_DESTINATION)):
        assert recovery_aim(c, "ledge") == upstream_aim(c, "ledge")


def test_macro_emits_corrected_physical_stick_after_native_up_b_press():
    c = Ctx(fox(60.169, -31.963, vx=-.604))
    metrics = {"corrected_aim_frames": 0, "min_crossing_clearance": float("inf"),
               "aim_events": []}
    g = student_up_b(c, telemetry=metrics)
    first = next(g)
    assert B.BUTTON_B in first.buttons and first.main == (0.5, 1.0)
    aimed = next(g)
    assert aimed.main[0] > .5 and aimed.main[1] > .5
    assert metrics["corrected_aim_frames"] == 1
    assert metrics["min_crossing_clearance"] > 0
