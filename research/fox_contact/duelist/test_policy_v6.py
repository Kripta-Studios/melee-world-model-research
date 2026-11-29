from types import SimpleNamespace

import melee
from melee import Button as B

from research.fox_contact.duelist.policy_v6 import reserved_jump_recover


class Ctx:
    def __init__(self, me, stage=melee.Stage.BATTLEFIELD):
        self.me, self.stage = me, stage

    def sign(self, direction):
        assert direction == "center"
        return -1 if self.me.position.x > 0 else 1


def fox(x, y, *, jumps=1, action=melee.Action.FALLING, off=True):
    return SimpleNamespace(position=SimpleNamespace(x=x, y=y), jumps_left=jumps,
        action=action, action_frame=1, on_ground=False, off_stage=off,
        character=melee.Character.FOX, speed_y_self=-.2, speed_y_attack=0,
        hitlag_left=0,
        hitstun_frames_left=5 if action == melee.Action.DAMAGE_FLY_NEUTRAL else 0)


def jump_input(me):
    g = reserved_jump_recover(Ctx(me))
    first, second = next(g), next(g)
    assert not first.buttons
    assert B.BUTTON_Y in second.buttons
    return second


def test_replay_state_right_jumps_inward_before_upb():
    inp = jump_input(fox(69.7, 0))
    assert inp.main[0] < .5 and B.BUTTON_B not in inp.buttons


def test_replay_state_left_is_symmetric():
    inp = jump_input(fox(-69.7, 0))
    assert inp.main[0] > .5 and B.BUTTON_B not in inp.buttons


def test_hitstun_does_not_spend_jump_in_prefix():
    me = fox(69.7, 0, action=melee.Action.DAMAGE_FLY_NEUTRAL)
    inp = next(reserved_jump_recover(Ctx(me)))
    assert B.BUTTON_Y not in inp.buttons and B.BUTTON_B not in inp.buttons


def test_no_jump_keeps_standard_upb_choice():
    me = fox(69.7, 0, jumps=0)
    inp = next(reserved_jump_recover(Ctx(me)))
    assert B.BUTTON_B in inp.buttons and inp.main[1] == 1.0


def test_very_low_far_uses_standard_jump_then_recovery():
    me = fox(110, -55, jumps=1)
    inp = jump_input(me)
    assert inp.main[0] < .5


def test_very_low_far_without_jump_uses_upb():
    me = fox(-110, -55, jumps=0)
    inp = next(reserved_jump_recover(Ctx(me)))
    assert B.BUTTON_B in inp.buttons and inp.main[1] == 1.0

