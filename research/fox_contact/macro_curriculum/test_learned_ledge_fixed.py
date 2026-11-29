from types import SimpleNamespace

import melee
from melee import Action as A, Button as B

from melee_llm.actions import Ctx, Input, aerial
from research.fox_contact.macro_curriculum.policy import ContextMacroPolicy
from research.fox_contact.macro_curriculum.ledge_policy import LedgeContextPolicy
from research.fox_contact.macro_curriculum.learned_ledge_fixed import FixedNairLedgePolicy
from research.fox_contact.macro_curriculum.learned_ledge_fixed import fixed_nair


def player(*, x=0, y=1, on_ground=False, action=A.JUMPING_FORWARD, facing=True):
    return SimpleNamespace(position=SimpleNamespace(x=x, y=y), on_ground=on_ground,
                           action=action, action_frame=1, facing=facing, jumps_left=1,
                           speed_y_self=1.0, speed_y_attack=0.0, hitlag_left=0,
                           hitstun_frames_left=0, character=melee.Character.FOX, off_stage=False)


def test_attack_frame_is_neutral_but_following_drift_is_toward():
    gs = SimpleNamespace(players={1: player(), 2: player(x=20)}, stage=melee.Stage.BATTLEFIELD)
    ctx = Ctx(1, 2, gs)
    gen = fixed_nair(ctx, jump_="none", dir="toward", fastfall=False)
    attack = next(gen)
    drift = next(gen)
    assert attack == Input(buttons=frozenset({B.BUTTON_A}))
    assert drift.main[0] > .5 and not drift.buttons


def test_attack_frame_neutral_on_both_sides():
    for own_x, rival_x in ((-10, 10), (10, -10)):
        gs = SimpleNamespace(players={1: player(x=own_x), 2: player(x=rival_x)},
                             stage=melee.Stage.FINAL_DESTINATION)
        assert next(fixed_nair(Ctx(1, 2, gs), jump_="none")).main == (.5, .5)


def test_generator_diff_is_only_horizontal_axis_on_a_frame():
    gs = SimpleNamespace(players={1: player(), 2: player(x=20)}, stage=melee.Stage.BATTLEFIELD)
    old = aerial(Ctx(1, 2, gs), "nair", "none", "toward", False)
    new = fixed_nair(Ctx(1, 2, gs), "none", "toward", False)
    old_first, new_first = next(old), next(new)
    assert old_first.buttons == new_first.buttons == frozenset({B.BUTTON_A})
    assert old_first.main[0] > .5 and new_first.main == (.5, .5)
    assert next(old) == next(new)


def test_selector_decisions_are_inherited_unchanged():
    weights = [[0.0] * 10 for _ in range(8)]
    weights[0][0] = 3.0
    old = LedgeContextPolicy(1, 2, weights)
    new = FixedNairLedgePolicy(1, 2, weights)
    for gap in (5, 20, 45):
        me = player(x=0, y=0, on_ground=True, action=A.STANDING)
        me.off_stage = False
        me.percent = 0; me.shield_strength = 60; me.invulnerable = False
        me.speed_ground_x_self = me.speed_air_x_self = me.speed_x_attack = 0
        opp = player(x=gap, y=0, on_ground=True, action=A.STANDING, facing=False)
        opp.off_stage = False; opp.percent = 0; opp.shield_strength = 60; opp.invulnerable = False
        opp.speed_ground_x_self = opp.speed_air_x_self = opp.speed_x_attack = 0
        state = SimpleNamespace(players={1: me, 2: opp}, stage=melee.Stage.BATTLEFIELD)
        assert old.decide(state) == new.decide(state)
