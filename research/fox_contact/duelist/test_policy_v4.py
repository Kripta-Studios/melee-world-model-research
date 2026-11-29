from types import SimpleNamespace

import melee

from research.fox_contact.duelist.policy_v4 import ContactDuelistPolicy


def p(x, *, action=melee.Action.STANDING, facing=True, ground=True):
    return SimpleNamespace(position=SimpleNamespace(x=x, y=0), action=action,
        action_frame=8, on_ground=ground, facing=facing, off_stage=False,
        percent=0, shield_strength=60, invulnerable=False,
        speed_ground_x_self=0, speed_air_x_self=0, speed_x_attack=0,
        speed_y_self=0, speed_y_attack=0, hitstun_frames_left=0,
        hitlag_left=0, character=melee.Character.FOX, jumps_left=2)


def choose(gap, opp_action=melee.Action.STANDING):
    gs = SimpleNamespace(players={1: p(0), 2: p(gap, action=opp_action, facing=False)},
                         stage=melee.Stage.FINAL_DESTINATION)
    return ContactDuelistPolicy(1, 2, style="contact_first").decide(gs)["action"]


def test_adjacent_neutral_uses_shine():
    assert choose(5) == "shine"


def test_opening_band_uses_upsmash():
    assert choose(12) == "usmash"


def test_shield_is_still_grabbed():
    assert choose(9, melee.Action.SHIELD) == "grab"


def test_ledge_hang_has_explicit_getup():
    me = p(-88, action=melee.Action.EDGE_HANGING, ground=False)
    gs = SimpleNamespace(players={1: me, 2: p(0, facing=False)},
                         stage=melee.Stage.FINAL_DESTINATION)
    d = ContactDuelistPolicy(1, 2, style="contact_first").decide(gs)
    assert d == {"action": "ledge", "ledge": "getup"}

