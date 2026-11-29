from types import SimpleNamespace

import melee

from research.fox_contact.duelist.policy_v2 import AntiEntryDuelistPolicy


def p(x, *, action=melee.Action.STANDING, frame=1, facing=True, vx=0):
    return SimpleNamespace(position=SimpleNamespace(x=x, y=0), action=action,
        action_frame=frame, on_ground=True, facing=facing, off_stage=False,
        percent=0, shield_strength=60, invulnerable=False,
        speed_ground_x_self=vx, speed_air_x_self=vx, speed_x_attack=0,
        speed_y_self=0, speed_y_attack=0, hitstun_frames_left=0,
        hitlag_left=0, character=melee.Character.FOX, jumps_left=2)


def choose(me, opp):
    gs = SimpleNamespace(players={1: me, 2: opp}, stage=melee.Stage.FINAL_DESTINATION)
    return AntiEntryDuelistPolicy(1, 2, style="anti_entry").decide(gs)["action"]


def test_anticipates_close_entry_with_shield():
    assert choose(p(0), p(16, facing=False, vx=-1)) == "shield"


def test_grabs_close_opponent_from_shield():
    assert choose(p(0, action=melee.Action.SHIELD), p(10, facing=False)) == "grab"


def test_retreats_instead_of_speculative_nair():
    assert choose(p(0), p(21, facing=False)) == "retreat"

