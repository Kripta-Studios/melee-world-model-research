from types import SimpleNamespace

import melee

from research.fox_contact.duelist.policy import DuelistPolicy


def player(x, y=0, *, action=melee.Action.STANDING, frame=1, ground=True,
           facing=True, off=False, pct=0, shield=60, vx=0, hitstun=0):
    return SimpleNamespace(position=SimpleNamespace(x=x, y=y), action=action,
        action_frame=frame, on_ground=ground, facing=facing, off_stage=off,
        percent=pct, shield_strength=shield, invulnerable=False,
        speed_ground_x_self=vx, speed_air_x_self=vx, speed_x_attack=0,
        speed_y_self=0, speed_y_attack=0, hitstun_frames_left=hitstun,
        hitlag_left=0, character=melee.Character.FOX, jumps_left=2)


def state(me, opp):
    return SimpleNamespace(players={1: me, 2: opp}, stage=melee.Stage.FINAL_DESTINATION)


def action(me, opp):
    return DuelistPolicy(1, 2).decide(state(me, opp))["action"]


def test_recovers_before_fighting():
    assert action(player(95, -8, ground=False, off=True), player(30)) == "recover"


def test_grabs_out_of_shield_when_opponent_is_close():
    assert action(player(0, action=melee.Action.SHIELD), player(7, facing=False)) == "grab"


def test_upsmashes_vulnerable_opponent():
    opp = player(11, action=melee.Action.DAMAGE_HIGH_1, hitstun=5, facing=False)
    assert action(player(0), opp) == "usmash"


def test_short_hop_nair_is_midrange_entry():
    assert action(player(0), player(22, facing=False)) == "nair"


def test_lasers_at_range_when_facing():
    assert action(player(0, facing=True), player(50, facing=False)) == "laser"

