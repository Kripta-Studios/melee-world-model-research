from types import SimpleNamespace
import melee

from policy_v3_counter import ExchangeCounterPolicy


def player(x, y=0, *, action=melee.Action.STANDING, frame=1, ground=True,
           facing=True, pct=0, hitstun=0, off=False):
    return SimpleNamespace(position=SimpleNamespace(x=x, y=y), action=action,
        action_frame=frame, on_ground=ground, facing=facing, off_stage=off,
        percent=pct, shield_strength=60, invulnerable=False,
        speed_ground_x_self=0, speed_air_x_self=0, speed_x_attack=0,
        speed_y_self=0, speed_y_attack=0, hitstun_frames_left=hitstun,
        hitlag_left=0, character=melee.Character.FOX, jumps_left=2)


def state(me, opp):
    return SimpleNamespace(players={1: me, 2: opp}, stage=melee.Stage.FINAL_DESTINATION)


def test_close_low_percent_confirm_uses_shine():
    p = ExchangeCounterPolicy(1, 2)
    opp = player(10, action=melee.Action.DAMAGE_HIGH_1, hitstun=5, facing=False, pct=20)
    assert p.decide(state(player(0), opp))["action"] == "shine"


def test_close_high_percent_confirm_uses_usmash():
    p = ExchangeCounterPolicy(1, 2)
    opp = player(10, action=melee.Action.DAMAGE_HIGH_1, hitstun=5, facing=False, pct=90)
    assert p.decide(state(player(0), opp))["action"] == "usmash"


def test_airborne_high_percent_confirm_uses_bair():
    p = ExchangeCounterPolicy(1, 2)
    opp = player(12, y=5, action=melee.Action.DAMAGE_HIGH_1, hitstun=5,
                 ground=False, facing=False, pct=80)
    assert p.decide(state(player(0), opp))["action"] == "bair"
