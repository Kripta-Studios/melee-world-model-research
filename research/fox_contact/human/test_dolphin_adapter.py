from types import SimpleNamespace as S

from research.fox_contact.human.contact_policy import FEATURE_NAMES
from research.fox_contact.human.dolphin_adapter import HumanDolphinPolicy, feature_vector


def player(x, y):
    return S(position=S(x=x, y=y), speed_air_x_self=0., speed_ground_x_self=0.,
             speed_y_self=0., speed_x_attack=0., speed_y_attack=0., percent=0.,
             shield_strength=60., action_frame=1, hitstun_frames_left=0,
             hitlag_left=0, stock=4, jumps_left=2, facing=True, on_ground=True,
             invulnerable=False)


def test_feature_shape_and_live_queue():
    prev = {"main": (.5, .5), "c": (.5, .5), "l": 0., "r": 0., "buttons": []}
    assert feature_vector(player(0, 0), player(10, 0), prev, 0).shape == (len(FEATURE_NAMES),)
    policy = HumanDolphinPolicy("research/fox_contact/human/weights/contact_policy.ts", 1, 2)
    gs = S(frame=0, players={1: player(0, 0), 2: player(10, 0)})
    outputs = [policy.act(gs) for _ in range(4)]
    assert all(set(x) == {"main", "c", "l", "r", "buttons"} for x in outputs)
    assert policy.telemetry()["counts"]["model_decisions"] == 1


def test_reset_and_outer_wait():
    policy = HumanDolphinPolicy("research/fox_contact/human/weights/contact_policy.ts", 1, 2)
    gs = S(frame=4, players={1: player(0, 0), 2: player(100, 0)})
    out = policy.act(gs)
    assert out["main"] == (.5, .5)
    gs.frame = 1
    policy.act(gs)
    assert policy.telemetry()["counts"]["resets"] == 1
