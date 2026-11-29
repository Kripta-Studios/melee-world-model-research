from types import SimpleNamespace

from tactical_policy import TacticalPolicy


def gs(mx=0, my=0, ox=20, oy=0, jumps=2, opp_hitstun=0, opp_percent=0):
    me = SimpleNamespace(x=mx, y=my, jumps_left=jumps, facing=True,
                         on_ground=True, percent=0, hitstun_frames_left=0)
    opp = SimpleNamespace(x=ox, y=oy, jumps_left=2, facing=False,
                          on_ground=True, percent=opp_percent,
                          hitstun_frames_left=opp_hitstun)
    return SimpleNamespace(players={1: me, 2: opp}, stage=None)


def test_approaches_distant_opponent():
    out = TacticalPolicy(1, 2).act(gs(ox=30))
    assert out["main"][0] == 1.0


def test_close_range_uses_shine_or_jab():
    policy = TacticalPolicy(1, 2)
    seen = {tuple(policy.act(gs(ox=3))["buttons"]) for _ in range(8)}
    assert ("BUTTON_A",) in seen and ("BUTTON_B",) in seen


def test_offstage_recovery_aims_inward():
    policy = TacticalPolicy(1, 2)
    out = policy.act(gs(mx=75, my=-20, ox=0, jumps=0))
    assert out["main"][0] < .5 and "BUTTON_B" in out["buttons"]


def test_hitstun_high_percent_punish_uses_cstick():
    out = TacticalPolicy(1, 2).act(gs(ox=8, opp_hitstun=5, opp_percent=100))
    assert out["c"][0] == 1.0
