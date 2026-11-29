from types import SimpleNamespace

import melee

from research.fox_contact.duelist.policy_v5 import GuardedContactDuelistPolicy
from research.fox_contact.duelist.test_policy_v4 import p


def decide(me, opp):
    gs = SimpleNamespace(players={1: me, 2: opp}, stage=melee.Stage.FINAL_DESTINATION)
    return GuardedContactDuelistPolicy(1, 2, style="guarded_contact").decide(gs)


def test_closing_opponent_is_shielded_before_contact():
    me, opp = p(0), p(18, facing=False)
    opp.speed_ground_x_self = -1.0
    assert decide(me, opp)["action"] == "shield"


def test_close_opponent_is_grabbed_from_shield():
    assert decide(p(0, action=melee.Action.SHIELD), p(11, facing=False))["action"] == "grab"


def test_non_threat_contact_choice_stays_v4():
    assert decide(p(0), p(12, facing=False))["action"] == "usmash"

