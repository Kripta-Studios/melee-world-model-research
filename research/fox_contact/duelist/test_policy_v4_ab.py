from types import SimpleNamespace

import melee

from research.fox_contact.duelist.policy_v4 import ContactDuelistPolicy
from research.fox_contact.duelist.policy_v4_ab import ContactDuelistNoLedgeGuard
from research.fox_contact.duelist.test_policy_v4 import p


def test_only_ledge_decision_differs():
    ledge = p(-71, action=melee.Action.EDGE_HANGING, ground=False)
    opp = p(0, facing=False)
    gs = SimpleNamespace(players={1: ledge, 2: opp}, stage=melee.Stage.BATTLEFIELD)
    assert ContactDuelistPolicy(1, 2).decide(gs) == {"action": "ledge", "ledge": "getup"}
    assert ContactDuelistNoLedgeGuard(1, 2).decide(gs)["action"] == "recover"


def test_nonledge_decisions_are_identical():
    for x in (5, 12, 24, 50):
        gs = SimpleNamespace(players={1: p(0), 2: p(x, facing=False)},
                             stage=melee.Stage.FINAL_DESTINATION)
        assert ContactDuelistNoLedgeGuard(1, 2).decide(gs) == ContactDuelistPolicy(1, 2).decide(gs)

