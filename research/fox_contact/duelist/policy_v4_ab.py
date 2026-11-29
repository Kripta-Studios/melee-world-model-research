"""Single-mechanism ablation for the frozen v4 ledge guard."""
from __future__ import annotations

from melee_llm.state import LEDGE

from research.fox_contact.duelist.policy import DuelistPolicy
from research.fox_contact.duelist.policy_v4 import ContactDuelistPolicy


class ContactDuelistNoLedgeGuard(ContactDuelistPolicy):
    """Frozen v4 except EDGE states fall through to the original v1 choice."""

    def decide(self, gs) -> dict:
        if gs.players[self.port].action in LEDGE:
            return DuelistPolicy.decide(self, gs)
        return super().decide(gs)

