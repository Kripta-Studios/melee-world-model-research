"""Frozen contextual selector with an explicit get-up after grabbing the ledge."""

from melee_llm.state import LEDGE

from research.fox_contact.macro_curriculum.policy import ContextMacroPolicy


class LedgeContextPolicy(ContextMacroPolicy):
    def decide(self, gs):
        if gs.players[self.port].action in LEDGE:
            return {"action": "ledge", "ledge": "getup"}
        return super().decide(gs)
