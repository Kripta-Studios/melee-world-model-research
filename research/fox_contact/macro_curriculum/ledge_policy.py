"""Frozen contextual selector with an explicit get-up after grabbing the ledge."""

from melee_llm.state import LEDGE

from research.fox_contact.macro_curriculum.policy import ContextMacroPolicy


class LedgeContextPolicy(ContextMacroPolicy):
    def decide(self, gs):
        if gs.players[self.port].action in LEDGE:
            return {"action": "ledge", "ledge": "getup"}
        return super().decide(gs)


class ContestedLedgePolicy(LedgeContextPolicy):
    """Keep the ledge while a nearby opponent is recovering on the same side."""

    def decide(self, gs):
        own, rival = gs.players[self.port], gs.players[self.opponent_port]
        if own.action in LEDGE and rival.off_stage:
            x, y = own.position.x, own.position.y
            dx, dy = rival.position.x - x, rival.position.y - y
            if x * rival.position.x > 0 and dx * dx + dy * dy <= 30**2:
                return {"action": "wait", "frames": 2}
        return super().decide(gs)
