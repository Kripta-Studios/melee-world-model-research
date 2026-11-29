"""Dolphin Agent adapter for a frozen learned macro scheduler."""
from __future__ import annotations
import json
from pathlib import Path
import melee

from melee_llm.agents.base import Agent
from research.fox_contact.macro_rl.macro_policy import LearnedMacroPolicy, MacroParams


class MacroRLAgent(Agent):
    def __init__(self, params_json: str | Path):
        super().__init__(character=melee.Character.FOX)
        self.params_json = Path(params_json)

    @property
    def name(self): return "fox_contact:macro_rl"

    def setup(self, controller, port: int, opponent_port: int):
        super().setup(controller, port, opponent_port)
        raw = json.loads(self.params_json.read_text())["params"]
        self.policy = LearnedMacroPolicy(port, opponent_port, MacroParams(**raw))
        self.policy.setup(controller)

    def step(self, gs): self.policy.step(gs)

    def telemetry(self): return self.policy.telemetry()
