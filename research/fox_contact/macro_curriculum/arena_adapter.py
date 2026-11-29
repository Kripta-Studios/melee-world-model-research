"""Dolphin Agent using the frozen contextual macro champion."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import melee
from melee_llm.agents.base import Agent
from research.fox_contact.macro_curriculum.policy import ContextMacroPolicy

HERE = Path(__file__).resolve().parent


class MacroCurriculumAgent(Agent):
    def __init__(self, result=HERE / "result.json"):
        super().__init__(character=melee.Character.FOX); self.result=Path(result)
    @property
    def name(self): return "fox_contact:macro_curriculum_base"
    def setup(self, controller, port, opponent_port):
        super().setup(controller,port,opponent_port)
        weights=np.asarray(json.loads(self.result.read_text())["incumbent_weights"],float)
        self.policy=ContextMacroPolicy(port,opponent_port,weights,style="base_holdout_champion")
        self.policy.setup(controller)
    def step(self,gs): self.policy.step(gs)
    def telemetry(self): return self.policy.telemetry()
