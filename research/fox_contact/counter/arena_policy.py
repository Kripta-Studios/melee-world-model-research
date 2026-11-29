"""Deployable no-rollback wrapper for the frozen OWN-Fox counter selector."""
from __future__ import annotations

import json
import math
from pathlib import Path


PARAMS_PATH = Path(__file__).with_name("policy.json")


def tactical_controller(me, opp, controller: dict, age: int, params: dict) -> tuple[dict, str]:
    """Return a physical controller dict and the selected transparent tactic."""
    out = {**controller, "buttons": list(controller.get("buttons", []))}
    x, y = float(me["pos"][0]), float(me["pos"][1])
    dx, dy = float(opp["pos"][0] - x), float(opp["pos"][1] - y)
    distance = math.hypot(dx, dy)
    toward = 1.0 if dx >= 0 else 0.0
    if abs(x) > params["edge_x"] or y < params["recover_y"]:
        out.update(main=(0.0 if x > 0 else 1.0, 1.0 if y < -8 else 0.72),
                   c=(0.5, 0.5), l=0.0, r=0.0)
        jumps, phase = int(me["jumps"]), age % 12
        out["buttons"] = (["BUTTON_X"] if jumps > 0 and phase < 2 else
                          (["BUTTON_B"] if y < -18 and phase < 3 else []))
        return out, "recover"
    if distance > params["far"]:
        out.update(main=(toward, 0.5), c=(0.5, 0.5), l=0.0, r=0.0, buttons=[])
        return out, "approach"
    if distance < params["near"]:
        phase = age % 10
        if params["shield_bias"] > max(params["attack_bias"], params["jump_bias"]) and phase < 3:
            out.update(main=(0.5, 0.5), l=1.0, r=0.0, buttons=[])
            return out, "shield"
        if params["jump_bias"] > params["attack_bias"]:
            out.update(main=(toward, 0.5), buttons=["BUTTON_X"] if phase < 2 else ["BUTTON_A"])
            return out, "jump"
        out.update(main=(toward, 0.0 if phase < 3 else 0.5),
                   buttons=["BUTTON_B"] if phase < 3 else ["BUTTON_A"])
        return out, "attack"
    if age % 12 < 3:
        out.update(main=(toward, 0.5), buttons=["BUTTON_Z"])
        return out, "attack"
    return out, "baseline"


class ArenaCounterPolicy:
    """OWN meleebot checkpoint plus the frozen CEM selector.

    This wrapper performs no simulator rollback and is suitable for the normal
    arena/Dolphin loop.  It intentionally has no access to the opponent model.
    """

    def __init__(self, checkpoint, port, opponent_port, **policy_kwargs):
        from meleebot.play import Policy
        payload = json.loads(PARAMS_PATH.read_text())
        self.params = payload["params"]
        self.identity = payload["identity"]
        self.base = Policy(checkpoint, port, opponent_port, **policy_kwargs)
        self.port, self.opponent_port, self.age = port, opponent_port, 0
        self.counts = {name: 0 for name in ("baseline", "recover", "approach", "attack", "jump", "shield")}

    @property
    def ckpt(self):
        return self.base.ckpt

    def set_steer(self, steer):
        return self.base.set_steer(steer)

    def act(self, gamestate):
        controller = self.base.act(gamestate)
        if controller is None:
            return None
        frame = self.base.raw.frame(gamestate.frame, self.port, self.opponent_port)
        if frame is None:
            return controller
        self.age += 1
        controller, tactic = tactical_controller(frame["me"], frame["opp"], controller,
                                                 self.age, self.params)
        self.counts[tactic] += 1
        return controller
