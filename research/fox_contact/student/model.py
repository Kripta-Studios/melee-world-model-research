"""Small from-scratch student distilled from the repository's tactical Fox."""
from __future__ import annotations

import math
from typing import Mapping

import numpy as np
try:
    import torch
    from torch import nn
except ImportError:  # portable NumPy-only Dolphin adapter
    torch = None
    nn = None

FEATURE_NAMES = (
    "me_x", "me_y", "opp_x", "opp_y", "dx", "dy", "distance",
    "me_percent", "opp_percent", "me_hitstun", "opp_hitstun",
    "me_jumps", "me_grounded", "me_facing_toward", "edge_margin",
    "phase8", "phase14", "phase6",
)
SEGMENTS = ("approach", "contact", "recovery")
ACTIONS = (
    "approach", "approach_short_hop", "dash_attack", "close_shine",
    "close_jab", "punish_smash", "punish_shine", "punish_jab",
    "recovery_jump", "recovery_illusion", "recovery_firefox",
    "ledge_safety", "ledge_safety_attack", "aerial_drift", "aerial_drift_attack",
)


if nn is not None:
    class StudentNet(nn.Module):
        def __init__(self, hidden: int = 48):
            super().__init__()
            self.register_buffer("mean", torch.zeros(len(FEATURE_NAMES)))
            self.register_buffer("scale", torch.ones(len(FEATURE_NAMES)))
            self.trunk = nn.Sequential(
                nn.Linear(len(FEATURE_NAMES), hidden), nn.Tanh(),
                nn.Linear(hidden, hidden), nn.Tanh(),
            )
            self.action = nn.Linear(hidden, len(ACTIONS))
            self.segment = nn.Linear(hidden, len(SEGMENTS))

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            z = self.trunk((x - self.mean) / self.scale)
            return self.action(z), self.segment(z)
else:
    class StudentNet:
        def __init__(self, *_, **__):
            raise ImportError("StudentNet training requires torch; use .npz for inference")


def feature_vector(me: Mapping[str, float], opp: Mapping[str, float],
                   edge: float, frame: int) -> np.ndarray:
    mx, my, ox, oy = me["x"], me["y"], opp["x"], opp["y"]
    dx, dy = ox - mx, oy - my
    toward = dx >= 0
    values = (
        mx / 80, my / 50, ox / 80, oy / 50, dx / 80, dy / 50,
        math.hypot(dx, dy) / 100, me["percent"] / 150,
        opp["percent"] / 150, me["hitstun"] / 60,
        opp["hitstun"] / 60, me["jumps"] / 2, float(me["grounded"]),
        float(bool(me["facing"]) == toward), (edge - abs(mx)) / 40,
        (frame % 8) / 7, (frame % 14) / 13, (frame % 6) / 5,
    )
    out = np.asarray(values, dtype=np.float32)
    if not np.isfinite(out).all():
        raise ValueError("student features must be finite")
    return out


def decode_action(name: str, *, toward_right: bool, me_x: float) -> dict:
    toward = 1.0 if toward_right else 0.0
    inward = 1.0 if me_x < 0 else 0.0
    pad = lambda x=.5, y=.5, cx=.5, cy=.5, buttons=(): {
        "main": (float(x), float(y)), "c": (float(cx), float(cy)),
        "l": 0.0, "r": 0.0, "buttons": list(buttons),
    }
    if name == "approach": return pad(x=toward)
    if name == "approach_short_hop": return pad(x=toward, buttons=("BUTTON_X",))
    if name == "dash_attack": return pad(x=toward, buttons=("BUTTON_A",))
    if name == "close_shine" or name == "punish_shine":
        return pad(x=.5, y=0.0, buttons=("BUTTON_B",))
    if name == "close_jab" or name == "punish_jab":
        return pad(x=toward, buttons=("BUTTON_A",))
    if name == "punish_smash": return pad(x=toward, cx=toward)
    if name == "recovery_jump": return pad(x=inward, y=.78, buttons=("BUTTON_X",))
    if name == "recovery_illusion": return pad(x=inward, buttons=("BUTTON_B",))
    if name == "recovery_firefox":
        return pad(x=.82 if inward > .5 else .18, y=.88, buttons=("BUTTON_B",))
    if name == "ledge_safety": return pad(x=inward)
    if name == "ledge_safety_attack": return pad(x=inward, buttons=("BUTTON_A",))
    if name == "aerial_drift" or name == "aerial_drift_attack":
        drift = inward if abs(me_x) > 50 else toward
        return pad(x=drift, buttons=("BUTTON_A",) if name.endswith("attack") else ())
    raise ValueError(f"unknown action {name}")
