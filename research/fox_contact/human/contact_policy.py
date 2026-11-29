"""Model, feature ABI and executable macro library for the contact pilot."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np
import torch
from torch import nn

FEATURE_NAMES = (
    "dx", "dy", "distance", "toward_sign", "me_vx_air", "me_vx_ground",
    "me_vy", "me_kbx", "me_kby", "opp_vx_air", "opp_vx_ground", "opp_vy",
    "opp_kbx", "opp_kby", "me_percent", "opp_percent", "me_shield",
    "opp_shield", "me_state_age", "opp_state_age", "me_hitstun", "opp_hitstun",
    "me_hitlag", "opp_hitlag", "me_stocks", "opp_stocks", "me_jumps",
    "opp_jumps", "me_facing_toward", "opp_facing_toward", "me_airborne",
    "opp_airborne", "me_invuln", "opp_invuln", "prev_stick_x_toward",
    "prev_stick_y", "prev_cstick_active", "prev_trigger", "prev_a", "prev_b",
    "prev_jump", "prev_shield", "prev_z", "command_age",
)
MACROS = ("WAIT", "APPROACH", "RETREAT", "ATTACK", "SPECIAL", "SHIELD", "JUMP", "GRAB")
OUTCOMES = ("NO_TOUCH", "WHIFF", "TOUCH", "PUNISH_CONTEXT")

# Each row is [stick_x, stick_y, cstick_x, cstick_y, L, R, buttons].  Stick x is
# canonical: + means toward the opponent and is mirrored by decode_macro.
MACRO_ROWS = {
    "WAIT": ((0, 0, 0, 0, 0, 0, 0),) * 4,
    "APPROACH": ((80, 0, 0, 0, 0, 0, 0),) * 4,
    "RETREAT": ((-80, 0, 0, 0, 0, 0, 0),) * 4,
    "ATTACK": ((35, 0, 80, 0, 0, 0, 0x0100), (20, 0, 0, 0, 0, 0, 0),
               (0, 0, 0, 0, 0, 0, 0), (0, 0, 0, 0, 0, 0, 0)),
    "SPECIAL": ((0, 0, 0, 0, 0, 0, 0x0200), (0, 0, 0, 0, 0, 0, 0),
                (0, 0, 0, 0, 0, 0, 0), (0, 0, 0, 0, 0, 0, 0)),
    "SHIELD": ((0, 0, 0, 0, 140, 0, 0x0040),) * 4,
    "JUMP": ((0, 80, 0, 0, 0, 0, 0x0400), (0, 80, 0, 0, 0, 0, 0),
             (0, 50, 0, 0, 0, 0, 0), (0, 0, 0, 0, 0, 0, 0)),
    "GRAB": ((30, 0, 0, 0, 0, 0, 0x0010), (20, 0, 0, 0, 0, 0, 0),
             (0, 0, 0, 0, 0, 0, 0), (0, 0, 0, 0, 0, 0, 0)),
}


class ContactNet(nn.Module):
    def __init__(self, n_features: int = len(FEATURE_NAMES), hidden: int = 96):
        super().__init__()
        self.register_buffer("mean", torch.zeros(n_features))
        self.register_buffer("scale", torch.ones(n_features))
        self.trunk = nn.Sequential(nn.Linear(n_features, hidden), nn.SiLU(),
                                   nn.Linear(hidden, hidden), nn.SiLU())
        self.macro = nn.Linear(hidden, len(MACROS))
        self.outcome = nn.Linear(hidden, len(OUTCOMES))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.trunk((x - self.mean) / self.scale)
        return self.macro(z), self.outcome(z)


def decode_macro(index: int, opponent_is_right: bool) -> list[dict]:
    """Decode one model class into the arena's controller dictionaries."""
    name = MACROS[int(index)]
    sign = 1 if opponent_is_right else -1
    return [
        {"stick": [sign * row[0], row[1]], "cstick": [sign * row[2], row[3]],
         "trigger": [row[4], row[5]], "buttons": row[6]}
        for row in MACRO_ROWS[name]
    ]


def observation_to_features(obs: Mapping[str, float]) -> np.ndarray:
    """Stable flat ABI. Missing fields are rejected instead of silently imputed."""
    missing = [name for name in FEATURE_NAMES if name not in obs]
    if missing:
        raise ValueError(f"missing contact ABI fields: {missing}")
    x = np.asarray([obs[name] for name in FEATURE_NAMES], dtype=np.float32)
    if not np.isfinite(x).all():
        raise ValueError("contact ABI requires finite features")
    return x

