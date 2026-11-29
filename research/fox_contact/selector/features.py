"""Feature ABI shared by the v2 trainer and the live raw-Slippi adapter.

The feature extractor intentionally uses only information available at the
decision frame.  In particular it never consumes the branch-reactive rival
commands stored after the first candidate frame in the v2 archive.
"""
from __future__ import annotations

import numpy as np

OFFSETS = (-1, -2, -4, -8, -16)
BUTTON_MASKS = (0x0010, 0x0020, 0x0040, 0x0100, 0x0200, 0x0400)
PAD_FIELDS = ("buttons", "main_x", "main_y", "c_x", "c_y", "l", "r")
FEATURE_VERSION = "contact-causal-v2"


def _safe(x: float) -> float:
    return float(np.nan_to_num(float(x), nan=0.0, posinf=0.0, neginf=0.0))


def _v2_player(p) -> list[float]:
    inv = int(p["hurtbox_state"])
    return [_safe(p["pos_x"]), _safe(p["pos_y"]),
            _safe(p["speed_air_x_self"]), _safe(p["speed_ground_x_self"]),
            _safe(p["speed_y_self"]), _safe(p["speed_x_attack"]),
            _safe(p["speed_y_attack"]), _safe(p["percent"]),
            _safe(p["shield_hp"]), min(_safe(p["action_frame"]), 200.0),
            _safe(p["hitstun"]), _safe(p["hitlag"]), _safe(p["stocks"]),
            _safe(p["jumps_left"]), 1.0 if int(p["facing"]) else -1.0,
            1.0 - _safe(p["on_ground"]),
            float(inv == 0), float(inv == 1), float(inv >= 2),
            float(min(int(p["action_id"]), 511))]


def _raw_player(p) -> list[float]:
    inv = int(p["invuln"])
    return [_safe(p["pos"][0]), _safe(p["pos"][1]),
            *[_safe(x) for x in p["vel"]], _safe(p["percent"]),
            _safe(p["shield"]), min(_safe(p["state_age"]), 200.0),
            _safe(p["hitstun"]), _safe(p["hitlag"]), _safe(p["stocks"]),
            _safe(p["jumps"]), _safe(p["facing"]), _safe(p["airborne"]),
            float(inv == 0), float(inv == 1), float(inv >= 2),
            float(min(int(p["action"]), 511))]


def _v2_pad(p) -> list[float]:
    b = int(p["buttons"])
    return [_safe(p["main_x"]) / 80, _safe(p["main_y"]) / 80,
            _safe(p["c_x"]) / 80, _safe(p["c_y"]) / 80,
            _safe(p["l"]) / 140, _safe(p["r"]) / 140,
            *[float(bool(b & q)) for q in BUTTON_MASKS]]


def _raw_pad(p) -> list[float]:
    b = int(p["buttons"])
    return [_safe(p["stick"][0]) / 80, _safe(p["stick"][1]) / 80,
            _safe(p["cstick"][0]) / 80, _safe(p["cstick"][1]) / 80,
            _safe(p["trigger"][0]) / 140, _safe(p["trigger"][1]) / 140,
            *[float(bool(b & q)) for q in BUTTON_MASKS]]


def _state_features(players, pads, stage: int, kind: str) -> list[float]:
    pf = _v2_player if kind == "v2" else _raw_player
    cf = _v2_pad if kind == "v2" else _raw_pad
    out: list[float] = []
    n = len(players)
    if n < 1:
        raise ValueError("at least one history frame is required")
    for off in OFFSETS:
        i = max(0, n + off)
        a, b = pf(players[i][0]), pf(players[i][1])
        out.extend(a); out.extend(b)
        # Explicit relative geometry and damage makes the small-data model less
        # dependent on discovering subtraction with axis-aligned trees.
        out.extend((b[0] - a[0], b[1] - a[1], abs(b[0] - a[0]),
                    b[7] - a[7], b[8] - a[8], b[10] - a[10]))
    for side in (0, 1):
        now, old = pf(players[-1][side]), pf(players[max(0, n - 4)][side])
        out.extend(now[i] - old[i] for i in (0, 1, 7, 9))
        for off in (-1, -2):
            out.extend(cf(pads[max(0, n + off)][side]))
    out.extend((float(stage == 31), float(stage == 32)))
    return out


def _candidate_features(own_seq, rival_root, logp: float, kind: str) -> list[float]:
    cf = _v2_pad if kind == "v2" else _raw_pad
    out: list[float] = []
    # Rival input is deliberately persisted from the decision frame. The v2
    # branch's later reactive rival commands are counterfactual future data.
    rival = cf(rival_root)
    for own in own_seq:
        out.extend(cf(own)); out.extend(rival)
    b = int(own_seq[0]["buttons"])
    out.extend(float(bool(b & q)) for q in BUTTON_MASKS)
    out.append(_safe(logp))
    return out


def v2_feature(history_slots, history_actions, candidate_plan, stage: int,
               logp: float) -> np.ndarray:
    players = [[history_slots[t, 0], history_slots[t, 1]]
               for t in range(len(history_slots))]
    pads = [[history_actions[t, 0], history_actions[t, 1]]
            for t in range(len(history_actions))]
    state = _state_features(players, pads, int(stage), "v2")
    own = [candidate_plan[t, 0] for t in range(4)]
    return np.asarray(state + _candidate_features(own, history_actions[-1, 1], logp, "v2"),
                      dtype=np.float32)


def live_feature(history, candidate_seq, stage: int, logp: float) -> np.ndarray:
    players = [[f["me"], f["opp"]] for f in history]
    pads = [[f["me_pad"], f["opp_pad"]] for f in history]
    state = _state_features(players, pads, int(stage), "raw")
    return np.asarray(state + _candidate_features(candidate_seq, history[-1]["opp_pad"], logp, "raw"),
                      dtype=np.float32)


def raw_pad_dtype() -> np.dtype:
    return np.dtype([("buttons", "<u2"), ("stick", "i1", 2),
                     ("cstick", "i1", 2), ("trigger", "u1", 2)])


def choice_to_raw(choice: dict[str, int], centers: np.ndarray) -> np.void:
    """Decode the four meleebot heads to the exact RawFrames pad ABI."""
    from meleebot import features as fe
    out = np.zeros((), dtype=raw_pad_dtype())
    out["stick"] = np.rint(centers[int(choice["stick"])]).astype(np.int8)
    c = int(choice["cstick"])
    out["cstick"] = (0, 0) if c == 0 else np.rint(fe.CSTICK_DIRS[c - 1] * 80).astype(np.int8)
    bits = int(choice["buttons"]); physical = 0
    for i, b in enumerate((0x0100, 0x0200, 0x0010, 0x0400, 0x0040)):
        if bits >> i & 1: physical |= b
    out["buttons"] = physical
    out["trigger"] = (140 if bits >> 4 & 1 else int(fe.SHOULDER_LEVELS[int(choice["shoulder"])]), 0)
    return out
