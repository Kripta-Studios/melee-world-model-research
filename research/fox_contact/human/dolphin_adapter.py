"""Causal libmelee adapter for the standalone human-contact TorchScript."""
from __future__ import annotations

from collections import Counter, deque
import io
import math
from pathlib import Path

import numpy as np
import torch

from .contact_policy import FEATURE_NAMES, MACROS, decode_macro

BUTTONS = {
    0x0100: "BUTTON_A", 0x0200: "BUTTON_B", 0x0400: "BUTTON_X",
    0x0800: "BUTTON_Y", 0x0010: "BUTTON_Z", 0x0020: "BUTTON_R",
    0x0040: "BUTTON_L", 0x0008: "BUTTON_D_UP",
}


def _finite(value, default=0.0) -> float:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return default
    return value if math.isfinite(value) else default


def _packed(row: dict) -> dict:
    def stick(v):
        return (max(0.0, min(1.0, .5 + float(v[0]) / 160)),
                max(0.0, min(1.0, .5 + float(v[1]) / 160)))
    mask = int(row["buttons"])
    return {"main": stick(row["stick"]), "c": stick(row["cstick"]),
            "l": float(row["trigger"][0]) / 140, "r": float(row["trigger"][1]) / 140,
            "buttons": [name for bit, name in BUTTONS.items() if mask & bit]}


def _neutral() -> dict:
    return {"main": (.5, .5), "c": (.5, .5), "l": 0.0, "r": 0.0, "buttons": []}


def _player_values(p):
    pos = getattr(p, "position", None)
    return {
        "x": _finite(getattr(pos, "x", 0)), "y": _finite(getattr(pos, "y", 0)),
        "vx_air": _finite(getattr(p, "speed_air_x_self", 0)),
        "vx_ground": _finite(getattr(p, "speed_ground_x_self", 0)),
        "vy": _finite(getattr(p, "speed_y_self", 0)),
        "kbx": _finite(getattr(p, "speed_x_attack", 0)),
        "kby": _finite(getattr(p, "speed_y_attack", 0)),
        "percent": _finite(getattr(p, "percent", 0)),
        "shield": _finite(getattr(p, "shield_strength", 60)),
        "age": _finite(getattr(p, "action_frame", 0)),
        "hitstun": _finite(getattr(p, "hitstun_frames_left", 0)),
        "hitlag": _finite(getattr(p, "hitlag_left", 0)),
        "stocks": _finite(getattr(p, "stock", 0)),
        "jumps": _finite(getattr(p, "jumps_left", 0)),
        "facing": 1.0 if bool(getattr(p, "facing", True)) else -1.0,
        "airborne": 0.0 if bool(getattr(p, "on_ground", False)) else 1.0,
        "invuln": 1.0 if bool(getattr(p, "invulnerable", False)) else 0.0,
    }


def feature_vector(me, op, previous: dict, command_age: int) -> np.ndarray:
    m, o = _player_values(me), _player_values(op)
    dx, dy = o["x"] - m["x"], o["y"] - m["y"]
    toward = 1.0 if dx >= 0 else -1.0
    buttons = set(previous["buttons"])
    main, c = previous["main"], previous["c"]
    values = [
        dx / 40, dy / 25, math.hypot(dx, dy) / 50, toward,
        m["vx_air"] / 5, m["vx_ground"] / 5, m["vy"] / 5, m["kbx"] / 10, m["kby"] / 10,
        o["vx_air"] / 5, o["vx_ground"] / 5, o["vy"] / 5, o["kbx"] / 10, o["kby"] / 10,
        m["percent"] / 150, o["percent"] / 150, m["shield"] / 60, o["shield"] / 60,
        min(m["age"], 200) / 60, min(o["age"], 200) / 60,
        m["hitstun"] / 60, o["hitstun"] / 60, m["hitlag"] / 10, o["hitlag"] / 10,
        m["stocks"] / 4, o["stocks"] / 4, m["jumps"] / 2, o["jumps"] / 2,
        float(m["facing"] * toward > 0), float(o["facing"] * toward < 0),
        m["airborne"], o["airborne"], m["invuln"] / 2, o["invuln"] / 2,
        (main[0] - .5) * 2 * toward, (main[1] - .5) * 2,
        float(math.hypot(c[0] - .5, c[1] - .5) > .25), max(previous["l"], previous["r"]),
        float("BUTTON_A" in buttons), float("BUTTON_B" in buttons),
        float(bool(buttons & {"BUTTON_X", "BUTTON_Y"})),
        float(bool(buttons & {"BUTTON_L", "BUTTON_R"})), float("BUTTON_Z" in buttons),
        min(command_age, 200) / 30,
    ]
    out = np.asarray(values, np.float32)
    if out.shape != (len(FEATURE_NAMES),) or not np.isfinite(out).all():
        raise ValueError("invalid human-contact feature vector")
    return out


class HumanDolphinPolicy:
    """Present/past-only contact policy with a four-frame executable queue."""
    def __init__(self, weights: str | Path, port: int, opponent_port: int,
                 device="cpu", threads=1):
        if device != "cpu":
            raise ValueError("published human-contact release is CPU-only")
        torch.set_num_threads(int(threads))
        self.weights = Path(weights)
        # Buffer loading is safe on Windows checkouts whose parent has non-ASCII characters.
        self.model = torch.jit.load(io.BytesIO(self.weights.read_bytes()), map_location="cpu").eval()
        self.port, self.opponent_port = int(port), int(opponent_port)
        self.queue = deque()
        self.previous = _neutral()
        self.command_age = 0
        self.last_frame = None
        self.counts = Counter()
        self.metadata = {"schema": "fox-contact-human-dolphin-adapter-v1", "device": "cpu",
                         "input_features": len(FEATURE_NAMES), "macro_horizon": 4}

    def _emit(self, ctrl):
        same = ctrl == self.previous
        self.command_age = self.command_age + 1 if same else 0
        self.previous = ctrl
        return ctrl

    @torch.inference_mode()
    def act(self, gs):
        frame = int(getattr(gs, "frame", -1))
        if self.last_frame is not None and frame < self.last_frame:
            self.queue.clear(); self.previous = _neutral(); self.command_age = 0
            self.counts["resets"] += 1
        self.last_frame = frame
        if frame < 0 or self.port not in gs.players or self.opponent_port not in gs.players:
            self.counts["missing"] += 1
            return None
        if self.queue:
            self.counts["queued"] += 1
            return self._emit(self.queue.popleft())
        me, op = gs.players[self.port], gs.players[self.opponent_port]
        mx, my = _player_values(me)["x"], _player_values(me)["y"]
        ox, oy = _player_values(op)["x"], _player_values(op)["y"]
        distance = math.hypot(ox - mx, oy - my)
        if distance > 45:
            index = MACROS.index("WAIT")
            self.counts["range_gate_wait"] += 1
        else:
            x = torch.from_numpy(feature_vector(me, op, self.previous, self.command_age)).unsqueeze(0)
            macro_logits, _ = self.model(x)
            index = int(macro_logits.argmax(1).item())
            self.counts["model_decisions"] += 1
        name = MACROS[index]
        self.counts[name] += 1
        sequence = [_packed(row) for row in decode_macro(index, ox >= mx)]
        self.queue.extend(sequence[1:])
        return self._emit(sequence[0])

    def telemetry(self):
        return {"schema": "fox-contact-human-dolphin-metrics-v1",
                "counts": dict(self.counts), "last_frame": self.last_frame,
                "queued_frames": len(self.queue), "command_age": self.command_age}


def make_policy(*, selector=None, weights=None, port, opponent_port,
                device="cpu", threads=1, **_):
    return HumanDolphinPolicy(weights or selector, port, opponent_port, device, threads)

