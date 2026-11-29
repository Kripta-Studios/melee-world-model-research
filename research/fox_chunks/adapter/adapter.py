"""Portable causal deployment state machine for the matched Fox policies.

The model wrapper deliberately accepts an already-causal hidden state. Dolphin
integration may obtain it from the stock meleebot Actor; this module owns the
auditable planning/commitment rule and physical-controller decoding.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import sys
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
TRAIN = HERE.parent / "train"
if str(TRAIN) not in sys.path: sys.path.insert(0, str(TRAIN))
from model import load_checkpoint  # noqa: E402
from meleebot import features as fe  # noqa: E402
from meleebot.model import HEADS  # noqa: E402

LEDGE_ACTIONS = frozenset((252, 253))


def _player(frame, side):
    return frame[side]


def causal_events(previous, current):
    """Events computed exclusively from observations received at or before now."""
    if previous is None: return ("initial",)
    events = []
    for side in ("me", "opp"):
        old, new = _player(previous, side), _player(current, side)
        if int(old["stocks"]) != int(new["stocks"]): events.append(f"{side}:stock_change")
        if float(old["hitstun"]) <= 0 < float(new["hitstun"]): events.append(f"{side}:hitstun_onset")
        if int(old["airborne"]) != int(new["airborne"]): events.append(f"{side}:airborne_transition")
        if int(new["action"]) in LEDGE_ACTIONS and int(old["action"]) not in LEDGE_ACTIONS:
            events.append(f"{side}:ledge_capture")
        if int(old["action"]) != int(new["action"]) and float(new["state_age"]) <= 1:
            events.append(f"{side}:action_state_discontinuity")
    return tuple(events)


def planned_length(frame):
    unstable = any(float(frame[s]["hitstun"]) > 0 or bool(frame[s]["airborne"]) or
                   int(frame[s]["action"]) in LEDGE_ACTIONS for s in ("me", "opp"))
    return 4 if unstable else 8


def decode(choice, centers):
    """Decode four class ids to the full physical Dolphin controller ABI."""
    shoulder, cstick, stick, buttons = map(int, choice)
    sx, sy = centers[stick] / 80.0
    cx, cy = fe.CSTICK_DIRS[cstick - 1] if cstick else (0.0, 0.0)
    names = ("BUTTON_A", "BUTTON_B", "BUTTON_Z", "BUTTON_X", "BUTTON_L")
    held = [name for i, name in enumerate(names) if buttons >> i & 1]
    analog_l = 1.0 if "BUTTON_L" in held else float(fe.SHOULDER_LEVELS[shoulder] / 140.0)
    return {"main_stick": (float(.5 + sx / 2), float(.5 + sy / 2)),
            "c_stick": (float(.5 + cx / 2), float(.5 + cy / 2)),
            "left_shoulder": analog_l, "right_shoulder": 0.0, "buttons": held}


@dataclass
class CausalChunkController:
    arm: str
    previous: object | None = None
    plan: np.ndarray | None = None
    cursor: int = 0
    limit: int = 0
    replans: int = 0
    interruptions: int = 0
    completed_lengths: list[int] = field(default_factory=list)
    event_counts: dict[str, int] = field(default_factory=dict)

    def act(self, frame, make_plan):
        events = causal_events(self.previous, frame)
        causal = tuple(e for e in events if e != "initial")
        for event in causal: self.event_counts[event] = self.event_counts.get(event, 0) + 1
        need = self.plan is None or self.arm == "next_control" or self.cursor >= self.limit or bool(causal)
        if need:
            if self.plan is not None and self.arm == "chunk_4_8":
                self.completed_lengths.append(self.cursor)
                if causal and self.cursor < self.limit: self.interruptions += 1
            proposal = np.asarray(make_plan(), dtype=np.int64)
            if proposal.shape != (8, 4): raise ValueError(f"expected (8,4) plan, got {proposal.shape}")
            self.plan, self.cursor, self.limit = proposal, 0, (1 if self.arm == "next_control" else planned_length(frame))
            self.replans += 1
        choice = self.plan[self.cursor].copy(); self.cursor += 1; self.previous = frame.copy()
        return choice, {"events": list(causal), "plan_index": self.cursor - 1, "plan_limit": self.limit,
                        "replanned": need}


class PolicyAdapter:
    """Checkpoint loader used by both simulator and Dolphin wrappers."""
    def __init__(self, checkpoint, arm, device="cpu"):
        self.model, self.metadata = load_checkpoint(checkpoint, device)
        if self.metadata["arm"] != arm: raise ValueError("arm/checkpoint mismatch")
        self.arm, self.device = arm, device
        self.controller = CausalChunkController(arm)
        self.centers = self.model.stick_centers.detach().cpu().numpy()

    @torch.inference_mode()
    def plan_from_hidden(self, hidden):
        plan, confidence = self.model.greedy_plan_from_hidden(hidden.to(self.device))
        return plan[0].detach().cpu().numpy(), confidence[0].detach().cpu().numpy()

    def act_from_hidden(self, frame, hidden):
        confidence = None
        def proposal():
            nonlocal confidence
            plan, confidence = self.plan_from_hidden(hidden)
            return plan
        choice, audit = self.controller.act(frame, proposal)
        audit["confidence"] = None if confidence is None else confidence.tolist()
        return decode(choice, self.centers), choice, audit

