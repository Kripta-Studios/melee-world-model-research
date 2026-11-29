"""Public-state ABI and independent eight-macro repertoire for E2 v3.

No teacher weights, demonstrations, labels, or rival actions are consumed here.
"""
from __future__ import annotations
from enum import IntEnum
import numpy as np


class Macro(IntEnum):
    NOOP = 0
    JUMP_PULSE = 1
    DRIFT_INWARD = 2
    UP_B = 3
    LEDGE_EXIT = 4
    SHINE = 5
    BAIR = 6
    FINISHER = 7


FEATURE_NAMES = (
    "me_x", "me_y", "opp_x", "opp_y", "dx", "dy",
    "me_vx", "me_vy", "opp_vx", "opp_vy",
    "me_facing_toward", "opp_facing_toward", "me_ground", "opp_ground",
    "me_offstage", "opp_offstage", "me_jumps", "opp_jumps",
    "me_action_id", "opp_action_id", "me_action_frame", "stage_edge")

STAGE_EDGE = {31: 68.4, 32: 85.6}
BUTTON_A, BUTTON_B, BUTTON_X = 0x0100, 0x0200, 0x0400
HORIZON = {Macro.NOOP: 4, Macro.JUMP_PULSE: 4, Macro.DRIFT_INWARD: 8,
           Macro.UP_B: 12, Macro.LEDGE_EXIT: 8, Macro.SHINE: 5,
           Macro.BAIR: 8, Macro.FINISHER: 8}


def _edge(stage):
    return STAGE_EDGE.get(int(stage), 80.0)


def _vx(player):
    own = player["speed_ground_x_self"] if bool(player["on_ground"]) else player["speed_air_x_self"]
    return float(own) + float(player["speed_x_attack"])


def _vy(player):
    return float(player["speed_y_self"]) + float(player["speed_y_attack"])


def _toward(player, other):
    right = float(other["pos_x"]) >= float(player["pos_x"])
    return float(right == (float(player["facing"]) > 0))


def _offstage(player, edge):
    return float(abs(float(player["pos_x"])) > edge or float(player["pos_y"]) < -5)


def features_v3(slots, side, stage):
    """Return the preregistered float32[22] public observation."""
    me, opp = slots[side], slots[1-side]
    edge = _edge(stage)
    return np.asarray([
        float(me["pos_x"])/80, float(me["pos_y"])/50,
        float(opp["pos_x"])/80, float(opp["pos_y"])/50,
        (float(opp["pos_x"])-float(me["pos_x"]))/80,
        (float(opp["pos_y"])-float(me["pos_y"]))/50,
        _vx(me)/8, _vy(me)/8, _vx(opp)/8, _vy(opp)/8,
        _toward(me, opp), _toward(opp, me), float(bool(me["on_ground"])),
        float(bool(opp["on_ground"])), _offstage(me, edge), _offstage(opp, edge),
        float(me["jumps_left"])/2, float(opp["jumps_left"])/2,
        float(me["action_id"])/400, float(opp["action_id"])/400,
        float(me["action_frame"])/60, edge/100], dtype=np.float32)


class Executor:
    """Small stateful native-command executor with fixed macro horizons."""
    def __init__(self):
        self.macro = Macro.NOOP
        self.frame = HORIZON[self.macro]

    @property
    def ready(self):
        return self.frame >= HORIZON[self.macro]

    def start(self, macro):
        if self.ready:
            self.macro, self.frame = Macro(macro), 0

    def step(self, dtype, slots, side, stage):
        me, opp = slots[side], slots[1-side]
        row = np.zeros((), dtype=dtype)
        toward = 80 if float(opp["pos_x"]) >= float(me["pos_x"]) else -80
        inward = -80 if float(me["pos_x"]) > 0 else 80
        f, macro = self.frame, self.macro
        if macro == Macro.JUMP_PULSE and f < 2:
            row["buttons"] = BUTTON_X
        elif macro == Macro.DRIFT_INWARD:
            row["main_x"] = inward
            if f < 2 and int(me["jumps_left"]) > 0:
                row["buttons"] = BUTTON_X
        elif macro == Macro.UP_B:
            if f < 2: row["buttons"] = BUTTON_B
            row["main_y"] = 80
            row["main_x"] = inward
        elif macro == Macro.LEDGE_EXIT:
            row["main_x"] = inward
            if f < 2: row["buttons"] = BUTTON_X
        elif macro == Macro.SHINE:
            if f < 2: row["buttons"] = BUTTON_B
            row["main_y"] = -80
        elif macro == Macro.BAIR:
            row["main_x"] = -toward
            if f < 2: row["buttons"] = BUTTON_X
            if 2 <= f < 4: row["buttons"] = BUTTON_A
        elif macro == Macro.FINISHER:
            row["main_x"] = toward
            if f < 2: row["c_x"] = toward
        self.frame += 1
        return row
