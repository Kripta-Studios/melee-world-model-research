"""Convert engine rows once to NC33 controls, preserving the original raw input."""
from __future__ import annotations
from numbers import Integral
import numpy as np

from dwm.data.faynt_inputs import MASKS


def _integer(row,key,lo,hi):
    value = row[key]
    if (not isinstance(value,Integral) or isinstance(value,(bool,np.bool_)) or
            not lo<=int(value)<=hi):
        raise ValueError(f"{key} outside engine domain")
    return int(value)


def decode_raw(row):
    """Eight *physical* bits, four processed stick axes, two physical triggers."""
    from melee_llm.sim.slippi import processed_stick
    buttons = _integer(row,"buttons",0,65535)
    x,y,a,b = (_integer(row,k,-80,80) for k in ("main_x","main_y","c_x","c_y"))
    axes = processed_stick(x,y)+processed_stick(a,b)
    trig = [_integer(row,k,0,255) for k in ("l","r")]
    result = np.empty(14,dtype=np.float32)
    result[:8] = [bool(buttons&mask) for mask in MASKS]
    result[8:12] = np.rint(np.asarray(axes,np.float32)*80.)
    result[12:] = np.minimum(trig,140)
    return result


class PhysicalCodec:
    """Independent instance of the real press path. Never mutate the live pad."""
    def __init__(self,port):
        from melee_llm.sim.controller import SimController
        self.port = port
        self.factory = SimController
        self.clipped_triggers = 0

    def raw(self,chosen13):
        from farm.faynt import press
        c = np.asarray(chosen13)
        if c.shape!=(13,) or not np.isfinite(c).all():
            raise ValueError("invalid Faynt proposal")
        ctrl = self.factory(self.port,fix_analog_inputs=True)
        press(ctrl,c)
        row = {}
        ctrl.raw_input(row)
        self.clipped_triggers += int(row["l"]>140)+int(row["r"]>140)
        return row

    def __call__(self,chosen13):
        return decode_raw(self.raw(chosen13))
