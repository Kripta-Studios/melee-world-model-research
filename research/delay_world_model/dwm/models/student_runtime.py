"""Direct student features at logical frame F. The farm owns the action queue."""
from __future__ import annotations
from types import SimpleNamespace
import numpy as np
import torch

from dwm.data.faynt_inputs import to_tensors
from dwm.data.history import History, policy_fields
from dwm.data.raw_control import PhysicalCodec


class Runtime:
    """Scope hooks to one *eager* native step, carrying recurrent memory per seat."""
    def __init__(self,student):
        self.student = student.eval()
        self.device = next(student.parameters()).device
        self.memory = None

    @torch.inference_mode()
    def apply(self,step,games,reset,extra,**kwargs):
        batch = to_tensors(extra,self.device)
        resets = torch.as_tensor(np.asarray(reset,dtype=bool).copy(),device=self.device)
        with self.student.adapted(batch,resets,previous=self.memory) as h:
            actions = step(games,reset,**kwargs)
        self.memory = h
        return actions


class DirectRuntime(Runtime):
    def __init__(self,student,seats,delay,*,adapter=None):
        super().__init__(student)
        if student.variant not in {"CM","CQ-pad","CQ-full","CQ-full-rec"}:
            raise ValueError("a direct D-conditioned student is required")
        if type(delay) is not int or not 0<=delay<=18:
            raise ValueError("invalid actuation delay")
        n = len(seats)
        self.seats = tuple(seats)
        self.D = np.full(n,delay,np.int64)
        self.history = History(n,adapter=adapter) if "win61" in student.extra.fields else None
        self.queue = self.codecs = self.queue_mask = None
        if "own_queue" in student.extra.fields:
            self.queue = np.zeros((n,delay,14),np.float32)
            self.queue_mask = np.ones((n,delay),bool)
            self.codecs = [PhysicalCodec(p) for _,p in seats] if delay else []

    def observation(self,states,reset):
        if self.queue is None:
            return dict(D=self.D.copy())
        self.queue[reset] = 0.
        h = self.history
        if h is None:
            from dwm.data.windows import _visible
            return dict(D=self.D.copy(),own_queue=_visible(self.queue,self.queue_mask),
                        queue_mask=self.queue_mask.copy())
        for i,(lane,port) in enumerate(self.seats):
            if lane in states:
                h.observe(i,states[lane],port,fresh=reset[i])
        return policy_fields(SimpleNamespace(D=self.D,stage=h.stage,history_mask=h.history_mask,
                                            hist_rows=h.hist_rows,hist_items=h.hist_items,
                                            own_queue14=self.queue,queue_mask=self.queue_mask))

    def insert(self,states,chosen):
        if not self.codecs:
            return
        for i,(lane,_) in enumerate(self.seats):
            if lane in states:
                self.queue[i,:-1] = self.queue[i,1:]
                self.queue[i,-1] = self.codecs[i](chosen[i])

    @property
    def clipped_triggers(self):
        return sum(c.clipped_triggers for c in self.codecs or ())
