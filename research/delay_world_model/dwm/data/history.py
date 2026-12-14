"""Causal windows shared by the direct policy and the world model in SIM."""
from __future__ import annotations
import numpy as np
from dwm.data import windows
from dwm.data.leak import e1_module


def projectiles(observations):
    """Match A6 cache order in the seat's own perspective."""
    rows = np.zeros((4,7),np.float32)
    owned = sorted((x for x in observations if x.owner in (0,1)),key=lambda x:x.spawn_id)
    for k,obj in enumerate(owned[:4]):
        rows[k] = (1,obj.owner,obj.type,obj.x,obj.y,obj.vx,obj.vy)
    return rows


def policy_fields(ctx):
    """Route only the six authorised fields. Never expose the routing record."""
    d = np.asarray(ctx.D,dtype=np.int64)
    s = np.asarray(ctx.stage,dtype=np.int64)
    hist = np.asarray(ctx.history_mask)
    valid = np.asarray(ctx.queue_mask)
    queue = np.asarray(ctx.own_queue14,dtype=np.float32)
    if (d.ndim!=1 or valid.ndim!=2 or valid.shape[0]!=len(d) or valid.shape[1]>18
            or queue.shape!=(*valid.shape,14) or valid.dtype!=np.bool_ or s.shape!=d.shape
            or hist.dtype!=np.bool_ or hist.ndim!=2 or hist.shape[0]!=len(d)
            or hist.shape[1]<16 or np.any((d<0)|(d>valid.shape[1]))
            or not np.array_equal(valid,np.arange(valid.shape[1])[None,:]<d[:,None])):
        raise ValueError("invalid or non-left-aligned causal queue or history")
    mask = hist[:,-16:].copy()
    if not mask[:,-1].all() or np.any(mask[:,:-1]&~mask[:,1:]):
        raise ValueError("observations must be contiguous up to F")
    x = windows.to_nc61(ctx.hist_rows[:,-16:],ctx.hist_items[:,-16:])
    if x.shape!=(*mask.shape,2,61):
        raise ValueError("expected sixteen seat-oriented observations")
    x[~mask] = 0.
    return windows.model_inputs(dict(win61=x,history_mask=mask,stage=s.copy(),D=d.copy(),
                                      own_queue=windows._visible(queue,valid),queue_mask=valid.copy()))


class History:
    """Copy observations on arrival. Own feedback belongs in the native Game only."""
    def __init__(self,n,*,length=16,adapter=None):
        self.ad = adapter if adapter is not None else e1_module("adapter_faynt")
        self.hist_rows = np.zeros((n,length,2,33),np.float32)
        self.hist_items = np.zeros((n,length,4,7),np.float32)
        self.history_mask = np.zeros((n,length),bool)
        self.stage = np.zeros(n,np.int64)
        self.stages = {self.ad.STAGE_NAME_BY_EXTERNAL[key]:k for k,key in enumerate(windows.STAGES)}

    def observe(self,i,gs,port,*,fresh):
        ports = (port,3-port)
        stage = self.stages[gs.stage.name]
        if not fresh and (not self.history_mask[i,-1] or self.stage[i]!=stage):
            raise ValueError("missing initial observation or unexpected stage change")
        objects = self.ad.gamestate_items(gs,ports)
        row = self.ad.gamestate_to_row(gs,ports)
        if row.shape!=(2,33) or port not in (1,2):
            raise ValueError("invalid SIM observation")
        for field in (self.hist_rows,self.hist_items,self.history_mask):
            if fresh:
                field[i].fill(0)
            else:
                field[i,:-1] = field[i,1:]
        self.stage[i] = stage
        self.hist_rows[i,-1] = row
        self.hist_items[i,-1] = projectiles(objects)
        self.history_mask[i,-1] = True
        return objects
