"""Executable raw-Slippi GameState -> packed-controller contact policy."""
from __future__ import annotations

from collections import deque
import hashlib
from pathlib import Path
import sys
import time

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[2]
TRAIN=REPO/"sources"/"mateo19182__melee-llm"/"train"
SEARCH=REPO/"research"/"own_fox"/"search"
for p in (str(TRAIN),str(SEARCH),str(HERE)):
    if p not in sys.path: sys.path.insert(0,p)

from .features import choice_to_raw  # noqa: E402
from .policy import ContactSelector  # noqa: E402
from planner import joint_topk  # noqa: E402


def _sha256(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for b in iter(lambda:f.read(1<<20),b""):h.update(b)
    return h.hexdigest()


def _checkpoint(metadata):
    """Resolve a relocatable checkout and reject silent checkpoint drift."""
    declared=Path(metadata["base_checkpoint"])
    fallback=REPO/"research"/"own_fox"/"train"/"weights"/"step25300.pt"
    path=declared if declared.is_file() else fallback
    if not path.is_file():
        raise FileNotFoundError(f"base checkpoint absent at declared and repo-relative paths: {declared}, {fallback}")
    actual=_sha256(path);expected=metadata["base_checkpoint_sha256"]
    if actual!=expected:raise ValueError(f"base checkpoint hash mismatch: {actual} != {expected}")
    return path


def _stage_id(gs) -> int:
    return {"FOUNTAIN_OF_DREAMS":2,"POKEMON_STADIUM":3,"YOSHIS_STORY":8,
            "DREAMLAND":28,"BATTLEFIELD":31,"FINAL_DESTINATION":32}.get(getattr(gs.stage,"name",""),31)


def _edge(gs) -> float:
    try:
        import melee
        return float(melee.stages.EDGE_POSITION[gs.stage])
    except Exception:
        return 68.4


def _recovery(gs,port):
    p=gs.players[port]; inward=-1.0 if float(p.position.x)>0 else 1.0
    # Causal short Fire-Fox recovery. Jump once when available; otherwise B.
    jumps=int(getattr(p,"jumps_left",0)); buttons=["BUTTON_X"] if jumps>0 else ["BUTTON_B"]
    return {"main":(.5+.36*inward,.82),"c":(.5,.5),"l":0.,"r":0.,"buttons":buttons}


def _approach(gs,port,opp):
    dx=float(gs.players[opp].position.x-gs.players[port].position.x)
    x=.88 if dx>0 else .12
    return {"main":(x,.5),"c":(.5,.5),"l":0.,"r":0.,"buttons":[]}


class ContactDolphinPolicy:
    """Top-4 BC policy with causal contact reranking and safe outer fallbacks."""
    def __init__(self, selector: Path|str, port:int, opponent_port:int, device="cpu", threads=1):
        from meleebot.play import Policy as LivePolicy
        torch.set_num_threads(int(threads)); self.selector=ContactSelector(selector)
        checkpoint=_checkpoint(self.selector.metadata)
        self.live=LivePolicy(checkpoint,port,opponent_port,delay=0,rank="UNKNOWN",win=None,
                             temperature=1.,device=device,threads=threads,seed=0)
        self.port,self.opp,self.device=port,opponent_port,device; self.history=deque(maxlen=16)
        self.commit=[]; self.last_frame=None; self.last_audit={}; self.counters={"frames":0,"contact":0,"changes":0,"approach":0,"recovery":0,"missing_raw":0}
        self.metadata={**self.selector.metadata,"base_checkpoint_resolved":str(checkpoint),
                       "adapter":"ContactDolphinPolicy.v1","port":port,"opponent_port":opponent_port}

    @torch.inference_mode()
    def act(self,gs):
        live=self.live
        if self.last_frame is not None and gs.frame<self.last_frame:
            live.size,live.caches,live.n=0,None,0;self.history.clear();self.commit=[]
        self.last_frame=gs.frame;live.last_frame=gs.frame
        f=live.raw.frame(gs.frame,self.port,self.opp);live.raw.forget_before(gs.frame-2)
        if f is None or gs.frame<0:self.counters["missing_raw"]+=1;return None
        self.history.append(f.copy());live._push(f);self.counters["frames"]+=1
        if live.caches is None:live.caches,live.n=live.model.new_caches(),0
        hidden=live.model.trunk(live._batch(gs,last_only=True),torch.as_tensor([live.n],device=self.device),live.caches)[:,-1];live.n+=1
        me,op=gs.players[self.port],gs.players[self.opp];edge=_edge(gs);x=float(me.position.x);y=float(me.position.y)
        if abs(x)>edge+.5 or y<0:
            self.commit=[];self.counters["recovery"]+=1;return _recovery(gs,self.port)
        dist=float(np.hypot(float(op.position.x)-x,float(op.position.y)-y))
        if dist>30:
            self.commit=[];self.counters["approach"]+=1;return _approach(gs,self.port,self.opp)
        if self.commit:
            choice=self.commit.pop(0);return live.to_controller(choice)
        candidates=joint_topk(live.model,hidden[0],4)
        seq=[]
        for c in candidates:
            raw=choice_to_raw(c.choice,live.centers);seq.append([raw.copy() for _ in range(4)])
        t0=time.perf_counter_ns();idx,audit=self.selector.select(list(self.history),candidates,seq,_stage_id(gs))
        self.counters["contact"]+=1;self.counters["changes"]+=int(idx!=0);audit["latency_ns"]=time.perf_counter_ns()-t0;self.last_audit=audit
        choice=dict(candidates[idx].choice);self.commit=[choice.copy() for _ in range(3)]
        return live.to_controller(choice)


def make_policy(selector,port,opponent_port,device="cpu",threads=1):
    return ContactDolphinPolicy(selector,port,opponent_port,device,threads)
