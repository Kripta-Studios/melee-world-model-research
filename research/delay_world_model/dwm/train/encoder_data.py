"""Training and evaluation sampling for F1. Do not mix control RNG with model RNG."""
from pathlib import Path
import numpy as np
import torch

from dwm.contract import D_TRAIN, assert_d_allowed
from dwm.data import windows as w
from dwm.registry.records import sha


def check_config(cfg):
    c=cfg["sampling"]
    if cfg["schema"]!="dwm-f1-encoder/1" or cfg["source"]!="rpar_train" or cfg["validation"]!="val_a":
        raise ValueError("invalid F1 data configuration")
    if (cfg["data_device"]!="cpu" or c["margin"]!=120 or cfg["horizon"]["state"]!=1
            or cfg["horizon"]["events"]!=1 or cfg["horizon"]["inverse"]!=1
            or cfg["horizon"]["latent"] not in (1,4)):
        raise ValueError("invalid F1 causal support")
    if (not c["delays"] or len(c["probabilities"])!=len(c["delays"])
            or not np.isclose(sum(c["probabilities"]),1)
            or any(p<=0 for p in c["probabilities"])):
        raise ValueError("invalid delay mixture")
    for d in c["delays"]:
        assert_d_allowed(d,"F1")
        if d<4 or d not in D_TRAIN:
            raise ValueError("all F1 ablations require F+4 support")
    opt=cfg["optimization"]
    if (opt["optimizer"]!="AdamW" or opt["batch"]<2 or cfg["heads"]["conditioning"]!="zero"
            or cfg["encoder"]["train_embedding"]!=cfg["encoder"]["train"]
            or cfg["inverse"]["analog_triggers"] or cfg["heads"]["events"]!=4
            or not cfg["mask"]["exclude_simultaneous"]):
        raise ValueError("unapproved training protocol")


def arrays(blk,game,frame,port,delay):
    if (not np.isin(delay,D_TRAIN).all() or np.any(delay<4) or
            np.any(frame<135) or np.any(frame+delay+1 >= blk.lengths[game]-120)):
        raise ValueError("window outside F1 delay or margin")
    seq=frame[:,None]+np.arange(-15,5)
    x=w.perspective(blk.gather(game,seq),port)
    return x, np.ones(seq.shape,dtype=bool), blk.stages[game]


def tensors(values,device):
    return tuple(torch.from_numpy(np.ascontiguousarray(v)).to(device) for v in values)


class Training:
    def __init__(self,blk,cfg,seed):
        check_config(cfg)
        if blk.real and blk.split!="rpar_train":
            raise ValueError("evaluation data cannot supply a training batch")
        self.block,self.cfg=blk,cfg
        self.rng=np.random.default_rng(seed)
        self.control=np.random.default_rng(np.random.SeedSequence([seed,1]))
        self.first_selection=None

    def next(self,device):
        n=self.cfg["optimization"]["batch"]
        c=self.cfg["sampling"]
        # Uniform frames with common full support. Delay is sampled separately
        # and never provided to a predictor or a readout.
        sel=w.draw(self.block,self.rng,n,(4,),16,max(c["delays"]),margin=c["margin"])
        d=self.rng.choice(c["delays"],size=n,p=c["probabilities"])
        if self.first_selection is None:
            self.first_selection=sha([v.tolist() for v in (sel.game,sel.anchor,sel.port,d)])
        shift=int(self.control.integers(1,n)) if self.cfg["inverse"]["permuted"] else 0
        return tensors(arrays(self.block,sel.game,sel.anchor,sel.port,d),device),shift


class Validation:
    """Cache only the 16 allowed anchor windows per game on CPU."""
    def __init__(self,blk,cfg):
        check_config(cfg)
        if blk.real and blk.split!="val_a":
            raise ValueError("expected the validation development cohort")
        c=cfg["sampling"]
        idx=w.eval_anchors(blk,4,seed=c["eval_seed"],count=c["eval_anchors"])
        self.signature=sha(idx.tolist())
        rng=np.random.default_rng(c["eval_seed"])
        delays=rng.choice(c["delays"],size=len(idx),p=c["probabilities"])
        self.batches=[]
        half=c["eval_batch"]//2
        for start in range(0,len(idx),half):
            g,f=idx[start:start+half].T
            values=arrays(blk,np.repeat(g,2),np.repeat(f,2),np.tile(np.arange(2),len(g)),
                          np.repeat(delays[start:start+half],2))
            self.batches.append(values)
        self.count=len(idx)*2
        self.hist={str(d):int(2*(delays==d).sum()) for d in c["delays"]}

    def iterate(self,device):
        for batch in self.batches:
            yield tensors(batch,device)
