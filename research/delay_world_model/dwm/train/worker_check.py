"""Bit-exact reference for the source and packaged CPU path. Synthetic data only."""
import os
from pathlib import Path
import numpy as np
from dwm.data import windows
from dwm.train import recipes,train_encoder
from dwm.train.encoder_data import Training
from dwm.registry.records import sha


def synthetic():
    class Block:
        real=True
        split="rpar_train"
        lengths=np.array([423,428,519,569],np.int64)
        starts=lengths.cumsum()-lengths
        stages=np.arange(4,dtype=np.int64)
        closed=False
    n=int(Block.lengths.sum())
    rng=np.random.default_rng(42)
    rows=rng.normal(size=(n,94)).astype(np.float32)
    x=rows[:,:66].reshape(n,2,33)
    x[...,12]=rng.integers(11,70,(n,2))
    x[...,13]=rng.choice([-1,1],(n,2))
    x[...,14]=rng.integers(2,size=(n,2))
    x[...,15:18]=rng.integers(3,size=(n,2,3))
    x[...,18:26]=rng.integers(2,size=(n,2,8))
    x[...,26:30]=rng.integers(-2,3,(n,2,4))*32
    x[...,30:32]=rng.integers(141,size=(n,2,2))
    x[...,32]=rng.integers(2,size=(n,2))
    rows[:,66:]=0
    rows[::2,66:73]=np.array([1,0,6,3,-7,7,-4])
    b=Block()
    b._packed=rows
    gather=(windows.ReplayBlock.gather if hasattr(windows,"ReplayBlock") else windows.gather)
    b.gather=gather.__get__(b)
    info=dict(vocab=dict(actions=list(range(11,70)),sticks=[12960,18112],csticks=[12960]),
              stats=dict(mu=[0.]*12,sd=[1.]*12,dsd=[1.]*12))
    return b,info


def signature():
    """Compare draws, initial/final weights, all metrics and all trunk gradient norms."""
    b,info=synthetic()
    out={}
    path=Path(os.environ["DWM"])/"configs/matrix_F1.json"
    for alias,entry in recipes.matrix(path).items():
        cfg=entry["cfg"]
        cfg["device"]="cpu"
        cfg["optimization"]["batch"]=8
        cfg["cpu_threads"]=1
        sampler=Training(b,cfg,0)
        engine=train_encoder.Engine(cfg,info,0)
        initial=train_encoder.weight_digest(engine.model)
        values,shift=sampler.next(engine.device)
        stats,norms=engine.advance(values,shift,profile=True)
        result=train_encoder.scalar(stats)
        end=train_encoder.weight_digest(engine.model)
        if engine.model.frozen!=(initial==end):
            raise ValueError("unexpected optimizer state change")
        out[alias]=sha(dict(sample=sampler.first_selection,shift=shift,
                            input=sha([v.cpu().tolist() for v in values]),initial=initial,end=end,
                            stats=result,norms=None if norms is None else norms.cpu().tolist()))
        del engine
    return out


if __name__=="__main__":
    import json
    print(json.dumps(signature(),sort_keys=True,allow_nan=False))
