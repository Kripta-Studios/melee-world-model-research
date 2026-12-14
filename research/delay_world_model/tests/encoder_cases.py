"""Synthetic stages and controllers independent of physical states."""
from pathlib import Path
import json
import os
import numpy as np
import torch
from dwm.data.windows import ArrayBlock

VARIANTS=("inv","noinv","invperm","sig","rec","rnd128","inv64","rnd64","sup64","inv_k4")


def recipe(alias="inv"):
    from dwm.train.recipes import read
    cfg=read(Path(os.environ["DWM"])/"configs"/("enc_"+alias+".json"))
    # The conformance tests keep the architecture, gradients, losses and sampling.
    # Only the test fixture has fewer examples and runs entirely on CPU.
    cfg["optimization"]["batch"]=8
    cfg["device"]="cpu"
    cfg["precision"]="fp32"
    return cfg


def synthetic(n=512):
    rng=np.random.default_rng(42)
    normalization=dict(train_index_sha="synthetic",stats=dict(mu=[0.]*12,sd=[1.]*12,dsd=[1.]*12),
                       vocab=dict(actions=list(range(11,21)),sticks=[12960,13121],csticks=[12960]))
    games=[]
    for _ in range(4):
        x=np.zeros((n,2,61),np.float32)
        x[:,:,:12]=rng.standard_normal((n,2,12))
        x[:,:,12]=rng.integers(11,21,size=(n,2))
        x[:,:,13]=rng.choice([-1,1],(n,2))
        x[:,:,14]=rng.integers(2,size=(n,2))
        x[:,:,15]=rng.integers(3,size=(n,2))
        x[:,:,16]=4
        x[:,:,17]=rng.integers(3,size=(n,2))
        x[:,:,18:26]=rng.integers(2,size=(n,2,8))
        x[:,:,26]=rng.integers(2,size=(n,2))
        x[:,:,30:32]=rng.integers(141,size=(n,2,2))
        x[:,:,32]=rng.integers(2,size=(n,2))
        x[:,:,33:40]=np.array([1.,0.,4.,.1,.2,.3,.4],dtype=np.float32)
        games.append(x)
    return ArrayBlock(games),normalization


def setup(name="inv", n=8):
    from dwm.models.encoders import EncoderObjective
    from dwm.train.encoder_data import Training
    cfg=recipe(name)
    cfg["optimization"]["batch"]=n
    torch.manual_seed(0)
    torch.set_num_threads(1)
    blk,norm=synthetic()
    model=EncoderObjective(cfg,norm)
    batch,shift=Training(blk,cfg,0).next("cpu")
    return model,batch,shift
