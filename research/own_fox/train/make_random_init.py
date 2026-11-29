"""Create an upstream-compatible random init with train-only statistics."""
from __future__ import annotations
import argparse, hashlib, json
from dataclasses import asdict
from pathlib import Path
import numpy as np
import torch
from meleebot import features as fe
from meleebot.model import Config, Policy, save
from meleebot.schema import FRAME

def digest(model):
    h = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        a = value.detach().cpu().contiguous().numpy()
        h.update(name.encode()); h.update(str(a.dtype).encode())
        h.update(np.asarray(a.shape, np.int64).tobytes()); h.update(a.tobytes())
    return h.hexdigest()

def main():
    p=argparse.ArgumentParser(); p.add_argument("data_dir"); p.add_argument("out")
    p.add_argument("--seed",type=int,default=0); p.add_argument("--layers",type=int,default=4)
    p.add_argument("--width",type=int,default=128); p.add_argument("--context",type=int,default=256)
    p.add_argument("--samples",type=int,default=200_000); a=p.parse_args()
    root=Path(a.data_dir); meta=json.loads((root/"meta.json").read_text(encoding="utf-8"))
    if meta.get("contains_test") is not False: raise SystemExit("dataset must declare contains_test=false")
    games=dict(np.load(root/"games.npz")); frames=np.memmap(root/"frames.bin",FRAME,"r")
    tr=np.flatnonzero(games["val"]==0); lengths=games["length"][tr].astype(np.int64); cum=np.cumsum(lengths)
    if not len(tr) or not (games["val"]==1).any(): raise SystemExit("need train and val")
    rng=np.random.default_rng(a.seed); picks=np.sort(rng.choice(int(cum[-1]),min(a.samples,int(cum[-1])),False))
    row=np.searchsorted(cum,picks,side="right"); prev=np.concatenate([[0],cum[:-1]])
    idx=games["offset"][tr[row]].astype(np.int64)+picks-prev[row]; sampled=np.asarray(frames[np.sort(idx)])
    features=meta.get("features","v1"); num,_=fe.assemble(fe.frame_parts(sampled,features),np.arange(len(sampled)),0)
    torch.manual_seed(a.seed); c=Config(layers=a.layers,width=a.width,heads=a.width//32,context=a.context,
                                        dropout=.1,pos="rope",features=features); model=Policy(c)
    model.num_mean.copy_(torch.from_numpy(num.mean(0)))
    model.num_std.copy_(torch.from_numpy(np.maximum(num.std(0),1e-3)))
    model.stick_centers.copy_(torch.from_numpy(fe.kmeans_stick(sampled["me_pad"],c.n_stick,seed=a.seed)))
    state_sha=digest(model); extra={"data_dir":str(root.resolve()),"step":0,"seed":a.seed,"random_init":True,
      "teacher_checkpoint":None,"external_weights":[],"normalization_split":"train","normalization_samples":len(sampled),
      "initial_state_sha256":state_sha,"ranks":{"UNKNOWN":1}}
    out=Path(a.out); out.parent.mkdir(parents=True,exist_ok=True); save(out,model,extra)
    rec={"schema":"own-fox-random-init-v1","checkpoint":str(out),"config":asdict(c),**extra}
    out.with_suffix(".json").write_text(json.dumps(rec,indent=2)+"\n",encoding="utf-8"); print(json.dumps(rec))
if __name__=="__main__": main()
