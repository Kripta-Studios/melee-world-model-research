"""Train an attack-choice residual against frozen Duelist teacher labels."""
from __future__ import annotations
import argparse, hashlib, json, random, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from research.fox_contact.student.winner import KEYS

FEATURES=("mx","my","ox","oy","dx","dy","gap","me_action","opp_action","me_frame","opp_frame",
 "me_ground","opp_ground","me_facing_toward","opp_facing_toward","me_off","opp_off","me_pct","opp_pct",
 "me_shield","opp_shield","me_vx","opp_vx","me_hitstun","opp_hitstun","opp_invuln")

ATTACK_KEYS = (9, 10, 11, 12, 13)  # uair, usmash, grab, short-hop nair, aerial nair
CLASSES = ("ABSTAIN", "UAIR", "USMASH", "GRAB", "NAIR_SHORT", "NAIR_AIR")


class Net(nn.Module):
    def __init__(self):
        super().__init__(); self.register_buffer("mean", torch.zeros(len(FEATURES))); self.register_buffer("scale", torch.ones(len(FEATURES)))
        self.fc1=nn.Linear(len(FEATURES),64); self.fc2=nn.Linear(64,64); self.head=nn.Linear(64,len(CLASSES))
    def forward(self,x): return self.head(torch.tanh(self.fc2(torch.tanh(self.fc1((x-self.mean)/self.scale)))))


def labels(y):
    out=np.zeros(len(y),np.int64)
    for i,k in enumerate(ATTACK_KEYS,1): out[y==k]=i
    return out


def evaluate(model,x,y,threshold):
    with torch.inference_mode(): prob=model(torch.from_numpy(x)).softmax(1).numpy()
    pred=prob.argmax(1); conf=prob.max(1); emit=(pred>0)&(conf>=threshold); truth=y>0
    exact=(pred[emit]==y[emit]).mean() if emit.any() else 0.; opp=(truth[emit]).mean() if emit.any() else 0.
    return {"n":len(y),"teacher_attack_rate":float(truth.mean()),"threshold":float(threshold),
            "coverage":float(emit.mean()),"emitted":int(emit.sum()),"attack_opportunity_precision":float(opp),
            "exact_attack_precision":float(exact),"attack_recall":float((emit&truth).sum()/max(1,truth.sum())),
            "abstained":int((~emit).sum())}


def main():
    p=argparse.ArgumentParser();p.add_argument("samples",type=Path);p.add_argument("out",type=Path);p.add_argument("--epochs",type=int,default=8);p.add_argument("--seed",type=int,default=20261129);a=p.parse_args()
    random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed);torch.set_num_threads(4)
    d=dict(np.load(a.samples));x=d["train_x"].astype(np.float32);y=labels(d["train_y"]);vx=d["val_x"].astype(np.float32);vy=labels(d["val_y"])
    m=Net();m.mean.copy_(torch.from_numpy(x.mean(0)));m.scale.copy_(torch.from_numpy(x.std(0).clip(1e-3)))
    opt=torch.optim.AdamW(m.parameters(),2e-3,weight_decay=1e-3);g=torch.Generator().manual_seed(a.seed)
    loader=torch.utils.data.DataLoader(torch.utils.data.TensorDataset(torch.from_numpy(x),torch.from_numpy(y)),8192,shuffle=True,generator=g,num_workers=0)
    log=[];t=time.time()
    for epoch in range(1,a.epochs+1):
        total=0.
        for bx,by in loader:
            z=m(bx);loss=F.cross_entropy(z,by);opt.zero_grad(set_to_none=True);loss.backward();opt.step();total+=loss.detach().item()*len(bx)
        log.append({"epoch":epoch,"loss":total/len(x)});print(json.dumps(log[-1]),flush=True)
    # Predeclared operational preference: highest coverage with >=85% exact teacher precision.
    candidates=[]
    for threshold in np.arange(.50,.951,.01): candidates.append(evaluate(m,vx,vy,float(threshold)))
    feasible=[r for r in candidates if r["exact_attack_precision"]>=.85 and r["emitted"]>=50]
    chosen=max(feasible,key=lambda r:r["coverage"]) if feasible else max(candidates,key=lambda r:r["exact_attack_precision"])
    threshold=chosen["threshold"];a.out.mkdir(parents=True,exist_ok=True)
    state=m.state_dict();np.savez_compressed(a.out/"attack_residual.npz",**{k:v.numpy() for k,v in state.items()},threshold=np.array(threshold,np.float32))
    sha=lambda q:hashlib.sha256(q.read_bytes()).hexdigest()
    result={"schema":"fox-contact-human-attack-residual-v1","contains_test":False,"teacher_sha256":"125c7e7e53f3cf626fe67c71c8bf5d8245b14c577cb839b664b85352d19290d9",
            "source_samples_sha256":sha(a.samples),"seed":a.seed,"epochs":a.epochs,"parameters":sum(q.numel() for q in m.parameters()),"classes":CLASSES,
            "training_target":"frozen Duelist attack decision on authorised human-replay train states plus existing counterfactual grid",
            "selection":"maximum validation coverage subject to >=0.85 exact attack precision and >=50 emissions; fallback max precision","chosen":chosen,
            "train":evaluate(m,x,y,threshold),"validation":evaluate(m,vx,vy,threshold),"validation_is_test":False,"elapsed_seconds":time.time()-t,"log":log,
            "window_diagnosis":"v1 multiclass balancing elevated SHIELD; residual removes defense/navigation classes and can only alter a frozen teacher attack with thresholded abstention"}
    result["loss_weighting"]="unweighted to prioritize calibrated precision and abstention over rare-class recall"
    (a.out/"result.json").write_text(json.dumps(result,indent=2)+"\n");
    abi={"schema":"fox-contact-human-attack-residual-abi-v1","input":{"dtype":"float32","shape":[26],"features":FEATURES},"classes":CLASSES,
         "output":"numpy logits; softmax; emit attack iff argmax != ABSTAIN and confidence >= stored threshold","abstention":"retain frozen Duelist decision unchanged","weights":"attack_residual.npz"}
    (a.out/"abi.json").write_text(json.dumps(abi,indent=2)+"\n");print(json.dumps(result,indent=2))
if __name__=="__main__":main()

