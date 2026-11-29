"""Learn only which conversion to use after the frozen teacher opens an attack."""
from __future__ import annotations
import argparse, hashlib, json, random, time
from pathlib import Path
import numpy as np, torch
from torch import nn
import torch.nn.functional as F
from .train import ATTACK_KEYS, FEATURES

CLASSES=("UAIR","USMASH","GRAB","NAIR_SHORT","NAIR_AIR")
class Net(nn.Module):
 def __init__(self):
  super().__init__();self.register_buffer("mean",torch.zeros(len(FEATURES)));self.register_buffer("scale",torch.ones(len(FEATURES)));self.fc1=nn.Linear(len(FEATURES),64);self.fc2=nn.Linear(64,64);self.head=nn.Linear(64,len(CLASSES))
 def forward(self,x):return self.head(torch.tanh(self.fc2(torch.tanh(self.fc1((x-self.mean)/self.scale)))))
def subset(x,y):
 keep=np.isin(y,ATTACK_KEYS);mapped=np.empty(keep.sum(),np.int64)
 for i,k in enumerate(ATTACK_KEYS):mapped[y[keep]==k]=i
 return x[keep].astype(np.float32),mapped
def eval_at(m,x,y,t):
 with torch.inference_mode():q=m(torch.from_numpy(x)).softmax(1).numpy()
 p=q.argmax(1);c=q.max(1);emit=c>=t
 return {"n":len(y),"threshold":float(t),"coverage":float(emit.mean()),"emitted":int(emit.sum()),"exact_precision":float((p[emit]==y[emit]).mean()) if emit.any() else 0.,"overall_accuracy":float((p==y).mean()),"abstained":int((~emit).sum())}
def main():
 p=argparse.ArgumentParser();p.add_argument("samples",type=Path);p.add_argument("out",type=Path);p.add_argument("--epochs",type=int,default=20);p.add_argument("--seed",type=int,default=20261130);a=p.parse_args();random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed);torch.set_num_threads(4)
 d=dict(np.load(a.samples));x,y=subset(d["train_x"],d["train_y"]);vx,vy=subset(d["val_x"],d["val_y"]);m=Net();m.mean.copy_(torch.from_numpy(x.mean(0)));m.scale.copy_(torch.from_numpy(x.std(0).clip(1e-3)));o=torch.optim.AdamW(m.parameters(),2e-3,weight_decay=1e-3);g=torch.Generator().manual_seed(a.seed);loader=torch.utils.data.DataLoader(torch.utils.data.TensorDataset(torch.from_numpy(x),torch.from_numpy(y)),2048,shuffle=True,generator=g);log=[];start=time.time()
 for e in range(1,a.epochs+1):
  total=0.
  for bx,by in loader:z=m(bx);loss=F.cross_entropy(z,by);o.zero_grad(set_to_none=True);loss.backward();o.step();total+=loss.detach().item()*len(bx)
  log.append({"epoch":e,"loss":total/len(x)})
 cand=[eval_at(m,vx,vy,float(t)) for t in np.arange(.2,.951,.01)];feasible=[r for r in cand if r["exact_precision"]>=.85 and r["emitted"]>=100];chosen=max(feasible,key=lambda r:r["coverage"]) if feasible else max(cand,key=lambda r:r["exact_precision"]);t=chosen["threshold"];a.out.mkdir(parents=True,exist_ok=True);np.savez_compressed(a.out/"conditional_residual.npz",**{k:v.numpy() for k,v in m.state_dict().items()},threshold=np.array(t,np.float32));sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();res={"schema":"fox-contact-human-conditional-conversion-v1","contains_test":False,"teacher_sha256":"125c7e7e53f3cf626fe67c71c8bf5d8245b14c577cb839b664b85352d19290d9","source_sha256":sha(a.samples),"seed":a.seed,"classes":CLASSES,"train_attack_states":len(x),"validation_attack_states":len(vx),"chosen":chosen,"train":eval_at(m,x,y,t),"validation":eval_at(m,vx,vy,t),"selection":"max coverage with >=85% exact precision and >=100 emissions","elapsed_seconds":time.time()-start,"log":log,"validation_is_test":False};(a.out/"result.json").write_text(json.dumps(res,indent=2)+"\n");print(json.dumps(res,indent=2))
if __name__=="__main__":main()
