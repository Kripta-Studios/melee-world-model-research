from __future__ import annotations
import argparse,json,random,time
from pathlib import Path
import numpy as np, torch
from torch import nn
import torch.nn.functional as F
from research.fox_contact.student.winner import FEATURES,KEYS
class Net(nn.Module):
 def __init__(self):
  super().__init__(); self.register_buffer("mean",torch.zeros(len(FEATURES))); self.register_buffer("scale",torch.ones(len(FEATURES))); self.fc1=nn.Linear(len(FEATURES),64); self.fc2=nn.Linear(64,64); self.head=nn.Linear(64,len(KEYS))
 def forward(self,x): return self.head(torch.tanh(self.fc2(torch.tanh(self.fc1((x-self.mean)/self.scale)))))
def eval(m,x,y,src):
 with torch.inference_mode(): p=m(torch.from_numpy(x)).argmax(1).numpy()
 return {"n":len(x),"accuracy":float((p==y).mean()),"by_source":{str(s):{"n":int((src==s).sum()),"accuracy":float((p[src==s]==y[src==s]).mean())} for s in np.unique(src)}}
def main():
 p=argparse.ArgumentParser(); p.add_argument("samples",type=Path);p.add_argument("out",type=Path);p.add_argument("--epochs",type=int,default=10);p.add_argument("--seed",type=int,default=20261129);a=p.parse_args()
 random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed);torch.set_num_threads(4);d=dict(np.load(a.samples));x,y=d["train_x"],d["train_y"];m=Net();m.mean.copy_(torch.from_numpy(x.mean(0)));m.scale.copy_(torch.from_numpy(x.std(0).clip(1e-3))); freq=np.bincount(y,minlength=len(KEYS)).clip(1);w=torch.tensor(np.sqrt(len(y)/(len(KEYS)*freq)),dtype=torch.float32);o=torch.optim.AdamW(m.parameters(),2e-3);g=torch.Generator().manual_seed(a.seed);loader=torch.utils.data.DataLoader(torch.utils.data.TensorDataset(torch.from_numpy(x),torch.from_numpy(y)),2048,shuffle=True,generator=g);t=time.time()
 for e in range(a.epochs):
  for bx,by in loader: z=m(bx);loss=F.cross_entropy(z,by,weight=w);o.zero_grad();loss.backward();o.step()
  print(e+1,float(loss),flush=True)
 a.out.mkdir(parents=True,exist_ok=True); state=m.state_dict();np.savez_compressed(a.out/"winner_policy.npz",**{k:v.numpy() for k,v in state.items()});res={"schema":"fox-contact-winning-student-train-v1","contains_test":False,"teacher_sha256":"125c7e7e53f3cf626fe67c71c8bf5d8245b14c577cb839b664b85352d19290d9","random_initialization":True,"teacher_weights_reused":False,"parameters":sum(q.numel() for q in m.parameters()),"epochs":a.epochs,"elapsed_seconds":time.time()-t,"train":eval(m,x,y,d["train_source"]),"validation":eval(m,d["val_x"],d["val_y"],d["val_source"]),"validation_is_test":False};(a.out/"winner_result.json").write_text(json.dumps(res,indent=2)+"\n");print(json.dumps(res))
if __name__=="__main__":main()
