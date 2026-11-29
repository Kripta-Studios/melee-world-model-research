"""Deterministic CPU training for the independently initialized student."""
from __future__ import annotations
import argparse, hashlib, json, random, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from research.fox_contact.student.model import ACTIONS, FEATURE_NAMES, SEGMENTS, StudentNet

def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()

def evaluate(model,x,y,s,source):
    model.eval(); pa=[]; ps=[]
    with torch.inference_mode():
        for i in range(0,len(x),32768):
            a,b=model(torch.from_numpy(x[i:i+32768])); pa.append(a.argmax(1).numpy()); ps.append(b.argmax(1).numpy())
    pa,ps=np.concatenate(pa),np.concatenate(ps)
    out={"samples":len(x),"action_accuracy":float((pa==y).mean()),"segment_accuracy":float((ps==s).mean())}
    out["by_segment"]={n:{"n":int((s==i).sum()),"action_accuracy":float((pa[s==i]==y[s==i]).mean())}
      for i,n in enumerate(SEGMENTS) if (s==i).any()}
    out["by_source"]={str(n):{"n":int((source==n).sum()),"action_accuracy":float((pa[source==n]==y[source==n]).mean())}
      for n in np.unique(source)}
    out["predicted_actions"]=dict(zip(ACTIONS,np.bincount(pa,minlength=len(ACTIONS)).tolist()))
    return out

def main():
    p=argparse.ArgumentParser(); p.add_argument("samples",type=Path); p.add_argument("out",type=Path)
    p.add_argument("--epochs",type=int,default=16); p.add_argument("--batch",type=int,default=2048)
    p.add_argument("--lr",type=float,default=2e-3); p.add_argument("--seed",type=int,default=20261129)
    a=p.parse_args(); random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    torch.set_num_threads(max(1,min(4,torch.get_num_threads()))); torch.use_deterministic_algorithms(True)
    d=dict(np.load(a.samples)); x,y,s=d["train_x"],d["train_action"],d["train_segment"]
    m=StudentNet(); m.mean.copy_(torch.from_numpy(x.mean(0))); m.scale.copy_(torch.from_numpy(x.std(0).clip(1e-3)))
    aw=torch.tensor(len(y)/(len(ACTIONS)*np.bincount(y,minlength=len(ACTIONS)).clip(1)),dtype=torch.float32)
    sw=torch.tensor(len(s)/(len(SEGMENTS)*np.bincount(s,minlength=len(SEGMENTS)).clip(1)),dtype=torch.float32)
    opt=torch.optim.AdamW(m.parameters(),lr=a.lr,weight_decay=1e-4)
    gen=torch.Generator().manual_seed(a.seed)
    loader=torch.utils.data.DataLoader(torch.utils.data.TensorDataset(torch.from_numpy(x),torch.from_numpy(y),torch.from_numpy(s)),
      batch_size=a.batch,shuffle=True,generator=gen,num_workers=0)
    a.out.mkdir(parents=True,exist_ok=True); log=[]; t=time.time()
    for epoch in range(1,a.epochs+1):
        m.train(); total=0.
        for bx,by,bs in loader:
            la,ls=m(bx); loss=F.cross_entropy(la,by,weight=aw)+.2*F.cross_entropy(ls,bs,weight=sw)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); total+=float(loss)*len(bx)
        rec={"epoch":epoch,"loss":total/len(x)}; log.append(rec); print(json.dumps(rec),flush=True)
    val=evaluate(m,d["val_x"],d["val_action"],d["val_segment"],d["val_source"])
    train=evaluate(m,x,y,s,d["train_source"]); m.eval()
    ck={"schema":"fox-contact-student-v1","state_dict":m.state_dict(),"features":FEATURE_NAMES,
        "actions":ACTIONS,"segments":SEGMENTS,"hidden":48,"seed":a.seed,"random_initialization":True}
    torch.save(ck,a.out/"student_policy.pt"); traced=torch.jit.trace(m,torch.zeros(1,len(FEATURE_NAMES)))
    torch.jit.save(traced,a.out/"student_policy.ts")
    state=m.state_dict()
    np.savez_compressed(a.out/"student_policy.npz", **{k:v.detach().numpy() for k,v in state.items()})
    result={"schema":"fox-contact-student-train-result-v1","contains_test":False,"random_initialization":True,
      "teacher_parameters_reused":False,"device":"cpu","threads":torch.get_num_threads(),"parameters":sum(q.numel() for q in m.parameters()),
      "seed":a.seed,"epochs":a.epochs,"samples_sha256":sha(a.samples),"elapsed_seconds":time.time()-t,
      "train":train,"validation":val,"validation_status":"development validation, not independent test","log":log}
    (a.out/"result.json").write_text(json.dumps(result,indent=2)+"\n")
    (a.out/"abi.json").write_text(json.dumps({"schema":"fox-contact-student-abi-v1","torchscript":"student_policy.ts",
      "features":FEATURE_NAMES,"actions":ACTIONS,"segments":SEGMENTS,"adapter":"dolphin_adapter.py:StudentDolphinPolicy",
      "numpy_weights":"student_policy.npz","numpy_runtime":"preferred portable CPU/Dolphin path; no torch dependency",
      "controller_contract":"act(GameState)->melee-llm physical controller dictionary or None"},indent=2)+"\n")
    print(json.dumps(result,indent=2))
if __name__=="__main__": main()
