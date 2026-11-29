"""MPS continuation kept separate from the immutable step-1000 release."""
import argparse, hashlib, json, math, time
from pathlib import Path
import numpy as np
import torch
from meleebot import features as fe
from meleebot.model import HEADS, load, save
from meleebot.schema import FRAME
from meleebot.train import Windows, loss_fn, subset

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 p=argparse.ArgumentParser(); p.add_argument("data"); p.add_argument("init"); p.add_argument("out")
 p.add_argument("--steps",type=int,default=4300); p.add_argument("--batch",type=int,default=32)
 p.add_argument("--lr",type=float,default=1e-4); p.add_argument("--seed",type=int,default=1); p.add_argument("--workers",type=int,default=2)
 a=p.parse_args(); root=Path(a.data); meta=json.loads((root/"meta.json").read_text())
 if meta.get("contains_test") is not False or not torch.backends.mps.is_available(): raise SystemExit("scope/backend gate")
 games=dict(np.load(root/"games.npz")); frames=np.memmap(root/"frames.bin",FRAME,"r")
 tr,va=subset(games,games["val"]==0),subset(games,games["val"]==1)
 if (len(tr["length"]),len(va["length"]))!=(4398,48): raise SystemExit("expected train2199/pilot24")
 torch.manual_seed(a.seed); dev="mps"; model,ck=load(a.init,dev); centers=model.stick_centers.cpu().numpy(); model.train()
 loader=torch.utils.data.DataLoader(Windows(str(root),tr,centers,a.batch,model.config.context,a.seed,
  model.config.features,(0,fe.MAX_DELAY)),batch_size=None,num_workers=a.workers,persistent_workers=True,prefetch_factor=2)
 vm=Windows(str(root),va,centers,a.batch,model.config.context,2,model.config.features,(0,fe.MAX_DELAY))
 vb=[vm.make(frames,np.random.default_rng(i)) for i in range(20)]
 for b in vb: b["rank"].zero_(); b["win"].fill_(2)
 opt=torch.optim.AdamW(model.parameters(),lr=a.lr,betas=(.9,.95),weight_decay=.05,foreach=False)
 sch=torch.optim.lr_scheduler.LambdaLR(opt,lambda s:.1+.9*.5*(1+math.cos(math.pi*min(1,s/a.steps))))
 out=Path(a.out); out.mkdir(parents=True,exist_ok=True); log=(out/"log.jsonl").open("w"); t0=time.time(); seen=0; avg=None
 def evaluate():
  model.eval(); z={h:0. for h in HEADS}|{f"acc_{h}":0. for h in HEADS}
  with torch.inference_mode():
   for b in vb:
    q={k:v.to(dev) for k,v in b.items()}; _,parts,acc=loss_fn(model(q),q)
    for h in HEADS: z[h]+=parts[h].item()/20; z[f"acc_{h}"]+=acc[h].item()/20
  model.train(); z["loss"]=sum(z[h] for h in HEADS); return z
 for step,b in enumerate(loader,1):
  q={k:v.to(dev,non_blocking=True) for k,v in b.items()}; opt.zero_grad(set_to_none=True); loss,_,_=loss_fn(model(q),q)
  loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.); opt.step(); sch.step(); seen+=a.batch*model.config.context
  avg=loss.item() if avg is None else .98*avg+.02*loss.item()
  if step%100==0: print(json.dumps({"step":step,"loss":round(avg,4),"fps":round(seen/(time.time()-t0))}),flush=True)
  if step%1000==0 or step==a.steps:
   v=evaluate(); rec={"continuation_step":step,"total_step":1000+step,"train":round(avg,4),"minutes":round((time.time()-t0)/60,2),**{k:round(x,4) for k,x in v.items()}}
   print(json.dumps(rec),flush=True); log.write(json.dumps(rec)+"\n"); log.flush()
  if step>=a.steps: break
 extra={"step":1000+a.steps,"seed":a.seed,"ranks":ck.get("ranks"),"random_init":False,"teacher_checkpoint":None,
  "external_weights":[],"provenance_id":"own-fox-expanded-continuation-v1","data_id":"e1-train2199-pilot24-val-no-test",
  "parent_checkpoint_sha256":sha(a.init),"source_commit":"f274f930508af32498912d4583ed6040c7d196b9"}
 save(out/"step5300.pt",model,extra); run={"schema":"own-fox-mps-continuation-v1","steps":a.steps,"total_step":1000+a.steps,
  "batch":a.batch,"context":model.config.context,"sampled_frame_examples":seen,"seed":a.seed,"device":"mps-fp32",
  "minutes":round((time.time()-t0)/60,2),"checkpoint_sha256":sha(out/"step5300.pt"),"contains_test":False}
 (out/"run.json").write_text(json.dumps(run,indent=2)+"\n"); print(json.dumps(run),flush=True)
if __name__=="__main__": main()
