"""D=0, game-uniform MPS continuation with fixed validation selection."""
import argparse, hashlib, json, math, os, time
from pathlib import Path
import numpy as np
import torch
from meleebot import features as fe
from meleebot.model import HEADS, load, save
from meleebot.schema import FRAME
from meleebot.train import Windows, loss_fn, subset

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
class GameUniform(Windows):
 def make(self,frames,rng):
  B,T=self.batch,self.context; gi=rng.integers(0,len(self.g["length"]),B); within=np.array([rng.integers(0,self.starts[j]) for j in gi]); delay=np.zeros(B,np.int64)
  num=np.empty((B,T,fe.NUM),np.float32); actions=np.empty((B,T,2),np.int64); target=np.empty((B,T),FRAME["me_pad"])
  for i,j in enumerate(gi):
   off=int(self.g["offset"][j]); game=np.asarray(frames[off+within[i]:off+within[i]+fe.MAX_DELAY+T+1])
   num[i],actions[i],target[i]=fe.window(game,fe.MAX_DELAY,T,0,self.features)
  b={"num":num,"actions":actions,"delay":delay}
  for k in ("me_char","opp_char","rank"): b[k]=self.g[k][gi]
  b["stage"]=np.array([fe.STAGE_INDEX[int(s)] for s in self.g["stage"][gi]])
  # Dedicated deployment specialization: runtime is always UNKNOWN / None.
  b["rank"]=np.zeros(B,np.int64); b["win"]=np.full(B,2,np.int64)
  b.update(zip(HEADS,fe.targets(target,self.centers))); return {k:torch.from_numpy(np.asarray(v)) for k,v in b.items()}
def main():
 p=argparse.ArgumentParser(); p.add_argument("data"); p.add_argument("init"); p.add_argument("out"); p.add_argument("--steps",type=int,default=20000); a=p.parse_args()
 root=Path(a.data); meta=json.loads((root/"meta.json").read_text()); games=dict(np.load(root/"games.npz")); frames=np.memmap(root/"frames.bin",FRAME,"r")
 if meta.get("contains_test") is not False or not torch.backends.mps.is_available(): raise SystemExit("scope/backend gate")
 tr,va=subset(games,games["val"]==0),subset(games,games["val"]==1)
 if (len(tr["length"]),len(va["length"]))!=(4398,48): raise SystemExit("expected train2199/pilot24")
 torch.manual_seed(2); dev="mps"; model,ck=load(a.init,dev); centers=model.stick_centers.cpu().numpy(); model.train(); B,T=32,256
 loader=torch.utils.data.DataLoader(GameUniform(str(root),tr,centers,B,T,2,model.config.features,(0,0)),batch_size=None,num_workers=2,persistent_workers=True,prefetch_factor=2)
 vm=Windows(str(root),va,centers,B,T,2,model.config.features,(0,0)); vb=[vm.make(frames,np.random.default_rng(i)) for i in range(20)]
 for b in vb: b["rank"].zero_(); b["win"].fill_(2)
 opt=torch.optim.AdamW(model.parameters(),lr=5e-5,betas=(.9,.95),weight_decay=.05,foreach=False); sch=torch.optim.lr_scheduler.LambdaLR(opt,lambda s:.1+.9*.5*(1+math.cos(math.pi*min(1,s/a.steps))))
 out=Path(a.out); out.mkdir(parents=True,exist_ok=True); log=(out/"log.jsonl").open("w"); t0=time.time(); seen=0; avg=None; best=float("inf"); best_step=None; bad=0
 def evaluate():
  model.eval(); z={h:0. for h in HEADS}|{f"acc_{h}":0. for h in HEADS}
  with torch.inference_mode():
   for b in vb:
    q={k:v.to(dev) for k,v in b.items()}; _,parts,acc=loss_fn(model(q),q)
    for h in HEADS: z[h]+=parts[h].item()/20; z[f"acc_{h}"]+=acc[h].item()/20
  model.train(); z["loss"]=sum(z[h] for h in HEADS); return z
 parent=sha(a.init); stopped="max_steps"
 for step,b in enumerate(loader,1):
  q={k:v.to(dev,non_blocking=True) for k,v in b.items()}; opt.zero_grad(set_to_none=True); loss,_,_=loss_fn(model(q),q)
  if not torch.isfinite(loss): stopped="nonfinite"; break
  loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.); opt.step(); sch.step(); seen+=B*T; avg=loss.item() if avg is None else .98*avg+.02*loss.item()
  if step%250==0: print(json.dumps({"step":step,"loss":round(avg,4),"fps":round(seen/(time.time()-t0))}),flush=True)
  if step%2500==0 or step==a.steps:
   v=evaluate(); rec={"continuation_step":step,"total_step":5300+step,"train":round(avg,4),"minutes":round((time.time()-t0)/60,2),**{k:round(x,4) for k,x in v.items()}}
   if v["loss"]<best:
    best=v["loss"]; best_step=step; bad=0; extra={"step":5300+step,"seed":2,"ranks":ck.get("ranks"),"random_init":False,"teacher_checkpoint":None,"external_weights":[],"provenance_id":"own-fox-d0-competitive-v1","data_id":"e1-train2199-pilot24-val-no-test","conditioning":{"delay":0,"rank":"UNKNOWN","win":None},"parent_checkpoint_sha256":parent,"selection_val_loss":best,"source_commit":"f274f930508af32498912d4583ed6040c7d196b9"}; save(out/"best.pt",model,extra)
   elif step>=15000 and v["loss"]>best*1.03: bad+=1
   else: bad=0
   rec.update({"best_loss":round(best,4),"best_step":best_step,"degradation_count":bad}); print(json.dumps(rec),flush=True); log.write(json.dumps(rec)+"\n"); log.flush()
   if step>=15000 and bad>=2: stopped="degradation"; break
  if step>=a.steps: break
 run={"schema":"own-fox-d0-competitive-run-v1","parent_sha256":parent,"steps_completed":step,"best_continuation_step":best_step,"total_step":5300+best_step,"best_val_loss":best,"sampled_frame_examples":seen,"minutes":round((time.time()-t0)/60,2),"conditioning":{"delay":0,"rank":"UNKNOWN","win":None},"stop_reason":stopped,"checkpoint_sha256":sha(out/"best.pt"),"contains_test":False}; (out/"run.json").write_text(json.dumps(run,indent=2)+"\n"); print(json.dumps(run),flush=True)
if __name__=="__main__": main()
