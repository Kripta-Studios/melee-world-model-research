"""Discarded MPS compute probe for the frozen continuation gate."""
import argparse, json, time
from pathlib import Path
import torch
from meleebot import features as fe
from meleebot.model import HEADS, load
from meleebot.train import loss_fn

def main():
    p=argparse.ArgumentParser(); p.add_argument("checkpoint"); p.add_argument("out")
    p.add_argument("--steps",type=int,default=60); p.add_argument("--warmup",type=int,default=10); a=p.parse_args()
    if not torch.backends.mps.is_available(): raise SystemExit("MPS unavailable")
    torch.manual_seed(20261129); dev="mps"; model,_=load(a.checkpoint,dev); model.train(); B,T=32,256
    b={"num":torch.randn(B,T,fe.NUM,device=dev),"actions":torch.randint(0,64,(B,T,2),device=dev),
       "delay":torch.randint(0,13,(B,),device=dev),"me_char":torch.full((B,),2,device=dev,dtype=torch.long),
       "opp_char":torch.randint(0,26,(B,),device=dev),"stage":torch.randint(0,6,(B,),device=dev),
       "rank":torch.zeros(B,device=dev,dtype=torch.long),"win":torch.full((B,),2,device=dev,dtype=torch.long)}
    for h,n in zip(HEADS,(3,9,40,32)): b[h]=torch.randint(0,n,(B,T),device=dev)
    opt=torch.optim.AdamW(model.parameters(),lr=3e-4,betas=(.9,.95),weight_decay=.05,foreach=False)
    times=[]; losses=[]
    for step in range(a.steps):
      torch.mps.synchronize(); t=time.perf_counter(); opt.zero_grad(set_to_none=True); loss,_,_=loss_fn(model(b),b)
      loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.); opt.step(); torch.mps.synchronize()
      times.append(time.perf_counter()-t); losses.append(float(loss.item()))
    measured=times[a.warmup:]; fps=B*T/(sum(measured)/len(measured)); finite=all(torch.isfinite(torch.tensor(losses)))
    rec={"schema":"own-fox-mps-probe-v1","checkpoint":"weights/step1000.pt","device":"mps","precision":"fp32",
      "batch":B,"context":T,"steps":a.steps,"warmup":a.warmup,"frames_per_second":round(fps,2),
      "projected_continuation_minutes":round(4300*B*T/fps/60,2),"finite":bool(finite),
      "gate_min_frames_per_second":8000,"gate_pass":bool(finite and fps>=8000),"weights_discarded":True}
    Path(a.out).write_text(json.dumps(rec,indent=2)+"\n",encoding="utf-8"); print(json.dumps(rec))
if __name__=="__main__": main()
