"""Load, validate complete physical decoding, and benchmark a frozen checkpoint."""
import argparse, hashlib, json, time
from pathlib import Path
import numpy as np
import torch
from meleebot import features as fe
from meleebot.model import HEADS, load

def decode(centers, choice):
    sx,sy=centers[choice["stick"]]/80; c=choice["cstick"]
    cx,cy=fe.CSTICK_DIRS[c-1] if c else (0.,0.); bits=choice["buttons"]
    held=[name for i,name in enumerate(("BUTTON_A","BUTTON_B","BUTTON_Z","BUTTON_X","BUTTON_L")) if bits>>i&1]
    shoulder=1. if "BUTTON_L" in held else fe.SHOULDER_LEVELS[choice["shoulder"]]/140
    return {"main":(.5+sx/2,.5+sy/2),"c":(.5+cx/2,.5+cy/2),"l":float(shoulder),"r":0.,"buttons":held}

def speed(model, threads, n):
    torch.set_num_threads(threads); T=model.config.context
    b=dict(num=torch.zeros(1,1,fe.NUM),actions=torch.zeros(1,1,2,dtype=torch.long),
           **{k:torch.zeros(1,dtype=torch.long) for k in ("delay","me_char","opp_char","stage","rank","win")})
    caches=model.new_caches(); times=[]
    with torch.inference_mode():
      for i in range(T): model.step(b,i,caches)
      for i in range(n):
        t=time.perf_counter(); model.step(b,T+i,caches); times.append((time.perf_counter()-t)*1000)
    times=sorted(times[20:]); return {"p50":round(times[len(times)//2],2),"p95":round(times[int(len(times)*.95)],2),"max":round(times[-1],2)}

def main():
    p=argparse.ArgumentParser(); p.add_argument("checkpoint"); p.add_argument("out")
    p.add_argument("--threads",type=int,default=2); p.add_argument("--n",type=int,default=80); a=p.parse_args()
    path=Path(a.checkpoint); model,_=load(path,"cpu")
    if HEADS != ("shoulder","cstick","stick","buttons"): raise SystemExit("incomplete heads")
    if [x[-1].out_features for x in model.out] != [3,9,40,32]: raise SystemExit("wrong action sizes")
    centers=model.stick_centers.numpy(); decoded=[]
    for shoulder in range(3):
      for cstick in range(9):
       for stick in range(40):
        for buttons in (0,1,2,4,8,16,31):
         c=decode(centers,dict(shoulder=shoulder,cstick=cstick,stick=stick,buttons=buttons))
         if not all(0<=v<=1 for xy in (c["main"],c["c"]) for v in xy): raise SystemExit("stick range")
         if not 0<=c["l"]<=1 or c["r"]!=0: raise SystemExit("shoulder range")
         if any(b not in {"BUTTON_A","BUTTON_B","BUTTON_Z","BUTTON_X","BUTTON_L"} for b in c["buttons"]):
            raise SystemExit("button decode")
         decoded.append(c)
    sha=hashlib.sha256(path.read_bytes()).hexdigest(); latency=speed(model,a.threads,a.n)
    rec={"schema":"own-fox-runtime-smoke-v1","checkpoint":"run/last.pt","checkpoint_sha256":sha,
         "heads":list(HEADS),"action_sizes":[3,9,40,32],"decoded_cases":len(decoded),
         "physical_ranges_ok":True,"threads":a.threads,"decisions":a.n,"latency_ms":latency}
    out=Path(a.out); out.write_text(json.dumps(rec,indent=2)+"\n",encoding="utf-8"); print(json.dumps(rec))
if __name__=="__main__": main()
