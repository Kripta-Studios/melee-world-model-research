"""Fixed deployment-aligned validation and previous-pad persistence baseline."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from meleebot import features as fe
from meleebot.model import HEADS, load
from meleebot.schema import FRAME
from meleebot.train import Windows, subset

def old_pad(batch, centers):
    own=batch["num"][...,2*fe.PLAYER_NUM:2*fe.PLAYER_NUM+fe.PAD_NUM].numpy()
    tr=own[...,4:6]*140; shoulder=(tr.max(-1)>=43).astype(np.int64)+(tr.max(-1)>=130)
    cs=own[...,2:4]; ang=np.round(np.arctan2(cs[...,1],cs[...,0])/(np.pi/4)).astype(np.int64)%8
    cstick=np.where(np.hypot(cs[...,0],cs[...,1])>.5,ang+1,0)
    xy=own[...,:2]*80; stick=((xy[...,None,:]-centers)**2).sum(-1).argmin(-1)
    z=own[...,6:14]>.5
    buttons=(z[...,0].astype(np.int64)|(z[...,1].astype(np.int64)<<1)|(z[...,4].astype(np.int64)<<2)
             |((z[...,2]|z[...,3]).astype(np.int64)<<3)|((z[...,5]|z[...,6]).astype(np.int64)<<4))
    return dict(zip(HEADS,map(torch.from_numpy,(shoulder,cstick,stick,buttons))))

def main():
    p=argparse.ArgumentParser(); p.add_argument("checkpoint"); p.add_argument("data_dir"); p.add_argument("out")
    p.add_argument("--batch",type=int,default=32); p.add_argument("--batches",type=int,default=20)
    p.add_argument("--checkpoint-id",help="canonical public identifier; defaults to checkpoint basename")
    p.add_argument("--delay-min",type=int,default=0); p.add_argument("--delay-max",type=int,default=fe.MAX_DELAY)
    p.add_argument("--device",default="cuda" if torch.cuda.is_available() else "cpu"); a=p.parse_args()
    root=Path(a.data_dir); meta=json.loads((root/"meta.json").read_text(encoding="utf-8"))
    if meta.get("contains_test") is not False: raise SystemExit("dataset may not contain test")
    games=dict(np.load(root/"games.npz")); frames=np.memmap(root/"frames.bin",FRAME,"r")
    model,ck=load(a.checkpoint,a.device); centers=model.stick_centers.cpu().numpy(); val=subset(games,games["val"]==1)
    maker=Windows(str(root),val,centers,a.batch,model.config.context,2,model.config.features,(a.delay_min,a.delay_max))
    totals={h:{"nll":0.,"acc":0.} for h in HEADS}; n=jm=jp=cn=cm=0; hashes=[]; model.eval()
    with torch.inference_mode():
      for i in range(a.batches):
        b=maker.make(frames,np.random.default_rng(i)); b["rank"].zero_(); b["win"].fill_(2)
        hh=hashlib.sha256()
        for h in HEADS: hh.update(b[h].numpy().tobytes())
        hashes.append(hh.hexdigest()); old=old_pad(b,centers); b={k:v.to(a.device) for k,v in b.items()}
        old={k:v.to(a.device) for k,v in old.items()}; logits=model(b); pred={h:x.argmax(-1) for h,x in zip(HEADS,logits)}
        okm=torch.ones_like(b[HEADS[0]],dtype=torch.bool)
        okp=torch.ones_like(okm); changed=torch.zeros_like(okm)
        for h,x in zip(HEADS,logits):
          totals[h]["nll"]+=F.cross_entropy(x.flatten(0,1),b[h].flatten()).item()/a.batches
          totals[h]["acc"]+=(pred[h]==b[h]).float().mean().item()/a.batches
          okm&=pred[h]==b[h]; okp&=old[h]==b[h]; changed|=old[h]!=b[h]
        n+=okm.numel(); jm+=okm.sum().item(); jp+=okp.sum().item(); cn+=changed.sum().item(); cm+=(okm&changed).sum().item()
    rec={"schema":"own-fox-offline-eval-v1","checkpoint":a.checkpoint_id or Path(a.checkpoint).name,"step":ck.get("step"),
      "initial_state_sha256":ck.get("initial_state_sha256"),"rank":"UNKNOWN","win":None,"device":a.device,"batch_seeds":list(range(a.batches)),
      "delay_range":[a.delay_min,a.delay_max],
      "target_sha256":hashes,"heads":{h:{k:round(v,6) for k,v in d.items()} for h,d in totals.items()},
      "loss":round(sum(d["nll"] for d in totals.values()),6),"joint_acc":round(jm/n,6),
      "persistence_joint_acc":round(jp/n,6),"changed_joint_n":cn,"changed_joint_acc":round(cm/cn,6) if cn else None,
      "contains_test":False}
    out=Path(a.out); out.parent.mkdir(parents=True,exist_ok=True); out.write_text(json.dumps(rec,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(rec))
if __name__=="__main__": main()
