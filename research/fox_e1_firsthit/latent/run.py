#!/usr/bin/env python3
"""Real released W1-L on factual replay first-hit labels (not counterfactual)."""
from __future__ import annotations
import argparse, hashlib, json, sys, zipfile
from collections import Counter
from pathlib import Path
import numpy as np
import torch
from safetensors.torch import load as load_st

HERE=Path(__file__).resolve().parent; REPO=HERE.parents[2]
sys.path[:0]=[str(REPO/"pilot/e1"),str(REPO/"pilot/e0"),str(REPO/"pilot/e0/models")]
import data as DT, e1common as E, models as MD, common as C  # noqa:E402
FIT_SEED=7126112901; EVAL_SEED=7226112901; HIST=16; HOR=90; K=4

def sha(path):
 h=hashlib.sha256()
 with open(path,"rb") as f:
  for b in iter(lambda:f.read(1<<20),b""):h.update(b)
 return h.hexdigest()

def split(s):
 v=int(hashlib.sha256(f"{EVAL_SEED}:{s}".encode()).hexdigest()[:8],16)
 return "eval" if v%5==0 else "fit"

def load_model(zpath,vpath):
 with zipfile.ZipFile(zpath) as z:
  q="models/encoder_w1l_source_s0/"; cfg=json.loads(z.read(q+"config.json")); sd=load_st(z.read(q+"model.safetensors"))
 V=DT.Vocab(json.load(open(vpath))); feat=MD.Feat(V.n_act,V.a_lut,torch.zeros(12),torch.ones(12),emb=cfg["act_emb"])
 enc=MD.BlockEncoder(feat,k=cfg["k"],d=cfg["d"],D=cfg["D"],kind=cfg["enc_kind"],depth=cfg["enc_depth"])
 m=MD.W1L(enc,V.n_act,nb=cfg["hist"]//cfg["k"],depth=cfg["pred_depth"],sigreg_proj=cfg["sigreg_proj"],dec_hid=cfg["dec_hid"])
 m.load_state_dict(sd,strict=True);m.eval();return m,cfg

def roots(arr, games, nf, ne):
 """Label-blind root selection: current state only, game split fixed above."""
 out=[]; lim={"fit":nf,"eval":ne}; pools={"fit":[],"eval":[]}
 for g in games:
  sp=split(g["sha1"]);s,n=g["start"],g["n"];ix=np.arange(15,n-HOR-1,12)
  dx=np.asarray(arr["pos_x"][s+ix,1])-np.asarray(arr["pos_x"][s+ix,0]);dy=np.asarray(arr["pos_y"][s+ix,1])-np.asarray(arr["pos_y"][s+ix,0]);d=np.hypot(dx,dy)
  live=(np.asarray(arr["stocks"][s+ix,0])>0)&(np.asarray(arr["stocks"][s+ix,1])>0)
  for f,di in zip(ix[np.isfinite(d)&live&(d>=2)&(d<=42)],d[np.isfinite(d)&live&(d>=2)&(d<=42)]):
   key=int(hashlib.sha256(f"{FIT_SEED if sp=='fit' else EVAL_SEED}:{g['sha1']}:{f}".encode()).hexdigest()[:16],16)
   pools[sp].append((int(di//10),key,g,int(f),float(di)))
 for sp in ("fit","eval"):
  pools[sp].sort(key=lambda x:(x[0],x[1])); rng=np.random.default_rng(FIT_SEED if sp=="fit" else EVAL_SEED)
  take=[]
  for st in range(5):
   xs=[x for x in pools[sp] if x[0]==st];rng.shuffle(xs);take+=xs[:max(1,lim[sp]//5)]
  take=sorted(take,key=lambda x:x[1])[:lim[sp]]
  out += [(sp,g,f,d) for _,_,g,f,d in take]
 return out

def window(arr,g,f):
 s=g["start"]+f-HIST+1;return E.raw_rows({k:np.asarray(arr[k][s:s+HIST]) for k in C.ALL_FIELDS}).astype("f4")

def outcome(arr,g,f):
 s=g["start"]+f; pct=np.asarray(arr["percent"][s:s+HOR+1]);stk=np.asarray(arr["stocks"][s:s+HOR+1])
 def ev(p):
  a=np.flatnonzero((pct[1:,p]>pct[0,p]+1e-4)|(stk[1:,p]<stk[0,p]));return int(a[0]+1) if len(a) else None
 oe,pe=ev(0),ev(1)
 if oe is None and pe is None:return "no_event",oe,pe
 if oe==pe:return "tie",oe,pe
 return ("own_first" if pe is not None and (oe is None or pe<oe) else "received_first"),oe,pe

def plans(ws,ids,mode):
 z=[]
 for w,rid in zip(ws,ids):
  # W1-L's AR predictor needs one action block aligned to each of its four
  # latent positions.  The first three are observed transitions inside the
  # root history; only the last block is the proposed future transition.
  p=np.zeros((HIST//K,K,2,15),"f4")
  for t in range(HIST//K-1):p[t,:,:,:14]=w[(t+1)*K:(t+2)*K,:,E.CTRL0:E.CTRL0+E.N_CTRL]
  p[-1,:,:,:14]=w[-1,:,E.CTRL0:E.CTRL0+E.N_CTRL]
  p[:,:,:,14]=1
  if mode=="zero":p[-1,:,0,:14]=0
  if mode=="random":
   q=np.random.default_rng(int(hashlib.sha256((rid+mode).encode()).hexdigest()[:16],16));p[-1,:,0,:8]=q.integers(0,2,(K,8));p[-1,:,0,8:12]=q.integers(-80,81,(K,4));p[-1,:,0,12:14]=q.integers(0,141,(K,2))
  z.append(p)
 return torch.from_numpy(np.stack(z))

def feats(m,ws,st,ids,mode):
 x=torch.from_numpy(np.stack(ws));p=plans(ws,ids,mode)
 with torch.inference_mode():
  _,z=m.enc(MD.to_blocks(x,K),torch.tensor(st));future=m.rollout(z,p,1)[:,0]
 root=z[:,-1].numpy();future=future.numpy();raw=p[:,-1].reshape(len(p),-1).numpy();pad=np.zeros_like(root);pad[:,:raw.shape[1]]=raw
 return np.c_[root,future],np.c_[root,pad]

def fit(x,y):
 x=np.asarray(x,"f8");y=np.asarray(y,"f8");mu=x.mean(0);sd=x.std(0);sd[sd<1e-7]=1;xt=torch.from_numpy((x-mu)/sd);yt=torch.from_numpy(y);b=torch.zeros(x.shape[1]+1,dtype=torch.float64,requires_grad=True);o=torch.optim.LBFGS([b],max_iter=80,line_search_fn="strong_wolfe")
 def cl():
  o.zero_grad();v=xt@b[1:]+b[0];loss=torch.nn.functional.binary_cross_entropy_with_logits(v,yt)+1e-3*b[1:].square().mean();loss.backward();return loss
 o.step(cl);return mu,sd,b.detach().numpy()

def pred(h,x):
 mu,sd,b=h;v=(np.asarray(x)-mu)/sd@b[1:]+b[0];return 1/(1+np.exp(-np.clip(v,-40,40)))

def metr(y,p):
 y=np.asarray(y,bool);p=np.asarray(p);a=p[y];b=p[~y];auc=float(((a[:,None]>b).sum()+.5*(a[:,None]==b).sum())/(len(a)*len(b))) if len(a) and len(b) else None
 return {"n":len(y),"positive_rate":float(y.mean()),"auc":auc,"brier":float(np.mean((p-y)**2)),"accuracy_0.5":float(np.mean((p>=.5)==y))}

def main():
 a=argparse.ArgumentParser();a.add_argument("--archive",type=Path,required=True);a.add_argument("--cache",type=Path,required=True);a.add_argument("--out-dir",type=Path,default=HERE);a.add_argument("--fit-roots",type=int,default=800);a.add_argument("--eval-roots",type=int,default=400);a.add_argument("--threads",type=int,default=2);a=a.parse_args();torch.set_num_threads(a.threads)
 arr,games=DT.load_cache(str(a.cache),splits=("train","val"));m,cfg=load_model(a.archive,a.cache/"vocab.json");rr=roots(arr,games,a.fit_roots,a.eval_roots);rec=[];F={k:[] for k in ("actual","zero","random")};ND=[]
 for lo in range(0,len(rr),64):
  part=rr[lo:lo+64];ws=[window(arr,g,f) for _,g,f,_ in part];ids=[f"{g['sha1']}:{f}:p0" for _,g,f,_ in part];st=[E.STAGES.index(g["stage"]) for _,g,f,_ in part];q={k:feats(m,ws,st,ids,k) for k in F}
  for j,(sp,g,f,d) in enumerate(part):
   out,oe,pe=outcome(arr,g,f);rec.append({"root_id":ids[j],"split":sp,"game_sha1":g["sha1"],"stage":g["stage"],"frame":f,"same_root_digest":hashlib.sha256(ws[j].tobytes()).hexdigest(),"distance":d,"horizon":HOR,"proposal":"observed u[f], repeated one 4f block","opponent_plan":"persist observed u_opp[f]","outcome":out,"own_event_frame":oe,"opp_event_frame":pe,"bc_logp":None,"native_action_bytes":None,"ctrl14_proposal":ws[j][-1,0,E.CTRL0:E.CTRL0+E.N_CTRL].tolist()});ND.append(q["actual"][1][j])
   for k in F:F[k].append(q[k][0][j])
 dec=np.array([r["outcome"] in ("own_first","received_first") for r in rec]);tr=np.array([r["split"]=="fit" for r in rec])&dec;ev=np.array([r["split"]=="eval" for r in rec])&dec;y=np.array([r["outcome"]=="own_first" for r in rec],float);F={k:np.asarray(v) for k,v in F.items()};ND=np.asarray(ND)
 hd=fit(F["actual"][tr],y[tr]);hn=fit(ND[tr],y[tr]);pd=pred(hd,F["actual"][ev]);pn=pred(hn,ND[ev]);pz=pred(hd,F["zero"][ev]);pr=pred(hd,F["random"][ev]);prior=np.full(ev.sum(),y[tr].mean())
 md={"prior":metr(y[ev],prior),"root_plus_action_no_dynamics":metr(y[ev],pn),"w1l_dynamic":metr(y[ev],pd),"w1l_zero_action":metr(y[ev],pz),"w1l_random_action":metr(y[ev],pr)};md.update({"dynamic_minus_no_dynamics_auc":md["w1l_dynamic"]["auc"]-md["root_plus_action_no_dynamics"]["auc"],"mean_abs_prediction_change_zero":float(np.mean(abs(pd-pz))),"mean_abs_prediction_change_random":float(np.mean(abs(pd-pr)))})
 res={"schema":"fox_e1_firsthit_latent_retro.v1","status":"PASS","design":{"claim_boundary":"retrospective diagnostic, not counterfactual selection","split":"game-disjoint SHA-256 before outcomes","fit_seed":FIT_SEED,"eval_seed":EVAL_SEED,"future_leakage_guard":"features computed before outcome(); no future state/control input"},"release":{"archive_sha256":sha(a.archive),"model_id":"encoder_w1l_source_s0","enc_kind":cfg["enc_kind"],"checkpoint_steps":cfg["max_steps"]},"counts":{"rows":len(rec),"decisive_fit":int(tr.sum()),"decisive_eval":int(ev.sum()),"outcomes":{s:dict(Counter(r["outcome"] for r in rec if r["split"]==s)) for s in ("fit","eval")}},"metrics":md,"runtime":{"torch":torch.__version__,"threads":a.threads,"device":"cpu"},"limitations":["Zero/random have no counterfactual labels; their scores are sensitivity diagnostics.","Replay cache lacks bc_logp and native seven-field action bytes; ctrl14 is retained.","Both heads use 256 inputs and identical fitting; no-dynamics pads controls while W1-L uses its released predictor."]}
 a.out_dir.mkdir(parents=True,exist_ok=True);(a.out_dir/"rows.jsonl").write_text("".join(json.dumps(r,separators=(",",":"))+"\n" for r in rec));(a.out_dir/"result.json").write_text(json.dumps(res,indent=2,sort_keys=True)+"\n");np.savez_compressed(a.out_dir/"features.npz",actual=F["actual"],zero=F["zero"],random=F["random"],no_dynamics=ND,fit=tr,eval=ev,y=y);print(json.dumps(md,indent=2))
if __name__=="__main__":main()
