#!/usr/bin/env python3
"""Released W1-L on exact same-root v2 first-hit branches."""
from __future__ import annotations
import argparse, hashlib, json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[2]
sys.path[:0]=[str(REPO/"pilot/e1"),str(REPO/"pilot/e0"),str(REPO/"pilot/e0/models"),str(HERE)]
import common as C
import e1common as E
import models as MD
from run import load_model, fit, pred, metr, sha
MASKS=list(C.BUTTONS.values())

def ctrl(a):
 out=np.zeros(a.shape+(14,),np.float32);b=a["buttons"].astype(np.int64)
 for i,m in enumerate(MASKS):out[...,i]=(b&m)!=0
 for j,k in enumerate(("main_x","main_y","c_x","c_y")):out[...,8+j]=a[k]
 out[...,12]=np.rint(a["l"].astype(np.float32)*140/255);out[...,13]=np.rint(a["r"].astype(np.float32)*140/255)
 return out

def bridge(slots,actions):
 r=np.zeros(slots.shape+(E.NC,),np.float32)
 cols=("pos_x","pos_y","speed_air_x_self","speed_y_self","speed_x_attack","speed_y_attack","speed_ground_x_self","percent","shield_hp","action_frame","hitlag","hitstun")
 for i,k in enumerate(cols):r[...,i]=slots[k]
 r[...,E.I_ACT]=slots["action_id"];r[...,E.I_FAC]=slots["facing"];r[...,E.I_AIR]=1-slots["on_ground"]
 r[...,E.I_JMP]=slots["jumps_left"];r[...,E.I_STK]=slots["stocks"];r[...,E.I_HRT]=slots["hurtbox_state"]
 r[...,E.CTRL0:E.CTRL0+E.N_CTRL]=ctrl(actions);r[...,E.I_HS]=(slots["hitstun"]>0)
 return r

def make_tacts(hist_actions,plans,mode,ids):
 n,c=plans.shape[:2];out=np.zeros((n,c,4,4,2,15),np.float32);out[:,:,:3,:,:,:14]=ctrl(hist_actions[:,None,4:16]).reshape(n,1,3,4,2,14);out[:,:,:,:,:,14]=1
 out[:,:,-1,:,:,:14]=ctrl(plans)
 # Later rival commands react to the real branch and are unavailable at root.
 # Persist only its root-time command as the declared causal imputation.
 out[:,:,-1,:,1,:14]=out[:,:,-1,0:1,1,:14]
 if mode=="zero":out[:,:,-1,:,0,:14]=0
 if mode=="random":
  for i in range(n):
   for j in range(c):
    q=np.random.default_rng(int(hashlib.sha256(f"{ids[i]}:{j}:random".encode()).hexdigest()[:16],16));x=out[i,j,-1,:,0]
    x[:,:8]=q.integers(0,2,(4,8));x[:,8:12]=q.integers(-80,81,(4,4));x[:,12:14]=q.integers(0,141,(4,2))
 return out

def representations(m,rows,stage,tacts):
 n,c=tacts.shape[:2];x=torch.from_numpy(rows);st=torch.tensor([E.STAGES.index(int(v)) for v in stage])
 with torch.inference_mode():_,z=m.enc(MD.to_blocks(x,4),st)
 root=z[:,-1].numpy();dyn=[]
 for j in range(c):
  with torch.inference_mode():dyn.append(m.rollout(z,torch.from_numpy(tacts[:,j]),1)[:,0].numpy())
 dyn=np.stack(dyn,1);rz=np.repeat(root[:,None],c,1);raw=tacts[:,:,-1].reshape(n,c,-1);pad=np.zeros_like(rz);pad[...,:raw.shape[-1]]=raw
 return np.concatenate([rz,dyn],-1),np.concatenate([rz,pad],-1)

def bootstrap(a,b):
 d=np.asarray(a,float)-np.asarray(b,float);q=np.random.default_rng(20261129);v=d[q.integers(0,len(d),(10000,len(d)))].mean(1)
 return [float(np.quantile(v,.025)),float(np.quantile(v,.975))]

def main():
 p=argparse.ArgumentParser();p.add_argument("--archive",type=Path,required=True);p.add_argument("--v2",type=Path,default=HERE.parent/"v2");p.add_argument("--cache",type=Path,required=True);p.add_argument("--threads",type=int,default=2);a=p.parse_args();torch.set_num_threads(a.threads)
 z=np.load(a.v2/"dataset.npz");meta=[json.loads(x) for x in (a.v2/"rows.jsonl").read_text().splitlines()];n=len(z["history_slots"]);assert len(meta)==n*4
 ids=[meta[i*4]["root_id"] for i in range(n)];sp=np.array([meta[i*4]["split"] for i in range(n)]);R=bridge(z["history_slots"],z["history_actions"]);m,cfg=load_model(a.archive,a.cache/"vocab.json")
 T={k:make_tacts(z["history_actions"],z["candidate_plans"],k,ids) for k in ("actual","zero","random")};D,ND=representations(m,R,z["stage"],T["actual"]);DZ,_=representations(m,R,z["stage"],T["zero"]);DR,_=representations(m,R,z["stage"],T["random"])
 y=np.array([[meta[i*4+j]["outcome"]=="own_first" for j in range(4)] for i in range(n)],float);dec=np.array([[meta[i*4+j]["outcome"] in ("own_first","received_first") for j in range(4)] for i in range(n)]);tr=(sp=="fit")[:,None]&dec;ev=(sp=="evaluation")[:,None]&dec
 hd=fit(D[tr],y[tr]);hn=fit(ND[tr],y[tr]);pd=pred(hd,D.reshape(-1,256)).reshape(n,4);pn=pred(hn,ND.reshape(-1,256)).reshape(n,4);pz=pred(hd,DZ.reshape(-1,256)).reshape(n,4);pr=pred(hd,DR.reshape(-1,256)).reshape(n,4);lp=np.array([[meta[i*4+j]["bc_logp"] for j in range(4)] for i in range(n)])
 eligible=(sp=="evaluation")&dec.any(1);arms={"prior":lp,"root_plus_action_no_dynamics":pn,"w1l_dynamic":pd,"w1l_zero_action":pz,"w1l_random_action":pr};success={};selected={}
 for k,scores in arms.items():
  ix=np.argmax(scores[eligible],1);vals=y[eligible][np.arange(eligible.sum()),ix];success[k]=vals.tolist();selected[k]={"success":float(vals.mean()),"selected_outcomes":dict(__import__('collections').Counter(meta[(ri*4)+int(j)]["outcome"] for ri,j in zip(np.flatnonzero(eligible),ix)))}
 cand={"root_plus_action_no_dynamics":metr(y[ev],pn[ev]),"w1l_dynamic":metr(y[ev],pd[ev]),"w1l_zero_action":metr(y[ev],pz[ev]),"w1l_random_action":metr(y[ev],pr[ev])}
 dm_prior=float(np.mean(success["w1l_dynamic"])-np.mean(success["prior"]));dm_nd=float(np.mean(success["w1l_dynamic"])-np.mean(success["root_plus_action_no_dynamics"]));decision="GO" if dm_prior>0 and dm_nd>0 else "NO-GO"
 result={"schema":"fox_e1_firsthit_w1l_counterfactual.v1","status":"PASS","release":{"archive_sha256":sha(a.archive),"model_id":"encoder_w1l_source_s0","checkpoint_steps":cfg["max_steps"]},"data":{"roots":n,"candidate_rows":len(meta),"decisive_fit":int(tr.sum()),"decisive_eval":int(ev.sum()),"eligible_eval_roots":int(eligible.sum()),"identity_failures":json.load(open(a.v2/"result.json"))["identity_failures"]},"selection":selected,"paired_deltas":{"dynamic_minus_prior":dm_prior,"dynamic_minus_prior_ci95":bootstrap(success["w1l_dynamic"],success["prior"]),"dynamic_minus_no_dynamics":dm_nd,"dynamic_minus_no_dynamics_ci95":bootstrap(success["w1l_dynamic"],success["root_plus_action_no_dynamics"])},"candidate_metrics":cand,"action_sensitivity":{"mean_abs_p_zero":float(np.mean(abs(pd-pz))),"mean_abs_p_random":float(np.mean(abs(pd-pr)))},"decision":decision,"decision_rule":"GO only if W1-L beats both prior and no-dynamics on identical eligible roots.","rival_imputation":"persist frame-one rival root action; later branch-reactive controls excluded","runtime":{"device":"cpu","threads":a.threads,"torch":torch.__version__}}
 (HERE/"counterfactual_result.json").write_text(json.dumps(result,indent=2,sort_keys=True)+"\n");np.savez_compressed(HERE/"counterfactual_features.npz",rows=R,dynamic=D,no_dynamics=ND,zero=DZ,random=DR,y=y,decisive=dec,split=sp);print(json.dumps(result,indent=2))
if __name__=="__main__":main()
