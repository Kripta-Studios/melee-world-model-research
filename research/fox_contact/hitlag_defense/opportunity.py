#!/usr/bin/env python3
"""Paired exact-simulator opportunity probe for received-hitlag stick angles."""
from __future__ import annotations
import argparse,hashlib,json,math,os,sys,time
from pathlib import Path
for name in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
 os.environ.setdefault(name,"1")
import numpy as np
import torch

ARMS=("control","stage_in","up","down","kb_perp_in","with_knockback")
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def install(runtime,brute):
 for p in (runtime/"train",brute,runtime/"ops/mac"):
  if str(p) not in sys.path:sys.path.insert(0,str(p))
 os.environ["MSL_CORE_LIBRARY"]=str(brute/"build/melee_core/python/libmelee_core.so")
 os.environ.setdefault("MSL_DATA_DIR",str(Path.home()/"melee-data/msl-data"));os.environ["FARM_FAYNT_DEVICE"]="cpu";os.environ["FARM_FAYNT_THREADS"]="1"
def stick(v):
 x,y=float(v[0]),float(v[1]);r=math.hypot(x,y)
 if r<1e-5:return 0,0
 return int(round(80*x/r)),int(round(80*y/r))
def angle(arm,me):
 x=float(me["pos"][0]);kx,ky=float(me["vel"][3]),float(me["vel"][4]);inside=-1 if x>0 else 1
 if arm=="stage_in":return 80*inside,0
 if arm=="up":return 0,80
 if arm=="down":return 0,-80
 if arm=="with_knockback":
  q=stick((kx,ky));return q if q!=(0,0) else (80*inside,0)
 if arm=="kb_perp_in":
  a,b=(-ky,kx),(ky,-kx);v=a if a[0]*inside>=b[0]*inside else b;q=stick(v);return q if q!=(0,0) else (80*inside,0)
 raise ValueError(arm)
def play_arm(runtime,checkpoint,arm,seeds,max_frame,policy_seed):
 from meleebot.model import load
 from meleebot.rl import env as E
 from meleebot.rl.env import SelfPlay,to_inputs
 from meleebot.rl.policy import Actor
 from meleebot.schema import CHARACTERS
 from farm.common import Frame
 from farm.faynt import FayntBrain
 n=len(seeds)*2;sides=np.tile(np.array((0,1),np.int64),len(seeds));lane_seeds=np.repeat(np.asarray(seeds),2);stages=np.repeat(np.asarray([(31,32)[i%2] for i in range(len(seeds))]),2);fox=CHARACTERS.index("FOX")
 class Fixed(SelfPlay):
  def _configure(self,ids):
   cfg=[]
   for z in ids:
    i=int(z);self._next_stage[i]=E.fe.STAGE_INDEX[int(stages[i])];self._next_chars[i]=(fox,fox);self.games+=1
    cfg.append(self.msl.MatchConfig(stage=int(stages[i]),seed=int(lane_seeds[i]),max_frame=self.max_frame,players=tuple(self.msl.PlayerConfig(int(E.INTERNAL[fox]),controller_port=p) for p in (0,1))))
   self.env.configure_matches(cfg,env_ids=np.asarray(ids))
 torch.manual_seed(policy_seed);np.random.seed(policy_seed);model,ck=load(checkpoint,"cpu");model.eval().requires_grad_(False)
 env=Fixed(n,seed=0,max_frame=max_frame);actors=[]
 for side in (0,1):
  idx=np.flatnonzero(sides==side);actors.append(Actor(model,ck,idx,side,delay=0,rank="UNKNOWN",win=None,temperature=1.,device="cpu",graphs=False))
 faynt=FayntBrain("faynt:10M-Base,temperature=1",[(i,2 if sides[i]==0 else 1) for i in range(n)],seed=policy_seed+991,check=False,graph=False)
 inputs=np.zeros((n,2),env.env.raw_action_view.dtype["players"].base);previous=np.zeros(n,dtype=env.env.raw_action_view.dtype);frames,frame_id=env.frames.copy(),env.frame_id.copy();last_done=np.zeros(n,bool);finished=np.zeros(n,bool);has_input=np.zeros(n,bool)
 in_period=np.zeros(n,bool);periods=np.zeros(n,int);eligible=np.zeros(n,int);changed=np.zeros(n,int);losses=np.zeros(n,int);damage=np.zeros((n,2),float);terminal=[None]*n;started=time.monotonic()
 try:
  while not finished.all():
   start=frame_id==0;active=(frame_id>=0)&~last_done&~finished;own=np.zeros(n,dtype=inputs.dtype)
   for actor in actors:
    idx,side=actor.idx,actor.side;chars=env.chars[idx] if side==0 else env.chars[idx,::-1];choice=actor.act(actor.tokens(frames[idx,side],start[idx],chars,env.stage[idx]),start[idx],active[idx]);own[idx]=to_inputs(choice,actor.centers,np.zeros(len(idx),dtype=inputs.dtype))
   selected=own.copy()
   for i in np.flatnonzero(active):
    me=frames[i,sides[i]]["me"];lag=int(me["hitlag"])
    if in_period[i] and lag<=0:in_period[i]=False
    if arm!="control" and in_period[i] and 0<lag<=2:
     eligible[i]+=1;nx,ny=angle(arm,me);changed[i]+=int((int(selected[i]["main_x"]),int(selected[i]["main_y"]))!=(nx,ny));selected[i]["main_x"],selected[i]["main_y"]=nx,ny
   for i,side in enumerate(sides):inputs[i,side]=selected[i]
   ff=Frame(env.env.current_frame,previous,has_input,start,~finished);rows=faynt.act(ff)
   for j,(lane,port) in enumerate(faynt.seats):
    if not finished[lane]:inputs[lane,port-1]=rows[j]
   before=frames.copy();out,done,_=env.step(inputs);frames=out.copy()
   for i in np.flatnonzero(~finished):
    side=int(sides[i]);old=before[i,side]["me"];new=frames[i,side]["me"]
    for p in (0,1):damage[i,p]+=max(float(frames[i,p]["me"]["percent"])-float(before[i,p]["me"]["percent"]),0.)
    if int(new["stocks"])<int(old["stocks"]):losses[i]+=int(old["stocks"])-int(new["stocks"]);in_period[i]=False
    elif float(new["percent"])-float(old["percent"])>.05 and int(new["hitlag"])>0 and not in_period[i]:periods[i]+=1;in_period[i]=True
   previous["players"][:,:2]=inputs;has_input|=~finished
   for i in np.flatnonzero(done&~finished):
    side=int(sides[i]);me=frames[i,side];terminal[i]={"stocks":[int(me["me"]["stocks"]),int(me["opp"]["stocks"])],"percents":[float(me["me"]["percent"]),float(me["opp"]["percent"])],"frame":int(frame_id[i])};finished[i]=True
   last_done,frame_id=done,env.frame_id.copy()
 finally:env.close()
 games=[]
 for i,t in enumerate(terminal):
  margin=t["stocks"][0]-t["stocks"][1];taken=float(damage[i,sides[i]]);dealt=float(damage[i,1-sides[i]])
  games.append({"lane":i,"seed":int(lane_seeds[i]),"stage":int(stages[i]),"candidate_side":int(sides[i]),"arm":arm,"stock_losses":int(losses[i]),"stock_margin":margin,"damage_taken":taken,"damage_dealt":dealt,"rollout_return":float(margin+.01*(dealt-taken)),"eligible_periods":int(periods[i]),"intervened_frames":int(eligible[i]),"changed_frames":int(changed[i]),"terminal":t})
 return {"arm":arm,"seconds":time.monotonic()-started,"games":games}
def aggregate(runs):
 ctrl={ (g["seed"],g["candidate_side"]):g for g in runs["control"]["games"]};out={}
 for arm,run in runs.items():
  rows=[]
  for g in run["games"]:
   c=ctrl[(g["seed"],g["candidate_side"])]
   if arm=="control" or (g["eligible_periods"]>0 and c["eligible_periods"]>0):rows.append((g,c))
  def mean(k,which=0):return float(np.mean([x[which][k] for x in rows])) if rows else None
  d={k:float(np.mean([g[k]-c[k] for g,c in rows])) if rows else None for k in ("rollout_return","damage_taken","damage_dealt","stock_losses","stock_margin")}
  out[arm]={"common_support_pairs":len(rows),"mean":{k:mean(k) for k in ("rollout_return","damage_taken","damage_dealt","stock_losses","stock_margin","eligible_periods","intervened_frames","changed_frames")},"paired_delta_vs_control":d}
 return out
def main():
 p=argparse.ArgumentParser();p.add_argument("--runtime",type=Path,required=True);p.add_argument("--brute",type=Path,required=True);p.add_argument("--checkpoint",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--seeds",type=int,default=8);p.add_argument("--seed-base",type=int,default=764200);p.add_argument("--max-frame",type=int,default=1800);a=p.parse_args();install(a.runtime,a.brute);torch.set_num_threads(4)
 seeds=list(range(a.seed_base,a.seed_base+a.seeds));runs={}
 for arm in ARMS:runs[arm]=play_arm(a.runtime,a.checkpoint,arm,seeds,a.max_frame,881700);print(json.dumps({"arm":arm,"seconds":runs[arm]["seconds"],"periods":sum(g["eligible_periods"] for g in runs[arm]["games"])}),flush=True)
 summary=aggregate(runs);gate={}
 for arm in ARMS[1:]:
  q=summary[arm];d=q["paired_delta_vs_control"];gate[arm]=bool(q["common_support_pairs"]>=6 and d["rollout_return"]>=.1 and (d["damage_taken"]<=-5 or d["stock_losses"]<=-.25) and d["stock_losses"]<=0)
 result={"schema":"fox-contact-hitlag-opportunity.v1","checkpoint_sha256":sha(a.checkpoint),"opponent":"Faynt-10M-Base frozen","fresh_seeds":seeds,"stages":"alternating Battlefield/Final Destination; both candidate sides","max_frame":a.max_frame,"intervention":"last two frames of verified received-damage hitlag","runs":runs,"summary":summary,"opportunity_gate":gate,"opportunity":any(gate.values()),"training_started":False}
 a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(result,indent=2,sort_keys=True)+"\n");print(json.dumps({"out":str(a.out),"opportunity":result["opportunity"],"gate":gate,"summary":summary}),flush=True)
if __name__=="__main__":main()
