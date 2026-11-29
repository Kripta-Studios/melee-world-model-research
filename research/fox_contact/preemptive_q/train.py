#!/usr/bin/env python3
"""Causal pre-contact response selector against frozen Faynt Arena."""
from __future__ import annotations
import argparse, hashlib, json, os, sys, time
from collections import Counter
from pathlib import Path
import numpy as np
import torch

ARMS=("backbone","shield","jump_retreat","retreat","shine","grab")
FEATURES=("bias","gap","closing","dy","own_toward_speed","opp_airborne","near_edge")
A,B,X,Z=0x0100,0x0200,0x0400,0x0010


def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()


def context(frame,side):
    me,op=frame[side]["me"],frame[side]["opp"]
    dx=float(op["pos"][0]-me["pos"][0]);sgn=1 if dx>=0 else -1
    closing=-sgn*float(op["vel"][0]-me["vel"][0])
    return np.asarray((1.,np.clip((abs(dx)-24)/6,-1,1),np.clip(closing/3,-1,1),
      np.clip(float(op["pos"][1]-me["pos"][1])/10,-1,1),np.clip(sgn*float(me["vel"][0])/3,-1,1),
      float(op["airborne"]),float(abs(float(me["pos"][0]))>45)),np.float64)


def opportunity(frame,side):
    me,op=frame[side]["me"],frame[side]["opp"]
    dx=float(op["pos"][0]-me["pos"][0]);gap=abs(dx);sgn=1 if dx>=0 else -1
    closing=-sgn*float(op["vel"][0]-me["vel"][0])
    facing_toward=bool(op["facing"])==(dx<0)
    # Choose at the preceding grounded locomotion decision, not at the <=18
    # contact crossing or after an attack has become visible.  Airborne states
    # remain entirely on the backbone.
    return (not bool(me["airborne"]) and 14<=int(me["action"])<=23 and
            int(me["hitstun"])==0 and int(me["hitlag"])==0 and
            15<gap<=28 and abs(float(op["pos"][1]-me["pos"][1]))<10 and facing_toward and closing>.05)


class Selector:
    def __init__(self,labels,sides,weights=None,margin=.2):
        self.labels=list(labels);self.sides=np.asarray(sides);self.weights=weights;self.margin=margin
        n=len(labels);self.remaining=np.zeros(n,int);self.phase=np.zeros(n,int);self.cooldown=np.zeros(n,int)
        self.current=["backbone"]*n;self.just=np.zeros(n,bool);self.triggers=np.zeros(n,int)
        self.context_sum=np.zeros((n,len(FEATURES)));self.counts=Counter()
    def apply(self,frames,raw,active):
        out=raw.copy();self.just[:]=False;self.cooldown=np.maximum(self.cooldown-active,0)
        for i in np.flatnonzero(active):
            side=int(self.sides[i])
            if self.remaining[i]==0 and self.cooldown[i]==0 and opportunity(frames[i],side):
                x=context(frames[i],side);label=self.labels[i]
                if label=="q":
                    score={a:float(np.asarray(w)@x) for a,w in self.weights.items()};best=max(score,key=score.get)
                    label=best if score[best]>=score["backbone"]+self.margin else "backbone"
                self.current[i]=label;self.remaining[i]=10;self.phase[i]=0;self.cooldown[i]=45
                self.just[i]=True;self.triggers[i]+=1;self.context_sum[i]+=x;self.counts[label]+=1
            if self.remaining[i]==0 or self.current[i]=="backbone": continue
            me,op=frames[i,side]["me"],frames[i,side]["opp"]
            dx=float(op["pos"][0]-me["pos"][0]);toward=80 if dx>=0 else -80;away=-toward;p=self.phase[i]
            row=out[i];row["buttons"]=0;row["main_x"]=row["main_y"]=row["c_x"]=row["c_y"]=0;row["l"]=row["r"]=0
            arm=self.current[i]
            if arm=="shield": row["l"]=np.uint8(150 if p<8 else 0)
            elif arm=="jump_retreat": row["main_x"]=np.int8(away);row["buttons"]=np.uint16(X if p<2 else 0)
            elif arm=="retreat": row["main_x"]=np.int8(away)
            elif arm=="shine": row["main_y"]=np.int8(-80 if p<3 else 0);row["buttons"]=np.uint16(B if p<2 else (X if 4<=p<6 else 0))
            elif arm=="grab": row["main_x"]=np.int8(toward);row["buttons"]=np.uint16(Z if p<2 else 0)
            self.phase[i]+=1;self.remaining[i]-=1
        return out


def run(source,checkpoint,labels,seeds,stages,sides,max_frame,policy_seed,weights=None):
    from meleebot.model import load
    from meleebot.rl import env as E
    from meleebot.rl.env import SelfPlay,to_inputs
    from meleebot.rl.policy import Actor
    from meleebot.schema import CHARACTERS
    from farm.common import Frame
    import farm.faynt as faynt_module
    import faynt_backend_override
    faynt_backend_override._install(faynt_module)
    FayntBrain=faynt_module.FayntBrain
    faynt_module.WEIGHTS=source/"vendor"/"Faynt-Tournament"/"weights"
    n=len(labels);fox=CHARACTERS.index("FOX")
    class Fixed(SelfPlay):
      def _configure(self,ids):
       configs=[]
       for lane0 in ids:
        lane=int(lane0);self._next_stage[lane]=E.fe.STAGE_INDEX[int(stages[lane])];self._next_chars[lane]=(fox,fox);self.games+=1
        configs.append(self.msl.MatchConfig(stage=int(stages[lane]),seed=int(seeds[lane]),max_frame=self.max_frame,
          players=tuple(self.msl.PlayerConfig(int(E.INTERNAL[fox]),controller_port=p) for p in range(2))))
       self.env.configure_matches(configs,env_ids=np.asarray(ids))
    torch.manual_seed(policy_seed);np.random.seed(policy_seed);model,ck=load(checkpoint,"cpu");model.eval().requires_grad_(False)
    env=Fixed(n,seed=0,max_frame=max_frame);actors=[]
    for side in (0,1):
      idx=np.asarray([i for i,s in enumerate(sides) if s==side])
      if len(idx):actors.append(Actor(model,ck,idx,side,delay=0,rank="UNKNOWN",win=None,temperature=1.,device="cpu",graphs=False))
    faynt=FayntBrain("faynt:10M-Arena,temperature=1",[(i,2 if sides[i]==0 else 1) for i in range(n)],seed=policy_seed+701,check=False,graph=False)
    inputs=np.zeros((n,2),env.env.raw_action_view.dtype["players"].base);previous=np.zeros(n,dtype=env.env.raw_action_view.dtype)
    frames,frame_id=env.frames.copy(),env.frame_id.copy();last=np.zeros(n,bool);finished=np.zeros(n,bool);has=np.zeros(n,bool)
    sel=Selector(labels,sides,weights);dealt=np.zeros(n);taken=np.zeros(n);own_open=np.zeros(n,int);interrupted=np.zeros(n,int);threat_hit=np.zeros(n,int)
    pending=np.zeros(n,int);pending_done=np.ones(n,bool);terminal=[None]*n;t0=time.monotonic()
    try:
      while not finished.all():
       start=frame_id==0;active=(frame_id>=0)&~last&~finished;own=np.zeros(n,dtype=inputs.dtype)
       for actor in actors:
        idx,side=actor.idx,actor.side;chars=env.chars[idx] if side==0 else env.chars[idx,::-1]
        own[idx]=to_inputs(actor.act(actor.tokens(frames[idx,side],start[idx],chars,env.stage[idx]),start[idx],active[idx]),actor.centers,np.zeros(len(idx),dtype=inputs.dtype))
       chosen=sel.apply(frames,own,active)
       for i,side in enumerate(sides):inputs[i,side]=chosen[i]
       ff=Frame(env.env.current_frame,previous,has,start,~finished);rival=faynt.act(ff)
       for j,(lane,port) in enumerate(faynt.seats):
        if not finished[lane]:inputs[lane,port-1]=rival[j]
       before=frames.copy();out,done,_=env.step(inputs);frames=out.copy()
       for i in np.flatnonzero(active):
        if sel.just[i]:pending[i]=45;pending_done[i]=False
        side=sides[i];old,new=before[i,side],frames[i,side]
        dd=max(float(new["opp"]["percent"])-float(old["opp"]["percent"]),0);dt=max(float(new["me"]["percent"])-float(old["me"]["percent"]),0)
        dealt[i]+=dd;taken[i]+=dt
        if dd>0 and dt==0:own_open[i]+=1
        if pending[i]>0 and not pending_done[i] and (dd>0 or dt>0):
         if dd>0 and dt==0:interrupted[i]+=1
         if dt>0:threat_hit[i]+=1
         pending_done[i]=True
        pending[i]=max(pending[i]-1,0)
       previous["players"][:,:2]=inputs;has|=~finished
       for i in np.flatnonzero(done&~finished):
        side=sides[i];f=frames[i,side];terminal[i]={"candidate_stocks":int(f["me"]["stocks"]),"opponent_stocks":int(f["opp"]["stocks"]),"frame":int(frame_id[i])};finished[i]=True
       last,frame_id=done,env.frame_id.copy()
    finally:env.close()
    rows=[]
    for i,label in enumerate(labels):
      trig=max(int(sel.triggers[i]),1);reward=3*interrupted[i]-2*threat_hit[i]+.02*(dealt[i]-taken[i])+.5*own_open[i]+2*(terminal[i]["candidate_stocks"]-terminal[i]["opponent_stocks"])
      rows.append({"arm":label,"seed":int(seeds[i]),"stage":int(stages[i]),"side":int(sides[i]),"opportunities":int(sel.triggers[i]),
       "context_mean":(sel.context_sum[i]/trig).tolist(),"interruptions":int(interrupted[i]),"interruption_rate":float(interrupted[i]/trig),
       "threat_hits":int(threat_hit[i]),"own_openings":int(own_open[i]),"damage_dealt":float(dealt[i]),"damage_taken":float(taken[i]),
       "return":float(reward),"terminal":terminal[i]})
    return rows,dict(sel.counts),time.monotonic()-t0


def fit(rows,ridge=.5):
    out={}
    for arm in ARMS:
      part=[r for r in rows if r["arm"]==arm and r["opportunities"]>0];x=np.asarray([r["context_mean"] for r in part]);y=np.asarray([r["return"] for r in part])
      out[arm]=(np.linalg.solve(x.T@x+ridge*np.eye(len(FEATURES)),x.T@y) if len(part) else np.zeros(len(FEATURES))).tolist()
    return out


def aggregate(rows,label):
    q=[r for r in rows if r["arm"]==label];opp=sum(r["opportunities"] for r in q)
    return {"games":len(q),"opportunities":opp,"interruptions":sum(r["interruptions"] for r in q),
      "interruption_rate":sum(r["interruptions"] for r in q)/max(opp,1),"own_openings":sum(r["own_openings"] for r in q),
      "damage_dealt":sum(r["damage_dealt"] for r in q),"damage_taken":sum(r["damage_taken"] for r in q),
      "candidate_stocks_remaining":sum(r["terminal"]["candidate_stocks"] for r in q)}


def main():
 p=argparse.ArgumentParser();p.add_argument("--repo",type=Path,required=True);p.add_argument("--source",type=Path,required=True);p.add_argument("--brute",type=Path,required=True);p.add_argument("--own-checkpoint",type=Path,required=True);p.add_argument("--out-dir",type=Path,required=True);p.add_argument("--threads",type=int,default=4);a=p.parse_args()
 for q in (a.source/"train",a.brute,a.repo/"ops"/"mac"):
  if str(q) not in sys.path:sys.path.insert(0,str(q))
 os.environ.setdefault("MSL_CORE_LIBRARY",str(a.brute/"build/melee_core/python-release/libmelee_core.so"));os.environ.setdefault("MSL_DATA_DIR",str(a.repo/"msl-data"));os.environ["FARM_FAYNT_DEVICE"]="cpu";os.environ["FARM_FAYNT_THREADS"]=str(a.threads);os.environ["FARM_FAYNT_WEIGHTS"]=str(a.source/"vendor"/"Faynt-Tournament"/"weights");import faynt_backend_override;torch.set_num_threads(a.threads)
 a.out_dir.mkdir(parents=True,exist_ok=False);labels=[];seeds=[];stages=[];sides=[]
 for rep in range(10):
  for side in (0,1):
   for arm in ARMS:labels.append(arm);seeds.append(98600+rep);stages.append((31,32)[rep%2]);sides.append(side)
 rows,counts,seconds=run(a.source,a.own_checkpoint,labels,seeds,stages,sides,1200,99599);weights=fit(rows)
 train={"schema":"fox_contact_preemptive_q_train.v1","features":FEATURES,"arms":ARMS,"causal_guard":"features use present/past public state only; no opponent controller or opponent action id","weights":weights,"rows":rows,"counts":counts,"seconds":seconds}
 (a.out_dir/"train.json").write_text(json.dumps(train,indent=2,sort_keys=True)+"\n")
 labels=[];seeds=[];stages=[];sides=[]
 for rep in range(4):
  for side in (0,1):
   for label in ("q","backbone"):labels.append(label);seeds.append(98900+rep);stages.append((31,32)[rep%2]);sides.append(side)
 ev,counts,seconds=run(a.source,a.own_checkpoint,labels,seeds,stages,sides,2400,99699,weights)
 cand,ctrl=aggregate(ev,"q"),aggregate(ev,"backbone")
 result={"schema":"fox_contact_preemptive_q_eval.v1","fresh_seeds":list(range(98900,98904)),"candidate":cand,"control":ctrl,"rows":ev,"counts":counts,"seconds":seconds,
  "decision_rule":"GO requires >=10 candidate opportunities, >=5pp interruption-rate lift, no stock-survival regression, and no own-opening regression",
  "decision":"GO" if cand["opportunities"]>=10 and cand["interruption_rate"]>=ctrl["interruption_rate"]+.05 and cand["candidate_stocks_remaining"]>=ctrl["candidate_stocks_remaining"] and cand["own_openings"]>=ctrl["own_openings"] else "NO_GO"}
 (a.out_dir/"evaluation.json").write_text(json.dumps(result,indent=2,sort_keys=True)+"\n");print(json.dumps({"train_seconds":train["seconds"],"evaluation_seconds":seconds,"candidate":result["candidate"],"control":result["control"],"decision":result["decision"]},sort_keys=True))
if __name__=="__main__":main()
