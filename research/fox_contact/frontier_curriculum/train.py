#!/usr/bin/env python3
"""Automatic reachable-frontier curriculum against frozen Faynt Arena."""
from __future__ import annotations
import argparse,hashlib,json,sys,time
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent; ROOT=HERE.parents[2]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from research.fox_contact.macro_curriculum.policy import ContextMacroPolicy,TACTICS,prior_weights

LEVELS=("spawn","close_5pct","close_20pct","edge30_25pct","edge40_45pct","stock")
STAGES=("BATTLEFIELD","FINAL_DESTINATION")

def digest(a): return hashlib.sha256(np.asarray(a).tobytes()).hexdigest()
def frontier(m):
 if m["max_edge40_percent"]>=45:return 5 if m["stocks_taken"]>0 else 4
 if m["max_edge30_percent"]>=25:return 3
 if m["max_close_percent"]>=20:return 2
 if m["max_close_percent"]>=5:return 1
 return 0
def potential(m):
 return (100*frontier(m)+10*min(m["max_close_percent"]/20,1)+20*min(m["max_edge30_percent"]/25,1)+
         30*min(m["max_edge40_percent"]/45,1)+25*m["stocks_taken"]-.05*m["damage_taken"])

class FrontierBrain:
 def __init__(self,seats,lane_candidate,lane_root,population):
  from farm.common import Brain
  class Impl(Brain):
   def reader(s,port): return lambda gs:gs
   def decide(s,states,frame):
    for i,(lane,port) in enumerate(s.seats):
     if lane not in states:continue
     if frame.fresh[lane] or i not in s.policies:
      p=ContextMacroPolicy(port,3-port,population[lane_candidate[lane]]);p.setup(s.controllers[i]);s.policies[i]=p;s.prev[i]=None
      s.metrics[lane]={"lane":lane,"candidate":int(lane_candidate[lane]),"root":int(lane_root[lane]),"frames":0,
       "damage_dealt":0.,"damage_taken":0.,"stocks_taken":0,"stocks_lost":0,"max_close_percent":0.,
       "max_edge30_percent":0.,"max_edge40_percent":0.,"max_edge_x_at_close":0.}
     gs=states[lane];me,op=gs.players[port],gs.players[3-port];m=s.metrics[lane];old=s.prev[i]
     if old is not None:
      m["damage_dealt"]+=max(float(op.percent)-old[1],0.);m["damage_taken"]+=max(float(me.percent)-old[0],0.)
      m["stocks_taken"]+=max(old[3]-int(op.stock),0);m["stocks_lost"]+=max(old[2]-int(me.stock),0)
     gap=abs(float(op.position.x)-float(me.position.x));edge=abs(float(op.position.x))
     if gap<=25:
      m["max_close_percent"]=max(m["max_close_percent"],float(op.percent));m["max_edge_x_at_close"]=max(m["max_edge_x_at_close"],edge)
      if edge>=30:m["max_edge30_percent"]=max(m["max_edge30_percent"],float(op.percent))
      if edge>=40:m["max_edge40_percent"]=max(m["max_edge40_percent"],float(op.percent))
     s.prev[i]=(float(me.percent),float(op.percent),int(me.stock),int(op.stock));m["frames"]+=1;s.policies[i].step(gs)
  self.impl=Impl(seats,False);self.impl.policies={};self.impl.prev={};self.impl.metrics={}
 def act(self,frame):return self.impl.act(frame)
 @property
 def seats(self):return self.impl.seats
 def report(self):return list(self.impl.metrics.values())

def play(population,roots,seed):
 import melee,melee_sim as msl
 from farm.common import Frame
 from farm.faynt import FayntBrain
 from farm.run import DATA,RING
 from melee_llm.sim.state import SIM_STAGE
 p,r=len(population),len(roots);lanes=p*r;lc=np.repeat(np.arange(p),r);lr=np.tile(np.arange(r),p);ports=np.asarray([roots[j][2] for j in lr])
 env=msl.EnvBatch(batch_size=lanes,length=RING,action_format="raw",data_dir=str(DATA));cfg=[]
 for lane in range(lanes):
  root_seed,stage_name,_=roots[lr[lane]];cfg.append(msl.MatchConfig(stage=SIM_STAGE[melee.Stage[stage_name]],seed=root_seed,max_frame=3600,
   players=tuple(msl.PlayerConfig(melee.Character.FOX.value,controller_port=i) for i in (0,1))))
 env.configure_matches(cfg,env_ids=np.arange(lanes));env.reset_all();cand=FrontierBrain([(i,int(ports[i])) for i in range(lanes)],lc,lr,population)
 faynt=FayntBrain("faynt:10M-Arena,temperature=1",[(i,3-int(ports[i])) for i in range(lanes)],seed=seed,check=False,graph=False)
 active=np.ones(lanes,bool);fresh=np.ones(lanes,bool);has=np.zeros(lanes,bool);inputs=np.zeros(lanes,dtype=env.raw_action_view.dtype)
 try:
  while active.any():
   if env.t>=env.length:env.reset_cursor()
   frame=Frame(env.current_frame,inputs,has,fresh,active,None);raw=env.raw_action_view[env.t]
   for seats,rows in ((cand.seats,cand.act(frame)),(faynt.seats,faynt.act(frame))):
    for (lane,port),row in zip(seats,rows):
     if active[lane]:raw[lane]["players"][port-1]=row
   t=env.t;env.step(active.astype(np.uint8));np.copyto(inputs,raw,where=active);has|=active;fresh[:]=False
   done=active&env.terminal_view[t]["done"].astype(bool);active[done]=False
 finally:env.close()
 metrics=cand.report();summary=[]
 for i in range(p):
  q=[m for m in metrics if m["candidate"]==i]
  for m in q:m["frontier_level"]=frontier(m);m["potential_return"]=potential(m)
  cov={"spawn":len(q),"close_5pct":sum(m["max_close_percent"]>=5 for m in q),
       "close_20pct":sum(m["max_close_percent"]>=20 for m in q),
       "edge30_25pct":sum(m["max_edge30_percent"]>=25 for m in q),
       "edge40_45pct":sum(m["max_edge40_percent"]>=45 for m in q),
       "stock":sum(m["stocks_taken"]>0 and m["max_edge40_percent"]>=45 for m in q)}
  summary.append({"candidate":i,"games":len(q),"coverage":cov,"mean_frontier":float(np.mean([m["frontier_level"] for m in q])),
   "mean_potential_return":float(np.mean([m["potential_return"] for m in q])),"stocks_taken":sum(m["stocks_taken"] for m in q),
   "raw_stock_games":sum(m["stocks_taken"]>0 for m in q),
   "damage_dealt":sum(m["damage_dealt"] for m in q),"damage_taken":sum(m["damage_taken"] for m in q)})
 return {"roots":[{"seed":x[0],"stage":x[1],"port":x[2]} for x in roots],"summary":summary,"games":metrics}

def roots(base,n):return [(base+i,STAGES[i%2],1+i%2) for i in range(n)]
def mutate(w,rng,n,sigma):
 out=[w.copy()]
 for tactic,cols,vals in (("approach",(0,1),(2,2)),("nair",(1,5),(2,2)),("usmash",(2,5),(2,3)),
                          ("grab",(2,6),(2,2)),("shield",(3,7),(2,2))):
  if len(out)>=n:break
  x=w.copy();x[TACTICS.index(tactic),list(cols)]+=vals;out.append(x)
 while len(out)<n:out.append(w+rng.normal(0,sigma,w.shape))
 return out

def main():
 p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);p.add_argument("--population",type=int,default=6);p.add_argument("--generations",type=int,default=3);p.add_argument("--threads",type=int,default=4);p.add_argument("--seed",type=int,default=93268000);a=p.parse_args()
 rng=np.random.default_rng(a.seed);inc=prior_weights();trace=[];dev=roots(93268100,4);t0=time.monotonic()
 baseline=play([inc],dev,a.seed);base_cov=baseline["summary"][0]["coverage"]
 target=next((k for k,name in enumerate(LEVELS[1:],1) if base_cov[name]<len(dev)//2),len(LEVELS)-1)
 for gen in range(a.generations):
  pop=mutate(inc,rng,a.population,.5/(1+.25*gen));ev=play(pop,dev,a.seed+gen+1)
  keys=[(s["coverage"][LEVELS[target]],s["mean_potential_return"],s["stocks_taken"],-s["damage_taken"]) for s in ev["summary"]]
  best=max(range(len(keys)),key=keys.__getitem__);accepted=keys[best]>keys[0]
  if accepted:inc=pop[best].copy()
  trace.append({"generation":gen,"target_level":target,"target_name":LEVELS[target],"best":best,"accepted":accepted,"keys":[list(x) for x in keys],"evaluation":ev})
  achieved=ev["summary"][best]["coverage"][LEVELS[target]]
  if achieved>=len(dev)//2 and target<len(LEVELS)-1:target+=1
  print(gen,LEVELS[target],best,accepted,flush=True)
 hold=play([prior_weights(),inc],roots(93269100,8),a.seed+999)
 out={"schema":"fox_contact_frontier_curriculum.v1","opponent":"frozen Faynt-10M-Arena","levels":LEVELS,
  "root_policy":{"initial_sha256":digest(prior_weights()),"champion_sha256":digest(inc)},"baseline_dev":baseline,"trace":trace,
  "holdout":hold,"config":{"population":a.population,"generations":a.generations,"dev_seeds":[x[0] for x in dev],"holdout_seeds":[93269100+i for i in range(8)],
   "selection":"coverage at automatic next frontier, then potential return, stocks, negative damage taken","opponent_actions_as_labels":False},"seconds":time.monotonic()-t0,
  "champion_weights":inc.tolist()}
 a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(out,indent=2,sort_keys=True)+"\n");print(json.dumps(hold["summary"],sort_keys=True))
if __name__=="__main__":main()
