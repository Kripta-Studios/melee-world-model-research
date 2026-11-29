#!/usr/bin/env python3
"""High-percent Arena support using frozen own macro-prior natural prefixes."""
import argparse,hashlib,json,sys,time
from pathlib import Path
import numpy as np, torch
from run import branch_action

ARMS=("backbone","usmash","shine","bair","edge_bair","wait_bair","wait_shine","shine_bair","bair_shine")

def one(source,weights,seed,port,arm,root_target,max_prefix=7200,horizon=240):
 import melee,melee_sim as msl
 from farm.common import Frame
 from farm.faynt import FayntBrain
 from farm.run import DATA,RING
 from melee_llm.sim.state import SIM_STAGE
 from research.fox_contact.macro_curriculum.train import CandidateBrain
 env=msl.EnvBatch(batch_size=1,length=RING,action_format="raw",data_dir=str(DATA))
 env.configure_matches([msl.MatchConfig(stage=SIM_STAGE[melee.Stage.BATTLEFIELD],seed=seed,max_frame=max_prefix+horizon+30,
  players=tuple(msl.PlayerConfig(melee.Character.FOX.value,controller_port=i) for i in (0,1)))],env_ids=np.array([0])); env.reset_all()
 cand=CandidateBrain([(0,port)],np.array([0]),[weights]); faynt=FayntBrain("faynt:10M-Arena,temperature=1",[(0,3-port)],seed=seed*1009+991,check=False,graph=False)
 active=np.ones(1,bool); fresh=np.ones(1,bool); has=np.zeros(1,bool); inputs=np.zeros(1,dtype=env.raw_action_view.dtype)
 prefix=hashlib.sha256(); root=None; branch_frames=0; dealt=[0.,0.]; taken=[0.,0.]; kos=[False,False]; root_stocks=None
 try:
  for _ in range(max_prefix+horizon+900):
   if env.t>=env.length: env.reset_cursor()
   obs=env.current_frame; slots={int(s["source_player"]):s for s in obs[0]["slots"] if s["source_player"]<2}
   me,opp=slots[port-1],slots[2-port]; gap=abs(float(opp["pos_x"]-me["pos_x"])); frame_id=int(obs[0]["frame_id"])
   opportunity=(gap<=25 and float(opp["percent"])>=45 and abs(float(opp["pos_x"]))>=40 and float(opp["pos_y"])<30 and float(me["pos_y"])>-4)
   if root is None and opportunity and (root_target is None or frame_id==root_target):
    root={"frame":frame_id,"candidate_percent":float(me["percent"]),"opponent_percent":float(opp["percent"]),
          "candidate_stocks":int(me["stocks"]),"opponent_stocks":int(opp["stocks"]),"gap":gap,
          "opponent_x":float(opp["pos_x"]),"opponent_y":float(opp["pos_y"])}; root_stocks=int(opp["stocks"])
    if root_target is None: return {"root":root,"prefix_sha256":prefix.hexdigest()}
   frame=Frame(obs,inputs,has,fresh,active,None); raw=env.raw_action_view[env.t]
   for seats,rows in ((cand.seats,cand.act(frame)),(faynt.seats,faynt.act(frame))):
    for (_,p),row in zip(seats,rows): raw[0]["players"][p-1]=row
   if root is not None and arm!="backbone": raw[0]["players"][port-1]=branch_action(raw[0]["players"][port-1],arm,branch_frames,float(opp["pos_x"]-me["pos_x"]))
   if root is None: prefix.update(obs[0].tobytes()); prefix.update(raw[0].tobytes())
   before=(float(me["percent"]),float(opp["percent"]),int(opp["stocks"])); t=env.t; env.step(np.ones(1,np.uint8)); np.copyto(inputs,raw); has[:]=True; fresh[:]=False
   now={int(s["source_player"]):s for s in env.current_frame[0]["slots"] if s["source_player"]<2}; nm,no=now[port-1],now[2-port]
   if root is not None:
    branch_frames+=1; dd=max(float(no["percent"])-before[1],0.); dt=max(float(nm["percent"])-before[0],0.)
    if branch_frames<=180: dealt[0]+=dd; taken[0]+=dt; kos[0]|=int(no["stocks"])<root_stocks
    dealt[1]+=dd; taken[1]+=dt; kos[1]|=int(no["stocks"])<root_stocks
    if branch_frames>=horizon or bool(env.terminal_view[t]["done"][0]):
     return {"root":root,"prefix_sha256":prefix.hexdigest(),"arm":arm,"frames":branch_frames,"ko_by_180":kos[0],"ko_by_240":kos[1],
             "damage_dealt_180":dealt[0],"damage_taken_180":taken[0],"damage_dealt_240":dealt[1],"damage_taken_240":taken[1],"final_opponent_stocks":int(no["stocks"])}
   if bool(env.terminal_view[t]["done"][0]): break
  return {"root":None,"prefix_sha256":prefix.hexdigest(),"reason":"no_natural_high_edge_opportunity"}
 finally: env.close()

def main():
 p=argparse.ArgumentParser(); p.add_argument("--repo",type=Path,required=True); p.add_argument("--source",type=Path,required=True); p.add_argument("--brute",type=Path,required=True); p.add_argument("--out",type=Path,required=True); p.add_argument("--threads",type=int,default=4); a=p.parse_args()
 for q in (a.repo,a.source/"train",a.brute): sys.path.insert(0,str(q))
 from research.fox_contact.macro_curriculum.policy import prior_weights
 torch.set_num_threads(a.threads); weights=prior_weights(); seeds=[91267200,91267201,91267202,91267203,91267204,91267205]; groups=[]; rows=[]; t0=time.monotonic()
 for j,seed in enumerate(seeds):
  port=1+j%2; d=one(a.source,weights,seed,port,"backbone",None)
  if d["root"] is None: groups.append({"seed":seed,"candidate_port":port,"root_found":False,"reason":d["reason"]}); continue
  b=[]
  for arm in ARMS:
   x=one(a.source,weights,seed,port,arm,d["root"]["frame"])
   if x["prefix_sha256"]!=d["prefix_sha256"]: raise RuntimeError(f"prefix mismatch {seed} {arm}")
   rows.append({"seed":seed,"candidate_port":port,**x}); b.append(x)
  groups.append({"seed":seed,"candidate_port":port,"root_found":True,"root":d["root"],"prefix_sha256":d["prefix_sha256"],"arms_tested":len(b),
   "ko_possible_180":any(x["ko_by_180"] for x in b),"ko_possible_240":any(x["ko_by_240"] for x in b),
   "ko_arms_240":[x["arm"] for x in b if x["ko_by_240"]],"hit_confirmed_ko_arms_240":[x["arm"] for x in b if x["ko_by_240"] and x["damage_dealt_240"]>0]})
 found=[g for g in groups if g["root_found"]]
 out={"schema":"fox_contact_ko_support_arena_high_macro_prior.v1","opponent":"10M-Arena","prefix_policy":"own macro_curriculum prior_weights frozen",
  "prefix_policy_sha256":hashlib.sha256(weights.tobytes()).hexdigest(),"natural_seed_attempts":seeds,
  "root_definition":"gap<=25, opponent_percent>=45, abs(opponent_x)>=40, opponent_y<30, candidate_y>-4","arms":ARMS,
  "equal_arm_coverage_required":True,"groups":groups,"rows":rows,"summary":{"attempted_games":6,"roots_found":len(found),
   "roots_with_all_arms":sum(g["arms_tested"]==len(ARMS) for g in found),"ko_possible_180":sum(g["ko_possible_180"] for g in found),
   "ko_possible_240":sum(g["ko_possible_240"] for g in found),"hit_confirmed_ko_roots_240":sum(bool(g["hit_confirmed_ko_arms_240"]) for g in found)},
  "exactness":"full deterministic prefix replay; SHA equal across all arms","seconds":time.monotonic()-t0}
 a.out.write_text(json.dumps(out,indent=2,sort_keys=True)+"\n"); print(json.dumps(out["summary"],sort_keys=True))
if __name__=="__main__": main()
