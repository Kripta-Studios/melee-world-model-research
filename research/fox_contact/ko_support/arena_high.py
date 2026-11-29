#!/usr/bin/env python3
"""Arena-only KO support at natural high-percent edge roots with equal arm richness."""
import argparse,json,sys,time
from pathlib import Path
import torch
from run import run_one,sha

ARMS=("backbone","usmash","shine","bair","edge_bair","wait_bair","wait_shine","shine_bair","bair_shine")
def main():
 p=argparse.ArgumentParser(); p.add_argument("--repo",type=Path,required=True); p.add_argument("--source",type=Path,required=True)
 p.add_argument("--brute",type=Path,required=True); p.add_argument("--checkpoint",type=Path,required=True)
 p.add_argument("--approach-model",type=Path,required=True); p.add_argument("--out",type=Path,required=True); p.add_argument("--threads",type=int,default=4); a=p.parse_args()
 for q in (a.repo,a.source/"train",a.brute): sys.path.insert(0,str(q))
 torch.set_num_threads(a.threads); approach=json.loads(a.approach_model.read_text()); groups=[]; rows=[]; t0=time.monotonic()
 seeds=[91267100,91267101,91267102,91267103,91267104,91267105]
 for j,seed in enumerate(seeds):
  side=j%2; d=run_one(a.source,a.checkpoint,approach["weights"],"10M-Arena",seed,side,"backbone",None,7200,240,"high_edge")
  if d["root"] is None:
   groups.append({"seed":seed,"candidate_side":side,"root_found":False,"reason":d["reason"]}); continue
  branches=[]
  for arm in ARMS:
   x=run_one(a.source,a.checkpoint,approach["weights"],"10M-Arena",seed,side,arm,d["root"]["frame"],7200,240,"high_edge")
   if x["prefix_sha256"]!=d["prefix_sha256"]: raise RuntimeError(f"prefix mismatch {seed} {arm}")
   rows.append({"seed":seed,"candidate_side":side,**x}); branches.append(x)
  groups.append({"seed":seed,"candidate_side":side,"root_found":True,"root":d["root"],"prefix_sha256":d["prefix_sha256"],
   "arms_tested":len(branches),"ko_possible_180":any(x["ko_by_180"] for x in branches),
   "ko_possible_240":any(x["ko_by_240"] for x in branches),"ko_arms_240":[x["arm"] for x in branches if x["ko_by_240"]],
   "hit_confirmed_ko_arms_240":[x["arm"] for x in branches if x["ko_by_240"] and x["damage_dealt_240"]>0]})
 found=[g for g in groups if g["root_found"]]
 out={"schema":"fox_contact_ko_support_arena_high.v1","opponent":"10M-Arena","natural_seed_attempts":seeds,
  "root_definition":"gap<=25, opponent_percent>=45, abs(opponent_x)>=40, opponent_y<30, candidate_y>-4",
  "arms":ARMS,"equal_arm_coverage_required":True,"groups":groups,"rows":rows,
  "summary":{"attempted_games":len(seeds),"roots_found":len(found),"roots_with_all_arms":sum(g["arms_tested"]==len(ARMS) for g in found),
   "ko_possible_180":sum(g["ko_possible_180"] for g in found),"ko_possible_240":sum(g["ko_possible_240"] for g in found),
   "hit_confirmed_ko_roots_240":sum(bool(g["hit_confirmed_ko_arms_240"]) for g in found)},
  "exactness":"full deterministic prefix replay; per-root SHA must match all arms; external Faynt cache/RNG restarted identically",
  "seconds":time.monotonic()-t0,"candidate_checkpoint_sha256":sha(a.checkpoint),"approach_policy_sha256":sha(a.approach_model)}
 a.out.write_text(json.dumps(out,indent=2,sort_keys=True)+"\n"); print(json.dumps(out["summary"],sort_keys=True))
if __name__=="__main__": main()
