#!/usr/bin/env python3
"""Fresh-seed evaluation for a frozen preemptive-Q model."""
import argparse,json,os,sys
from pathlib import Path
import torch
from train import aggregate,run

def main():
 p=argparse.ArgumentParser();p.add_argument("--repo",type=Path,required=True);p.add_argument("--source",type=Path,required=True);p.add_argument("--brute",type=Path,required=True);p.add_argument("--own-checkpoint",type=Path,required=True);p.add_argument("--model",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--threads",type=int,default=4);a=p.parse_args()
 for q in (a.source/"train",a.brute,a.repo/"ops"/"mac"):
  if str(q) not in sys.path:sys.path.insert(0,str(q))
 os.environ.setdefault("MSL_CORE_LIBRARY",str(a.brute/"build/melee_core/python-release/libmelee_core.so"));os.environ.setdefault("MSL_DATA_DIR",str(a.repo/"msl-data"));os.environ["FARM_FAYNT_DEVICE"]="cpu";os.environ["FARM_FAYNT_THREADS"]=str(a.threads);os.environ["FARM_FAYNT_WEIGHTS"]=str(a.source/"vendor"/"Faynt-Tournament"/"weights");import faynt_backend_override;torch.set_num_threads(a.threads)
 model=json.loads(a.model.read_text());labels=[];seeds=[];stages=[];sides=[]
 for rep in range(4):
  for side in (0,1):
   for label in ("q","backbone"):labels.append(label);seeds.append(98900+rep);stages.append((31,32)[rep%2]);sides.append(side)
 rows,counts,seconds=run(a.source,a.own_checkpoint,labels,seeds,stages,sides,2400,99699,model["weights"]);cand,ctrl=aggregate(rows,"q"),aggregate(rows,"backbone")
 result={"schema":"fox_contact_preemptive_q_eval.v1","fresh_seeds":list(range(98900,98904)),"candidate":cand,"control":ctrl,"rows":rows,"counts":counts,"seconds":seconds,
  "decision_rule":"GO requires >=10 candidate opportunities, >=5pp interruption-rate lift, no stock-survival regression, and no own-opening regression",
  "decision":"GO" if cand["opportunities"]>=10 and cand["interruption_rate"]>=ctrl["interruption_rate"]+.05 and cand["candidate_stocks_remaining"]>=ctrl["candidate_stocks_remaining"] and cand["own_openings"]>=ctrl["own_openings"] else "NO_GO"}
 a.out.write_text(json.dumps(result,indent=2,sort_keys=True)+"\n");print(json.dumps({"candidate":cand,"control":ctrl,"counts":counts,"decision":result["decision"],"seconds":seconds},sort_keys=True))
if __name__=="__main__":main()
