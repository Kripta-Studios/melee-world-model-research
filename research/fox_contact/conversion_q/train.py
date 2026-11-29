#!/usr/bin/env python3
"""Train contextual finishers from fresh natural roots against frozen Faynt."""
import argparse, json, os, sys
from pathlib import Path
import numpy as np, torch

ARMS=("backbone","usmash","shine","bair","uair","edge_bair")
FEATURES=("bias","opponent_high_percent","opponent_near_edge","opponent_vertical")

def fit(rows,ridge=.5):
    out={}
    for arm in ARMS[1:]:
        q=[r for r in rows if r["conversion_arm"]==arm]
        x=np.asarray([r["conversion_context_mean"] for r in q]); y=np.asarray([r["conversion_return"] for r in q])
        out[arm]=np.linalg.solve(x.T@x+ridge*np.eye(4),x.T@y).tolist()
    return out

def main():
    p=argparse.ArgumentParser(); p.add_argument("--repo",type=Path,required=True); p.add_argument("--source",type=Path,required=True)
    p.add_argument("--brute",type=Path,required=True); p.add_argument("--own-checkpoint",type=Path,required=True)
    p.add_argument("--approach-model",type=Path,required=True); p.add_argument("--out",type=Path,required=True)
    p.add_argument("--threads",type=int,default=4); a=p.parse_args()
    sys.path.insert(0,str(a.repo)); sys.path.insert(0,str(a.source/"train")); sys.path.insert(0,str(a.brute))
    from research.fox_contact.approach_q.train import play_population
    model=json.loads(a.approach_model.read_text()); torch.set_num_threads(a.threads)
    labels=[]; seeds=[]; stages=[]; sides=[]; conv=[]
    for rep in range(3):
        for side in (0,1):
            for arm in ARMS:
                labels.append("approach_q"); seeds.append(81264100+rep); stages.append((31,32)[rep%2]); sides.append(side); conv.append(arm)
    rows,counts,seconds=play_population(a.source,a.own_checkpoint,labels,seeds,stages,sides,3600,81264999,
        model["weights"],[True]*len(labels),[True]*len(labels),conv)
    for r,arm in zip(rows,conv):
        r["conversion_arm"]=arm
        r["conversion_return"]=(50*r["conversion_stocks_90f"]+10*r["stocks_taken"]+
                                 .1*r["damage_dealt"]-.2*r["conversion_counter_damage_90f"])
    out={"schema":"fox_contact_conversion_q_train.v1","features":FEATURES,"arms":ARMS,
         "natural_seeds":[81264100,81264101,81264102],"weights":fit(rows),"rows":rows,
         "selector_counts":counts,"seconds":seconds,
         "reward":"50*conversion_stocks_90f + 10*stocks_taken + .1*damage_dealt - .2*counter_damage_90f"}
    a.out.write_text(json.dumps(out,indent=2,sort_keys=True)+"\n"); print(json.dumps({"seconds":seconds,"triggers":sum(r['conversion_triggers'] for r in rows),"stocks":sum(r['stocks_taken'] for r in rows)},sort_keys=True))
if __name__=="__main__": main()
