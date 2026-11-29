#!/usr/bin/env python3
"""Fresh paired evaluation of learned approach-Q against ground-entry control."""
import argparse, json, os, sys
from pathlib import Path
import numpy as np
import torch
from train import play_population

def main():
    p=argparse.ArgumentParser(); p.add_argument("--repo",type=Path,required=True); p.add_argument("--source",type=Path,required=True)
    p.add_argument("--brute",type=Path,required=True); p.add_argument("--own-checkpoint",type=Path,required=True)
    p.add_argument("--model",type=Path,required=True); p.add_argument("--out",type=Path,required=True)
    p.add_argument("--max-frame",type=int,default=1200); p.add_argument("--threads",type=int,default=4)
    p.add_argument("--seed-base",type=int,default=71262100)
    a=p.parse_args(); model=json.loads(a.model.read_text())
    for q in (a.source/"train",a.brute,a.repo/"ops"/"mac"):
        if str(q) not in sys.path: sys.path.insert(0,str(q))
    os.environ.setdefault("MSL_CORE_LIBRARY",str(a.brute/"build/melee_core/python-release/libmelee_core.so"))
    torch.set_num_threads(a.threads)
    arms=[]; seeds=[]; stages=[]; sides=[]; qmask=[]
    for rep in range(2):
        for side in (0,1):
            for learned in (True,False):
                arms.append("approach_q" if learned else "ground"); seeds.append(a.seed_base+rep)
                stages.append((31,32)[rep]); sides.append(side); qmask.append(learned)
    rows,counts,seconds=play_population(a.source,a.own_checkpoint,arms,seeds,stages,sides,a.max_frame,
                                        71262999,model["weights"],qmask)
    for r,m in zip(rows,qmask): r["learned"]=m
    def agg(m):
        q=[r for r in rows if r["learned"]==m]
        return {"games":len(q),"safe_close_openings":sum(r["safe_close_openings"] for r in q),
                "stocks_taken":sum(r["stocks_taken"] for r in q),"damage_dealt":sum(r["damage_dealt"] for r in q),
                "damage_taken":sum(r["damage_taken"] for r in q),"mean_return":float(np.mean([r["return"] for r in q]))}
    out={"schema":"fox_contact_approach_q_eval.v1","fresh_seeds":[a.seed_base,a.seed_base+1],
         "candidate":agg(True),"ground_control":agg(False),"selector_counts":counts,"seconds":seconds,"rows":rows}
    a.out.write_text(json.dumps(out,indent=2,sort_keys=True)+"\n"); print(json.dumps(out|{"rows":None},sort_keys=True))
if __name__=="__main__": main()
