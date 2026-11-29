#!/usr/bin/env python3
"""Fresh natural-root evaluation of conversion-Q versus frozen backbone."""
import argparse,json,sys
from pathlib import Path
import numpy as np, torch

def main():
    p=argparse.ArgumentParser(); p.add_argument("--repo",type=Path,required=True); p.add_argument("--source",type=Path,required=True)
    p.add_argument("--brute",type=Path,required=True); p.add_argument("--own-checkpoint",type=Path,required=True)
    p.add_argument("--approach-model",type=Path,required=True); p.add_argument("--conversion-model",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True); p.add_argument("--threads",type=int,default=4); a=p.parse_args()
    sys.path.insert(0,str(a.repo)); sys.path.insert(0,str(a.source/"train")); sys.path.insert(0,str(a.brute))
    from research.fox_contact.approach_q.train import play_population
    approach=json.loads(a.approach_model.read_text()); conversion=json.loads(a.conversion_model.read_text()); torch.set_num_threads(a.threads)
    labels=[]; seeds=[]; stages=[]; sides=[]; conv=[]; learned=[]
    for rep in range(4):
        for side in (0,1):
            for q in (True,False):
                labels.append("approach_q"); seeds.append(81265100+rep); stages.append((31,32)[rep%2]); sides.append(side)
                conv.append("conversion_q" if q else "backbone"); learned.append(q)
    rows,counts,seconds=play_population(a.source,a.own_checkpoint,labels,seeds,stages,sides,3600,81265999,
        approach["weights"],[True]*len(labels),[True]*len(labels),conv,conversion["weights"])
    for r,q in zip(rows,learned): r["learned_conversion"]=q
    def agg(flag):
        x=[r for r in rows if r["learned_conversion"]==flag]; triggers=sum(r["conversion_triggers"] for r in x)
        return {"games":len(x),"games_covered":sum(r["conversion_triggers"]>0 for r in x),"triggers":triggers,
                "stocks_taken":sum(r["stocks_taken"] for r in x),"conversion_stocks_90f":sum(r["conversion_stocks_90f"] for r in x),
                "counter_damage_90f":sum(r["conversion_counter_damage_90f"] for r in x),
                "counter_damage_per_trigger":sum(r["conversion_counter_damage_90f"] for r in x)/max(triggers,1),
                "damage_dealt":sum(r["damage_dealt"] for r in x),"damage_taken":sum(r["damage_taken"] for r in x)}
    out={"schema":"fox_contact_conversion_q_eval.v1","fresh_natural_seeds":[81265100,81265101,81265102,81265103],
         "conversion_q":agg(True),"backbone":agg(False),"selector_counts":counts,"seconds":seconds,"rows":rows}
    a.out.write_text(json.dumps(out,indent=2,sort_keys=True)+"\n"); print(json.dumps(out|{"rows":None},sort_keys=True))
if __name__=="__main__": main()
