#!/usr/bin/env python3
"""Execute the frozen post-contact safety preregistration."""
import argparse, json, os, sys
from pathlib import Path
import numpy as np, torch
from train import play_population

def main():
    p=argparse.ArgumentParser(); p.add_argument("--repo",type=Path,required=True); p.add_argument("--source",type=Path,required=True)
    p.add_argument("--brute",type=Path,required=True); p.add_argument("--own-checkpoint",type=Path,required=True)
    p.add_argument("--model",type=Path,required=True); p.add_argument("--prereg",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True); p.add_argument("--threads",type=int,default=4)
    a=p.parse_args(); model=json.loads(a.model.read_text()); pre=json.loads(a.prereg.read_text())
    for q in (a.source/"train",a.brute,a.repo/"ops"/"mac"):
        if str(q) not in sys.path: sys.path.insert(0,str(q))
    os.environ.setdefault("MSL_CORE_LIBRARY",str(a.brute/"build/melee_core/python-release/libmelee_core.so")); torch.set_num_threads(a.threads)
    arms=[]; seeds=[]; stages=[]; sides=[]; safe=[]
    for j,seed in enumerate(pre["design"]["seeds"]):
        for side in pre["design"]["candidate_ports"]:
            for enabled in (False,True):
                arms.append("approach_q_safe_exit" if enabled else "approach_q"); seeds.append(seed)
                stages.append(pre["design"]["stages"][j%2]); sides.append(side); safe.append(enabled)
    rows,counts,seconds=play_population(a.source,a.own_checkpoint,arms,seeds,stages,sides,
        pre["design"]["max_frame"],71264999,model["weights"],[True]*len(arms),safe)
    for r,s in zip(rows,safe): r["safe_exit"]=s
    def agg(flag):
        q=[r for r in rows if r["safe_exit"]==flag]; openings=sum(r["safe_close_openings"] for r in q)
        reply=sum(r["post_contact_reply_damage_90f"] for r in q)
        return {"games":len(q),"safe_close_openings":openings,"reply_damage_90f":reply,
                "reply_damage_per_opening":reply/openings if openings else None,
                "stocks_taken":sum(r["stocks_taken"] for r in q),"damage_dealt":sum(r["damage_dealt"] for r in q),
                "damage_taken":sum(r["damage_taken"] for r in q)}
    base, candidate=agg(False),agg(True); retention=candidate["safe_close_openings"]/max(base["safe_close_openings"],1)
    promoted=(retention>=.8 and candidate["reply_damage_per_opening"] is not None and
              base["reply_damage_per_opening"] is not None and
              candidate["reply_damage_per_opening"] < base["reply_damage_per_opening"])
    out={"schema":"fox_contact_approach_q_post_contact_safety.v1","preregistered_seeds":pre["design"]["seeds"],
         "baseline":base,"safe_exit":candidate,"contact_retention":retention,"promotion_gate_pass":promoted,
         "selector_counts":counts,"seconds":seconds,"rows":rows}
    a.out.write_text(json.dumps(out,indent=2,sort_keys=True)+"\n"); print(json.dumps(out|{"rows":None},sort_keys=True))
if __name__=="__main__": main()
