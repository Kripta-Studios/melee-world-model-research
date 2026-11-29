#!/usr/bin/env python3
"""Sequential paired re-evaluation with Faynt RNG reset for every arm."""
from __future__ import annotations
import argparse, json, os
from pathlib import Path
import numpy as np

if os.environ.get("FARM_FAYNT_DEVICE"):
    import faynt_backend_override  # noqa: F401

from research.fox_contact.offline_conversion.train import run_batch, summary


def main():
    p=argparse.ArgumentParser(); p.add_argument("--parent",type=Path,required=True); p.add_argument("--model",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True); p.add_argument("--seed",type=int,default=907000); p.add_argument("--roots",type=int,default=8); a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    weights=np.load(a.parent,allow_pickle=False)["weights"]; coef=np.load(a.model,allow_pickle=False)["coef"]
    roots=[(a.seed+i,"BATTLEFIELD",1+i%2) for i in range(a.roots)]
    specs={
      "learned_ledge":{"mode":"parent","fixed":False,"coef":None,"seed":0},
      "learned_ledge_fixed":{"mode":"parent","fixed":True,"coef":None,"seed":0},
      "offline_ranker":{"mode":"learned","fixed":True,"coef":coef.tolist(),"seed":0},
    }
    groups={}; walls={}
    for name,spec in specs.items():
        groups[name],walls[name]=run_batch(weights,roots,[dict(spec) for _ in roots],940001)
    out={"schema":"fox_contact_offline_conversion.paired_eval.v1",
         "design":{"roots":roots,"sequential_arms":True,"same_faynt_seed_per_arm":940001,"ports_balanced":True,"full_games":True,
                   "note":"Separate batches reset Faynt RNG; unlike the exploratory same-batch report, matching roots occupy matching lane indices."},
         "summaries":{k:summary(v) for k,v in groups.items()},"wall_seconds":walls,"groups":groups}
    (a.out/"result.json").write_text(json.dumps(out,indent=2,sort_keys=True,allow_nan=False)+"\n")
    print(json.dumps(out["summaries"],sort_keys=True))

if __name__=="__main__": main()
