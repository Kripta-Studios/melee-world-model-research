#!/usr/bin/env python3
"""Fresh-root compute-matched quality check for the frozen v3 champion."""
import argparse, hashlib, json, platform
from pathlib import Path
import torch
from pilot_v3 import NetV3, target_quality

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    p=argparse.ArgumentParser();p.add_argument("--source",type=Path,required=True)
    p.add_argument("--snapshot",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--seed-start",type=int,default=97600);p.add_argument("--n",type=int,default=48)
    p.add_argument("--sims",type=int,default=16);p.add_argument("--seek-close",action="store_true");a=p.parse_args()
    champion=NetV3();champion.load_state_dict(torch.load(a.snapshot,weights_only=True));champion.eval()
    torch.manual_seed(96001);opponent=NetV3().eval()
    rows=[]
    for i,seed in enumerate(range(a.seed_start,a.seed_start+a.n)):
        rows.append(target_quality(champion,opponent,seed,(31,32)[i%2],a.source,a.sims,i%2,a.seek_close))
    result={"schema":"fox_contact_expert_iteration_v3_quality_confirmation.v1",
      "snapshot_sha256":sha(a.snapshot),"seeds":list(range(a.seed_start,a.seed_start+a.n)),
      "sims":a.sims,"depth":2,"decision_frames":12,"same_root":True,
      "root_selection":"deterministic symmetric approach to gap<=28" if a.seek_close else "match start",
      "selection":"reproducible sampling from visits; independent identical RNG seed per arm",
      "rows":rows,"runtime":{"platform":platform.platform(),"torch":torch.__version__},
      "limits":["120-frame backed return, not stock/game outcome","snapshot frozen before these roots"]}
    a.out.write_text(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+"\n")
    ds=[r["guided_minus_uniform"] for r in rows]
    print(json.dumps({"better":sum(d>1e-9 for d in ds),"equal":sum(abs(d)<=1e-9 for d in ds),
      "worse":sum(d< -1e-9 for d in ds),"mean_delta":sum(ds)/len(ds)},sort_keys=True))
if __name__=="__main__":main()
