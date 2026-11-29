#!/usr/bin/env python3
"""Export auditable per-root predictions from the frozen selector artifact."""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
import joblib,numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from features import v2_feature

def main():
 p=argparse.ArgumentParser();p.add_argument("--v2",type=Path,required=True);p.add_argument("--artifact",type=Path,default=HERE/"selector.joblib");p.add_argument("--out",type=Path,default=HERE/"predictions.jsonl");a=p.parse_args()
 z=np.load(a.v2/"dataset.npz");meta=[json.loads(x) for x in (a.v2/"rows.jsonl").read_text().splitlines()];payload=joblib.load(a.artifact);model=payload["model"];threshold=float(payload["abstain_margin"]);rows=[]
 for i in range(len(z["history_slots"])):
  if meta[i*4]["split"]!="evaluation":continue
  logp=[float(meta[i*4+j]["bc_logp"]) for j in range(4)]
  x=np.stack([v2_feature(z["history_slots"][i],z["history_actions"][i],z["candidate_plans"][i,j],z["stage"][i],logp[j]) for j in range(4)])
  scores=np.asarray(model.predict(x),float);proposed=int(np.argmax(scores));margin=float(scores[proposed]-scores[0]);selected=proposed if margin>=threshold else 0
  outcomes=[meta[i*4+j]["outcome"] for j in range(4)]
  rows.append({"root_index":i,"root_id":meta[i*4]["root_id"],"seed":int(z["seed"][i]),"stage":int(z["stage"][i]),"frame":int(z["frame"][i]),"distance":float(meta[i*4]["distance"]),"outcomes":outcomes,"bc_logp":logp,"selector_scores":scores.tolist(),"prior_selected":0,"learned_selected":selected,"proposed":proposed,"margin_over_prior":margin,"eligible":any(q in ("own_first","received_first") for q in outcomes),"prior_outcome":outcomes[0],"learned_outcome":outcomes[selected]})
 a.out.write_text("".join(json.dumps(r,separators=(",",":"),sort_keys=True)+"\n" for r in rows));print(json.dumps({"rows":len(rows),"out":str(a.out)}))
if __name__=="__main__":main()
