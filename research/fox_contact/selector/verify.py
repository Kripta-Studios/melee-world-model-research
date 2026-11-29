#!/usr/bin/env python3
"""Mechanical integrity/readback verification for the released selector."""
from __future__ import annotations
import hashlib,json,sys
from pathlib import Path
import joblib,numpy as np
from threadpoolctl import threadpool_limits
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from features import v2_feature_matrix

def sha(p):
 h=hashlib.sha256()
 with open(p,"rb") as f:
  for b in iter(lambda:f.read(1<<20),b""):h.update(b)
 return h.hexdigest()

def main():
 r=json.loads((HERE/"result.json").read_text());a=HERE/"selector.joblib";p=joblib.load(a)
 assert r["status"]=="PASS" and r["causal"] is True
 assert sha(a)==r["artifact"]["sha256"]
 assert p["feature_version"]=="contact-causal-v2"
 assert p["metadata"]["base_checkpoint_sha256"]==r["artifact"]["base_checkpoint_sha256"]
 assert r["evaluation"]["same_roots_candidates_and_outcomes"] is True
 assert r["evaluation"]["paired_own_first_delta"]==7
 assert r["predictions"]["sha256"]==sha(HERE/"predictions.jsonl")
 rows=[json.loads(x) for x in (HERE/"predictions.jsonl").read_text().splitlines()]
 assert len(rows)==256 and len({q["root_id"] for q in rows})==256
 assert all(len(q["selector_scores"])==4 and len(q["outcomes"])==4 for q in rows)
 eligible=[q for q in rows if q["eligible"]]
 ps=sum(q["prior_outcome"]=="own_first" for q in eligible);ls=sum(q["learned_outcome"]=="own_first" for q in eligible)
 better=sum(q["learned_outcome"]=="own_first" and q["prior_outcome"]!="own_first" for q in rows)
 worse=sum(q["learned_outcome"]!="own_first" and q["prior_outcome"]=="own_first" for q in rows)
 assert (ps,ls,better,worse)==(60,67,10,3)
 # Strong readback: every exported score must still be the score produced by
 # this exact artifact on the pinned v2 root/candidate.
 v2=HERE.parents[1]/"fox_e1_firsthit"/"v2";z=np.load(v2/"dataset.npz")
 meta=[json.loads(x) for x in (v2/"rows.jsonl").read_text().splitlines()]
 roots=np.asarray([q["root_index"] for q in rows]);logp=np.asarray([[meta[i*4+j]["bc_logp"] for j in range(4)] for i in roots])
 x=v2_feature_matrix(z["history_slots"][roots],z["history_actions"][roots],z["candidate_plans"][roots],z["stage"][roots],logp)
 with threadpool_limits(limits=1): scores=p["model"].predict(x).reshape(len(rows),4)
 np.testing.assert_allclose(scores,np.asarray([q["selector_scores"] for q in rows]),rtol=0,atol=1e-12)
 print(json.dumps({"status":"PASS","selector_sha256":sha(a),"paired_delta":ls-ps,"better":better,"worse":worse,"prediction_rows":len(rows)}))
if __name__=="__main__":main()
