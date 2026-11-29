#!/usr/bin/env python3
import hashlib,json
from pathlib import Path
H=Path(__file__).resolve().parent;sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
m=json.loads((H/"refine_base_manifest.json").read_text());assert m["decision"]=="NO_GO_KEEP_PARENT"
assert sha(H/"champion.npz")==m["parent"]["sha256"] and sha(H/"refine_base.py")==m["code_sha256"]
paths={"spacing":"refine_base_pilot","nair_abstain":"refine_base_nair_abstain","postmiss":"refine_base_postmiss"};all_seeds=set();total=0
for name,folder in paths.items():
 r=json.loads((H/folder/"result.json").read_text());mrow=m["rounds"][name]
 assert sha(H/folder/"result.json")==mrow["result_sha256"] and sha(H/folder/"policy.json")==mrow["policy_sha256"]
 seeds={x[0] for x in r["design"]["dev_roots"]}|{x[0] for x in r["design"]["holdout_roots"]};assert not all_seeds&seeds;all_seeds|=seeds
 runs=r["dev"]+[r["holdout"]["parent"],r["holdout"]["candidate"]];games=[g for x in runs for g in x["games"]];total+=len(games)
 assert len(games)==mrow["games"] and all((g["stocks_candidate"]==0)^(g["stocks_opponent"]==0) for g in games)
 assert all(x["summary"]["prefix_matches"]==x["summary"]["games"] for x in runs)
 assert tuple(r["holdout"]["candidate"]["summary"]["key"])<=tuple(r["holdout"]["parent"]["summary"]["key"])
assert total==314 and len(all_seeds)==62
print("PASS: learned_ledge refinements preserve parent")
