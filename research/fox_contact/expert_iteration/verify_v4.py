#!/usr/bin/env python3
import hashlib,json
from pathlib import Path

HERE=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    manifest=json.loads((HERE/"manifest.json").read_text())["v4"]
    for name,expected in manifest["sources"].items():assert sha(HERE/name)==expected,name
    for name,expected in manifest["artifacts"].items():assert sha(HERE/name)==expected,name
    x=json.loads((HERE/"v4/result.json").read_text());assert x["schema"]=="fox_contact_expert_iteration_v4.v1"
    assert x["search_native_steps"]==3648 and x["oracle_native_steps_per_root"]==7680
    seed_sets=[set(s) for s in x["seeds"]["development"]]
    seed_sets += [set(x["seeds"]["holdout_pool"]),set(x["seeds"]["natural_external"])]
    for i,left in enumerate(seed_sets):
        for right in seed_sets[i+1:]:assert left.isdisjoint(right)
    for cycle in x["cycles"]:
        s=cycle["selection"]
        assert s["generated"]==s["eligible"]+s["excluded_below_support"]
        assert s["eligible"]==s["trained"]+s["excluded_by_cap"]
    hs=x["holdout_selection"]
    assert hs["generated"]==hs["eligible"]+hs["excluded_below_support"]
    assert hs["eligible"]==hs["evaluated_conditioned"]+hs["excluded_by_cap"]
    assert all(r["support_range"]>=x["actionable_threshold"] for r in x["actionable_holdout"])
    assert any(r["support_range"]<x["actionable_threshold"] for r in x["natural_external"])
    for rows in (x["holdout_pool"],x["natural_external"]):
        strata={(stage,side):0 for stage in (31,32) for side in (0,1)}
        for r in rows:strata[r["stage"],r["side"]]+=1
        assert len(set(strata.values()))==1,strata
    for r in x["holdout_pool"]:
        u,g=r["uniform_search"],r["guided_search"]
        assert u["native_steps"]==g["native_steps"]==3648
        assert abs(sum(u["target"])-1)<1e-6 and abs(sum(g["target"])-1)<1e-6
        for ul,gl in zip(u["levels"],g["levels"]):assert ul["tie_order"]==gl["tie_order"]
    print("PASS: v4 hashes, selection accounting, disjoint seeds, strata, common ties, budgets")
if __name__=="__main__":main()
