"""Independent invariant/rank check for a completed local overlay report."""
from __future__ import annotations
import argparse, json, math
from pathlib import Path
import analyze_plan as plan
import fit_manifest as ingest

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("result",type=Path); ap.add_argument("manifests",nargs="+",type=Path); args=ap.parse_args()
    here=Path(__file__).parent; report=json.loads(args.result.read_text())
    snapshot=plan.load_public_snapshot(); base,players=plan.graph_from_standings(snapshot)
    prereg=json.loads((here/"evaluation_prereg.json").read_text())
    prior_path=here.parent/"dolphin4"/"manifest.json"
    ingest.verify_frozen_inputs(here,prereg,plan.PUBLIC_SNAPSHOT_PATH,prior_path)
    ingest.verify_base_exact(snapshot,base,players)
    prior=json.loads(prior_path.read_text())
    rows=[ingest.normalized(g,"prior","faynt") for g in prior["games"]]
    for path in args.manifests:
        blob=json.loads(path.read_text()); default=ingest.default_opponent_for_schema(blob.get("schema"))
        explicit="faynt32" in (blob.get("schema") or "").lower()
        if explicit:
            ingest.assigned_design_rows(blob,default)
        rows += [ingest.normalized(g,path.name,default,explicit) for g in blob["games"]]
    additions=[(plan.NEW,r["opponent"],r["score"]) for r in rows if r["eligible"]]
    rating=plan.ratings(base,players,additions); incumbent=max((p for p in rating if p!=plan.NEW),key=rating.get)
    expected=report["primary"]
    assert expected["games_added"]==len(additions)
    assert math.isclose(expected["neutral2_elo"],rating[plan.NEW],abs_tol=1e-10)
    assert expected["highest_incumbent"]==incumbent
    assert math.isclose(expected["delta_elo"],rating[plan.NEW]-rating[incumbent],abs_tol=1e-10)
    assert expected["neutral2_rank"]==(1 if rating[plan.NEW]>rating[incumbent] else 2)
    assert expected["point_rank_1"]==(rating[plan.NEW]>rating[incumbent])
    print(json.dumps({"status":"PASS","primary_games":len(additions),"neutral2_elo":rating[plan.NEW],
                      "highest_incumbent":incumbent,"delta_elo":rating[plan.NEW]-rating[incumbent],
                      "rank_1":rating[plan.NEW]>rating[incumbent]},indent=2))

if __name__=="__main__": main()
