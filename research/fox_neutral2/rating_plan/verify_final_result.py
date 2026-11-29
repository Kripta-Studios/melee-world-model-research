"""Independent invariant/rank check for a completed local overlay report."""
from __future__ import annotations
import argparse, json, math
from pathlib import Path
import analyze_plan as plan
import fit_manifest as ingest

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("result",type=Path); ap.add_argument("manifests",nargs="+",type=Path)
    ap.add_argument("--out",type=Path); args=ap.parse_args()
    here=Path(__file__).parent; report=json.loads(args.result.read_text())
    snapshot=plan.load_public_snapshot(); base,players=plan.graph_from_standings(snapshot)
    prereg=json.loads((here/"evaluation_prereg.json").read_text())
    prior_path=here.parent/"dolphin4"/"manifest.json"
    ingest.verify_frozen_inputs(here,prereg,plan.PUBLIC_SNAPSHOT_PATH,prior_path)
    ingest.verify_base_exact(snapshot,base,players)
    prior=json.loads(prior_path.read_text())
    prior_rows=[ingest.normalized(g,"prior","faynt") for g in prior["games"]]
    rows=list(prior_rows); trajectory_rows=[]; exclusions=[]
    for path in args.manifests:
        blob=json.loads(path.read_text()); default=ingest.default_opponent_for_schema(blob.get("schema"))
        explicit="faynt32" in (blob.get("schema") or "").lower()
        if explicit:
            assigned,excluded=ingest.assigned_design_rows(blob,default); exclusions.extend(excluded)
        new=[ingest.normalized(g,path.name,default,explicit) for g in blob["games"]]
        rows += new
        trajectory_rows += ingest.unique_trajectory_rows(blob["games"],new) if explicit else new
    additions=[(plan.NEW,r["opponent"],r["score"]) for r in rows if r["eligible"]]
    rating=plan.ratings(base,players,additions); incumbent=max((p for p in rating if p!=plan.NEW),key=rating.get)
    expected=report["primary"]
    assert expected["games_added"]==len(additions)
    assert math.isclose(expected["neutral2_elo"],rating[plan.NEW],abs_tol=1e-10)
    assert expected["highest_incumbent"]==incumbent
    assert math.isclose(expected["delta_elo"],rating[plan.NEW]-rating[incumbent],abs_tol=1e-10)
    assert expected["neutral2_rank"]==(1 if rating[plan.NEW]>rating[incumbent] else 2)
    assert expected["point_rank_1"]==(rating[plan.NEW]>rating[incumbent])
    assert len(exclusions)==3 and report["faynt32_confirmatory_gate"]["reported_gate"] is False
    for score,key in ((0.0,"all_exclusions_as_losses"),(1.0,"all_exclusions_as_wins")):
        bound_additions=additions+[(plan.NEW,"faynt",score)]*len(exclusions)
        bound_rating=plan.ratings(base,players,bound_additions)
        bound_incumbent=max((p for p in bound_rating if p!=plan.NEW),key=bound_rating.get)
        saved=report["assigned_exclusion_identification"][key]
        assert math.isclose(saved["delta_elo"],bound_rating[plan.NEW]-bound_rating[bound_incumbent],abs_tol=1e-10)
        assert saved["point_rank_1"]==(bound_rating[plan.NEW]>bound_rating[bound_incumbent])
    trajectory_additions=[(plan.NEW,r["opponent"],r["score"]) for r in prior_rows+trajectory_rows if r["eligible"]]
    trajectory_rating=plan.ratings(base,players,trajectory_additions)
    trajectory_incumbent=max((p for p in trajectory_rating if p!=plan.NEW),key=trajectory_rating.get)
    trajectory_saved=report["trajectory_cluster_sensitivity"]["with_eligible_prior"]
    assert math.isclose(trajectory_saved["delta_elo"],trajectory_rating[plan.NEW]-trajectory_rating[trajectory_incumbent],abs_tol=1e-10)
    verification={"status":"PASS","base_rounded_exact":"70/70","primary_games":len(additions),
        "neutral2_elo":rating[plan.NEW],"highest_incumbent":incumbent,
        "delta_elo":rating[plan.NEW]-rating[incumbent],"rank_1":rating[plan.NEW]>rating[incumbent],
        "assigned_faynt_rows":32,"eligible_faynt_games":29,"excluded_faynt_rows":len(exclusions),
        "confirmatory_gate":False,"identification_extremes_verified":True,
        "unique_trajectory_sensitivity_verified":True}
    rendered=json.dumps(verification,indent=2,sort_keys=True)+"\n"
    if args.out: args.out.write_text(rendered)
    print(rendered,end="")

if __name__=="__main__": main()
