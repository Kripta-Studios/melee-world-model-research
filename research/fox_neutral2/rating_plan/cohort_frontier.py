"""Hypothetical rank-1 frontier for the frozen 32 Faynt + 4 Phillip-GM cohort."""
import json
from pathlib import Path
import analyze_plan as plan

here=Path(__file__).parent
snapshot=plan.load_public_snapshot()
games,players=plan.graph_from_standings(snapshot)
rows=[]
for phillip_wins in range(5):
    lo,hi,found=0,32,None
    while lo<=hi:
        faynt_wins=(lo+hi)//2
        # Frozen primary also includes eligible prior Dolphin Faynt record 2-1.
        e=plan.evaluate(games,players,{"faynt":(faynt_wins+2,33-faynt_wins,0),
                                     "phillip:gm":(phillip_wins,4-phillip_wins,0)})
        if e["rank_1_after_refit"]:
            found=(faynt_wins,e); hi=faynt_wins-1
        else:
            lo=faynt_wins+1
    if found:
        faynt_wins,e=found
        rows.append({"new_faynt_record":[faynt_wins,32-faynt_wins,0],
                     "new_phillip_gm_record":[phillip_wins,4-phillip_wins,0],
                     "eligible_prior_faynt_record":[2,1,0],
                     "neutral2_elo":e["neutral2_elo"],"refit_faynt_elo":e["refit_faynt_elo"],
                     "rank_1_after_refit":True,"above_old_3403":e["above_baseline_3403"]})
result={"scope":"HYPOTHETICAL PRE-RESULT PLANNING", "criterion":"minimum new Faynt wins for point-estimate rank 1 at each Phillip-GM outcome", "rows":rows}
(here/"cohort_frontier.json").write_text(json.dumps(result,indent=2)+"\n")
print(json.dumps(result,indent=2))
