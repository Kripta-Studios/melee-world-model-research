import json
import math
from pathlib import Path

import analyze_plan as plan
import fit_manifest as manifest
import pytest


def test_public_graph_reconstruction_is_exact_after_rounding():
    snapshot=plan.load_public_snapshot()
    games,players=plan.graph_from_standings(snapshot)
    ratings=plan.elo_ratings(games,players)
    published={x["id"]:x["elo"] for x in snapshot["standings"]["board"]["players"]}
    assert len(games)==4082 and len(players)==70
    assert all(round(ratings[p])==published[p] for p in players)


def test_manifest_eligibility_ceiling_and_local_fit():
    row={"id":"x","opponent":"faynt","score":1.0,"stage":"BATTLEFIELD",
         "candidate_port":1,"wall_seconds":1500,"game_end":"GAME",
         "winner_verified":True,"technical_failure":False}
    assert manifest.eligible(row)==[]
    row["wall_seconds"]=1500.01
    assert manifest.eligible(row)==["wall_seconds_gt_1500"]
    row["wall_seconds"]=float("nan")
    assert manifest.eligible(row)==["wall_seconds_not_finite"]
    row["wall_seconds"]=float("inf")
    assert manifest.eligible(row)==["wall_seconds_not_finite"]
    nested=dict(row); nested.pop("wall_seconds"); nested["attempt"]={"wall_seconds":1499.0}
    nested.pop("winner_verified"); nested["winner_verified_from_replay_placement"]=True
    assert manifest.eligible(nested)==[]
    numbered=dict(nested); numbered["attempt"]=3
    assert manifest.wall_seconds_of(numbered) is None
    assert manifest.eligible(numbered)==["wall_seconds_not_finite"]
    snapshot=plan.load_public_snapshot()
    games,players=plan.graph_from_standings(snapshot)
    result=manifest.fit_overlay(games,players,[(plan.NEW,"faynt",1.0)]*9,boot=3,boot_sensitivity=5)
    assert result["games_added"]==9
    assert result["neutral2_rank"]==1
    assert result["delta_elo"]>0
    assert result["bootstrap_replicates"]==3 and result["bootstrap_replicates_sensitivity"]==5


def test_technical_failure_needs_no_score_but_is_excluded():
    row={"id":"failed","opponent":"faynt","stage":"BATTLEFIELD","candidate_port":1,
         "wall_seconds":12,"game_end":None,"winner_verified":False,"technical_failure":True}
    got=manifest.normalized(row,"new")
    assert got["score"] is None and not got["eligible"]
    assert "technical_failure" in got["exclusion_reasons"]
    assert manifest.default_opponent_for_schema("fox_neutral2_faynt32_dolphin_manifest.v1")=="faynt"
    assert manifest.default_opponent_for_schema("fox_neutral2_phillip_gm4_rating_manifest.v1")=="phillip:gm"


def test_faynt32_requires_explicit_draw_safe_score():
    row={"id":"draw","candidate_won":False,"stage":"BATTLEFIELD","candidate_port":1,
         "attempt":{"wall_seconds":1},"game_end":"TIME","winner_verified_from_replay_placement":True,
         "technical_failure":False}
    with pytest.raises(ValueError,match="explicit score"):
        manifest.normalized(row,"new:faynt", "faynt", require_explicit_score=True)
    row["score"]=0.5
    got=manifest.normalized(row,"new:faynt", "faynt", require_explicit_score=True)
    assert got["score"]==0.5 and got["eligible"]
    row["score"]=float("nan")
    with pytest.raises(ValueError,match="missing valid score"):
        manifest.normalized(row,"new:faynt", "faynt", require_explicit_score=True)


def test_unique_ids_and_exact_balanced_cells_are_mandatory():
    rows=[]
    for opponent,n in (("faynt",8),("phillip:gm",1)):
        for stage in ("BATTLEFIELD","FINAL_DESTINATION"):
            for port in (1,2):
                for i in range(n):
                    rows.append({"id":f"{opponent}-{stage}-{port}-{i}","opponent":opponent,
                                 "stage":stage,"candidate_port":port})
    manifest.require_unique_ids(rows,"new")
    counts,cells=manifest.validate_new_design(rows)
    assert counts=={"faynt":32,"phillip:gm":4}
    duplicate=[dict(x) for x in rows]; duplicate[-1]["id"]=duplicate[0]["id"]
    with pytest.raises(ValueError,match="unique"):
        manifest.require_unique_ids(duplicate,"new")
    unbalanced=[dict(x) for x in rows]; unbalanced[0]["candidate_port"]=2
    with pytest.raises(ValueError,match="not exactly balanced"):
        manifest.validate_new_design(unbalanced)


def test_assigned_rows_partition_and_unscored_exclusions():
    assigned=[]; games=[]
    for stage in ("BATTLEFIELD","FINAL_DESTINATION"):
        for port in (1,2):
            for i in range(8):
                row={"id":f"{stage}-{port}-{i}","stage":stage,"candidate_port":port,
                     "opponent":"faynt","status":"eligible_complete"}
                assigned.append(row); games.append({**row,"score":1.0})
    excluded=games.pop(); excluded={**excluded,"score":None,"reason":"technical_failure"}
    assigned[-1]["status"]="technical_failure"; assigned[-1]["score"]=None
    payload={"assigned_rows":assigned,"games":games,"exclusions":[excluded]}
    rows,exclusions=manifest.assigned_design_rows(payload,"faynt")
    assert len(rows)==32 and len(exclusions)==1 and exclusions[0]["score"] is None
    bad=json.loads(json.dumps(payload)); bad["exclusions"][0]["score"]=0.5
    with pytest.raises(ValueError,match="null/absent"):
        manifest.assigned_design_rows(bad,"faynt")
    bad=json.loads(json.dumps(payload)); bad["games"].append(dict(bad["exclusions"][0]))
    with pytest.raises(ValueError,match="partition"):
        manifest.assigned_design_rows(bad,"faynt")


def test_unique_trajectory_collapse_and_conflict():
    raw=[{"trajectory_sha256":"a"},{"trajectory_sha256":"a"},{"trajectory_sha256":"b"}]
    rows=[{"id":"1","score":1.0},{"id":"2","score":1.0},{"id":"3","score":0.0}]
    got=manifest.unique_trajectory_rows(raw,rows)
    assert len(got)==2 and sum(x["score"] for x in got)==1
    rows[1]["score"]=0.0
    with pytest.raises(ValueError,match="conflicting"):
        manifest.unique_trajectory_rows(raw,rows)


def test_frozen_hashes_and_base_are_hard_failures(tmp_path):
    here=Path(__file__).parent
    snapshot_path=plan.PUBLIC_SNAPSHOT_PATH; prior_path=here.parent/"dolphin4"/"manifest.json"
    prereg=json.loads((here/"evaluation_prereg.json").read_text())
    manifest.verify_frozen_inputs(here,prereg,snapshot_path,prior_path)
    bad=json.loads(json.dumps(prereg)); bad["public_graph"]["snapshot_sha256"]="0"*64
    with pytest.raises(ValueError,match="snapshot hash"):
        manifest.verify_frozen_inputs(here,bad,snapshot_path,prior_path)
    snapshot=plan.load_public_snapshot(); games,players=plan.graph_from_standings(snapshot)
    manifest.verify_base_exact(snapshot,games,players)
    snapshot["standings"]["board"]["players"][0]["elo"]+=1
    with pytest.raises(ValueError,match="70/70"):
        manifest.verify_base_exact(snapshot,games,players)
