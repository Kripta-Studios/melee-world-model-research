"""Fit preregistered local rating overlays from a completed new-results manifest.

This is read-only with respect to the public board. It consumes local files and
writes only the requested local JSON report.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path

import numpy as np

import analyze_plan as plan


def game_score(g):
    score=g.get("score")
    if isinstance(score,(int,float)) and not isinstance(score,bool) and math.isfinite(float(score)) and float(score) in (0,0.5,1):
        return float(score)
    if "score" in g:
        raise ValueError(f"game {g.get('id', g.get('cell'))}: missing valid score")
    if isinstance(g.get("candidate_won"), bool):
        return float(g["candidate_won"])
    raise ValueError(f"game {g.get('id', g.get('cell'))}: missing valid score")


def wall_seconds_of(g):
    if g.get("wall_seconds") is not None:
        return g["wall_seconds"]
    attempt=g.get("attempt")
    return attempt.get("wall_seconds") if isinstance(attempt,dict) else None


def eligible(g):
    reasons = []
    if g.get("technical_failure", False): reasons.append("technical_failure")
    if g.get("game_end") not in ("GAME", "TIME"): reasons.append("not_natural_game_end")
    if g.get("stage") not in ("BATTLEFIELD", "FINAL_DESTINATION"): reasons.append("wrong_stage")
    if g.get("candidate_port") not in (1, 2): reasons.append("wrong_port")
    winner_ok=g.get("winner_verified", g.get("winner_verified_from_unique_stocks",
                    g.get("winner_verified_from_replay_placement", False)))
    if not winner_ok:
        reasons.append("winner_not_verified")
    value=wall_seconds_of(g)
    wall=float(math.inf if value is None else value)
    if not math.isfinite(wall): reasons.append("wall_seconds_not_finite")
    elif wall > 1500: reasons.append("wall_seconds_gt_1500")
    return reasons


def normalized(g, source, default_opponent=None, require_explicit_score=False):
    opponent = g.get("opponent", default_opponent)
    reasons = eligible(g)
    if require_explicit_score and not g.get("technical_failure",False) and "score" not in g:
        raise ValueError(f"game {g.get('id',g.get('cell'))}: this manifest schema requires explicit score, including 0.5 for draws")
    score = None if g.get("technical_failure", False) and g.get("score") is None and g.get("candidate_won") is None else game_score(g)
    wall=wall_seconds_of(g)
    return {"id": g.get("id", g.get("cell")), "source": source, "opponent": opponent,
            "score": score, "stage": g.get("stage"), "candidate_port": g.get("candidate_port"),
            "wall_seconds": wall, "eligible": not reasons,
            "exclusion_reasons": reasons}


def default_opponent_for_schema(schema):
    value=(schema or "").lower()
    if "faynt32" in value: return "faynt"
    if "phillip" in value and ("gm4" in value or "rating" in value): return "phillip:gm"
    return None


def require_unique_ids(rows, cohort):
    ids=[r["id"] for r in rows]
    if any(x is None or x == "" for x in ids) or len(ids) != len(set(ids)):
        raise ValueError(f"{cohort}: game ids must be nonempty and unique")


def validate_new_design(new_rows):
    counts={p:sum(r["opponent"]==p for r in new_rows) for p in ("faynt","phillip:gm")}
    if counts != {"faynt":32,"phillip:gm":4} or any(r["opponent"] not in counts for r in new_rows):
        raise ValueError(f"new manifest composition must be 32 Faynt + 4 Phillip GM, got {counts}")
    cells=Counter((r["opponent"],r["stage"],r["candidate_port"]) for r in new_rows)
    expected=Counter({("faynt",s,p):8 for s in ("BATTLEFIELD","FINAL_DESTINATION") for p in (1,2)})
    expected.update({("phillip:gm",s,p):1 for s in ("BATTLEFIELD","FINAL_DESTINATION") for p in (1,2)})
    if cells != expected:
        raise ValueError(f"new manifest stage/port cells are not exactly balanced: {dict(cells)}")
    return counts,cells


def assigned_design_rows(payload, default_opponent):
    """Validate assigned rows separately from eligible scored games."""
    games=payload.get("games") or []; exclusions=payload.get("exclusions") or []
    assigned=payload.get("assigned_rows")
    if not isinstance(assigned,list) or any(not isinstance(x,dict) for x in assigned):
        raise ValueError("Faynt32 assigned_rows must be a list of objects")
    assigned_rows=[dict(x) for x in assigned]
    for row in assigned_rows: row.setdefault("opponent",default_opponent)
    ids=[r.get("id") for r in assigned_rows]
    if len(ids)!=32 or any(not x for x in ids) or len(set(ids))!=32:
        raise ValueError("Faynt32 must contain exactly 32 unique assigned row ids")
    game_ids=[g.get("id") for g in games]; exclusion_ids=[x.get("id") for x in exclusions]
    if set(game_ids)&set(exclusion_ids) or set(game_ids)|set(exclusion_ids)!=set(ids):
        raise ValueError("games and exclusions must partition assigned_rows exactly")
    if any(x.get("score") is not None for x in exclusions):
        raise ValueError("excluded assigned rows must have null/absent score")
    return assigned_rows,exclusions


def unique_trajectory_rows(raw_games, normalized_rows):
    if len(raw_games)!=len(normalized_rows): raise ValueError("trajectory inputs differ in length")
    groups={}
    for raw,row in zip(raw_games,normalized_rows):
        key=raw.get("trajectory_sha256")
        if not key: raise ValueError(f"{row['id']}: missing trajectory_sha256")
        if key in groups and groups[key]["score"]!=row["score"]:
            raise ValueError("one exact trajectory has conflicting scores")
        groups.setdefault(key,row)
    return list(groups.values())


def verify_frozen_inputs(here, prereg, snapshot_path, prior_path):
    certificate=json.loads((here/"snapshot_certificate.json").read_text())
    actual_prior=plan.sha256(prior_path)
    payload=json.loads(snapshot_path.read_text(encoding="utf-8"))["payload"]
    if certificate["original_api_raw_sha256"] != prereg["public_graph"]["snapshot_sha256"]:
        raise ValueError("original API snapshot hash differs from frozen preregistration")
    if plan.sha256(snapshot_path) != certificate["distributed_snapshot_sha256"]:
        raise ValueError("distributed snapshot hash differs from certificate")
    if plan.canonical_sha256(payload) != certificate["canonical_payload_sha256"]:
        raise ValueError("distributed payload differs from certified public graph")
    if actual_prior != prereg["local_games"]["prior_manifest_sha256"]:
        raise ValueError("prior manifest hash differs from frozen preregistration")


def verify_base_exact(snapshot, base, players):
    rating=plan.elo_ratings(base,players)
    published={x["id"]:x["elo"] for x in snapshot["standings"]["board"]["players"]}
    if len(players) != 70 or set(players) != set(published) or any(round(rating[p]) != published[p] for p in players):
        raise ValueError("public base reconstruction is not exactly 70/70 after rounding")
    return rating


def laplace_delta(games, players, a, b):
    names = sorted(set(players) | {p for g in games for p in g[:2]})
    th = plan.fit(games, names); idx = {p:i for i,p in enumerate(names)}
    aa=np.array([idx[g[0]] for g in games]); bb=np.array([idx[g[1]] for g in games])
    p=1/(1+np.exp(-(th[aa]-th[bb]))); w=p*(1-p)
    H=np.eye(len(names))/plan.PRIOR_SD**2
    np.add.at(H,(aa,aa),w); np.add.at(H,(bb,bb),w)
    np.add.at(H,(aa,bb),-w); np.add.at(H,(bb,aa),-w)
    d=np.zeros(len(names)); d[idx[a]]=1; d[idx[b]]=-1
    point=plan.ELO*(th[idx[a]]-th[idx[b]])
    half=1.96*plan.ELO*math.sqrt(float(d@np.linalg.inv(H)@d))
    return point, [point-half, point+half]


def fit_overlay(base, players, additions, boot=300, boot_sensitivity=1000):
    games=base+additions; rating=plan.elo_ratings(games, players+[plan.NEW])
    incumbent=max((p for p in rating if p != plan.NEW), key=rating.get)
    point=rating[plan.NEW]-rating[incumbent]
    _, laplace=laplace_delta(games, players+[plan.NEW], plan.NEW, incumbent)
    rng=np.random.default_rng(0); triples=np.array(games, dtype=object); samples=[]
    total_boot=max(boot,boot_sensitivity or 0)
    for _ in range(total_boot):
        take=rng.integers(0,len(games),len(games)); sample=[tuple(x) for x in triples[take]]
        r=plan.elo_ratings(sample, players+[plan.NEW])
        samples.append(r[plan.NEW]-r[incumbent])
    bootstrap=[float(x) for x in np.percentile(samples[:boot],[2.5,97.5])]
    bootstrap_sensitivity=None if not boot_sensitivity else [float(x) for x in np.percentile(samples[:boot_sensitivity],[2.5,97.5])]
    ordered=sorted(rating.items(),key=lambda x:-x[1])
    return {"games_added":len(additions), "neutral2_elo":rating[plan.NEW],
            "neutral2_rank":next(i for i,x in enumerate(ordered,1) if x[0]==plan.NEW),
            "highest_incumbent":incumbent, "highest_incumbent_elo":rating[incumbent],
            "delta_elo":point, "delta_ci95_bootstrap":bootstrap, "delta_ci95_laplace":laplace,
            "bootstrap_replicates":boot,
            "delta_ci95_bootstrap_replicate_sensitivity":bootstrap_sensitivity,
            "bootstrap_replicates_sensitivity":boot_sensitivity,
            "delta_ci95_conservative_envelope":[min(bootstrap[0],laplace[0]),max(bootstrap[1],laplace[1])],
            "point_rank_1":rating[plan.NEW]>rating[incumbent],
            "local_top5":[{"id":p.replace(plan.NEW,"neutral2"),"elo":v} for p,v in ordered[:5]]}


def point_overlay(base,players,additions):
    rating=plan.ratings(base,players,additions)
    incumbent=max((p for p in rating if p!=plan.NEW),key=rating.get)
    ordered=sorted(rating.items(),key=lambda x:-x[1])
    return {"games_added":len(additions),"neutral2_elo":rating[plan.NEW],
            "highest_incumbent":incumbent,"highest_incumbent_elo":rating[incumbent],
            "delta_elo":rating[plan.NEW]-rating[incumbent],
            "neutral2_rank":next(i for i,x in enumerate(ordered,1) if x[0]==plan.NEW),
            "point_rank_1":rating[plan.NEW]>rating[incumbent]}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("new_manifests",type=Path,nargs="+"); ap.add_argument("--out",required=True,type=Path)
    args=ap.parse_args(); here=Path(__file__).parent
    snapshot_path=plan.PUBLIC_SNAPSHOT_PATH; prereg_path=here/"evaluation_prereg.json"
    snapshot=plan.load_public_snapshot(); prereg=json.loads(prereg_path.read_text())
    base,players=plan.graph_from_standings(snapshot)
    prior_path=here.parent/"dolphin4"/"manifest.json"; prior=json.loads(prior_path.read_text())
    verify_frozen_inputs(here,prereg,snapshot_path,prior_path)
    prior_rows=[normalized(g,"prior_dolphin4","faynt") for g in prior["games"]]
    new_rows=[]; new_hashes=[]; design_rows=[]; assigned_exclusions=[]; faynt_aggregate=None; trajectory_rows=[]
    for path in args.new_manifests:
        blob=json.loads(path.read_text()); default=default_opponent_for_schema(blob.get("schema"))
        explicit_score="faynt32" in (blob.get("schema") or "").lower()
        rows=[normalized(g,f"new:{path.name}",default,require_explicit_score=explicit_score) for g in blob["games"]]
        require_unique_ids(rows,f"new:{path}")
        if any(not r["eligible"] for r in rows):
            raise ValueError(f"{path}: games must be eligible; failures belong in exclusions")
        if explicit_score:
            assigned,exclusions=assigned_design_rows(blob,default)
            design_rows.extend(assigned); faynt_aggregate=blob.get("aggregate") or {}
            for x in exclusions:
                assigned_exclusions.append({"id":x.get("id"),"source":f"exclusion:{path.name}",
                    "opponent":default,"score":None,"stage":x.get("stage"),"candidate_port":x.get("candidate_port"),
                    "wall_seconds":wall_seconds_of(x),
                    "eligible":False,"exclusion_reasons":[x.get("reason","assigned_technical_exclusion")]})
            trajectory_rows.extend(unique_trajectory_rows(blob["games"],rows))
        else:
            design_rows.extend(rows)
            trajectory_rows.extend(rows)
        manifest_pin={"path":path.as_posix(),"sha256":plan.sha256(path),"schema":blob.get("schema")}
        provenance=blob.get("provenance") or {}
        if provenance.get("private_source_manifest_sha256"):
            manifest_pin["source_manifest_sha256"]=provenance["private_source_manifest_sha256"]
        if provenance.get("published_replay_manifest_sha256"):
            manifest_pin["published_replay_manifest_sha256"]=provenance["published_replay_manifest_sha256"]
        new_rows.extend(rows); new_hashes.append(manifest_pin)
    require_unique_ids(prior_rows,"prior")
    counts,cells=validate_new_design(design_rows)
    def additions(rows):
        return [(plan.NEW,r["opponent"],r["score"]) for r in rows if r["eligible"]]
    primary=additions(prior_rows+new_rows); sensitivity=additions(new_rows)
    excluded_faynt=len(assigned_exclusions)
    identification_losses=primary+[(plan.NEW,"faynt",0.0)]*excluded_faynt
    identification_wins=primary+[(plan.NEW,"faynt",1.0)]*excluded_faynt
    trajectory_primary=additions(prior_rows+trajectory_rows)
    trajectory_new=additions(trajectory_rows)
    base_rating=verify_base_exact(snapshot,base,players)
    result={"schema":"fox_neutral2_local_rating_overlay.v1",
      "scope":"LOCAL REPOSITORY OVERLAY ONLY; NOT AN OFFICIAL RATING; PUBLIC BOARD UNCHANGED",
      "pins":{"original_api_raw_sha256":prereg["public_graph"]["snapshot_sha256"],
              "distributed_public_snapshot_sha256":plan.sha256(snapshot_path),
              "evaluation_prereg_sha256":plan.sha256(prereg_path),
              "prior_manifest_sha256":plan.sha256(prior_path),
              "new_manifests":new_hashes},
      "base_reconstruction":{"players":len(players),"games":len(base),"rounded_70_of_70_exact":all(round(base_rating[p])==next(x["elo"] for x in snapshot["standings"]["board"]["players"] if x["id"]==p) for p in players)},
      "new_design_audit":{"expected_32_faynt_4_phillip":counts=={"faynt":32,"phillip:gm":4},
                          "balanced_stage_port_exact":True,
                          "draw_scoring":"explicit score=0.5; Faynt32 schema rejects implicit candidate_won=False",
                          "observed_cells":[{"opponent":k[0],"stage":k[1],"candidate_port":k[2],"games":v} for k,v in sorted(cells.items())]},
      "faynt32_confirmatory_gate":{"eligible_games":32-excluded_faynt,"assigned_games":32,
          "reported_gate":None if faynt_aggregate is None else faynt_aggregate.get("local_top1_gate"),
          "must_fail_for_incomplete_n32":excluded_faynt>0,
          "note":"Confirmatory Faynt32 gate is distinct from the preregistered rating overlay over eligible games."},
      "primary":fit_overlay(base,players,primary), "sensitivity_new_only":fit_overlay(base,players,sensitivity),
      "trajectory_cluster_sensitivity":{"unit":"one equally weighted row per unique exact Faynt trajectory; Phillip games remain individual",
          "faynt_unique_trajectories":len([r for r in trajectory_rows if r["opponent"]=="faynt"]),
          "faynt_record":{"wins":sum(r["opponent"]=="faynt" and r["score"]==1 for r in trajectory_rows),
                          "losses":sum(r["opponent"]=="faynt" and r["score"]==0 for r in trajectory_rows),
                          "draws":sum(r["opponent"]=="faynt" and r["score"]==.5 for r in trajectory_rows)},
          "with_eligible_prior":fit_overlay(base,players,trajectory_primary),
          "new_only":fit_overlay(base,players,trajectory_new)},
      "assigned_exclusion_identification":{"excluded_assigned_faynt_games":excluded_faynt,
          "all_exclusions_as_losses":point_overlay(base,players,identification_losses),
          "all_exclusions_as_wins":point_overlay(base,players,identification_wins),
          "interpretation":"Identification bounds only; exclusions remain absent from the preregistered primary."},
      "records":{"all":prior_rows+new_rows+assigned_exclusions,
                 "losses":[r for r in prior_rows+new_rows if r["eligible"] and r["score"]==0],
                  "excluded":[r for r in prior_rows+new_rows+assigned_exclusions if not r["eligible"]]},
      "limitations":["Local Dolphin edges are conditionally overlaid on a public graph from a different execution source.","Bootstrap treats the reconstructed public outcome multiset as the game sample; identities/order are unavailable from the API.","Point rank 1 is not proof that delta > 0; inspect both delta confidence intervals."]}
    args.out.write_text(json.dumps(result,indent=2,sort_keys=True)+"\n")
    print(json.dumps({"primary":result["primary"],"sensitivity_new_only":result["sensitivity_new_only"],"losses":len(result["records"]["losses"]),"excluded":len(result["records"]["excluded"])},indent=2))


if __name__=="__main__": main()
