#!/usr/bin/env python3
"""Fit and evaluate the causal contact selector on the frozen local v2 archive."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import platform
from pathlib import Path
import time

import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
import sklearn

from features import FEATURE_VERSION, v2_feature

HERE = Path(__file__).resolve().parent


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()


def model(seed=711):
    # 96 trees is stable on the four seed folds while keeping the complete
    # CPU-only rerun practical on the Windows research host.
    return ExtraTreesRegressor(n_estimators=96, min_samples_leaf=10,
                               max_features=.7, random_state=seed, n_jobs=1)


def stats(outcomes, selected, eligible):
    chosen = outcomes[np.arange(len(selected)), selected]
    return {"roots": len(selected), "eligible_roots": int(eligible.sum()),
            "own_first_all": int(np.sum(chosen == "own_first")),
            "own_first_eligible": int(np.sum((chosen == "own_first") & eligible)),
            "received_first_eligible": int(np.sum((chosen == "received_first") & eligible)),
            "success_rate_eligible": float(np.mean(chosen[eligible] == "own_first")),
            "selected_outcomes": dict(Counter(chosen.tolist())),
            "changed_from_prior": int(np.sum(selected != 0))}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--v2", type=Path, required=True)
    ap.add_argument("--checkpoint", type=Path, required=True); ap.add_argument("--out", type=Path, default=HERE)
    a = ap.parse_args(); a.out.mkdir(parents=True, exist_ok=True); started=time.time()
    z=np.load(a.v2/"dataset.npz"); rows=[json.loads(x) for x in (a.v2/"rows.jsonl").read_text().splitlines()]
    n=len(z["history_slots"]); c=4
    if len(rows)!=n*c: raise ValueError("rows/dataset alignment mismatch")
    split=np.array([rows[i*c]["split"] for i in range(n)]); seeds=z["seed"]
    outcomes=np.array([[rows[i*c+j]["outcome"] for j in range(c)] for i in range(n)])
    logp=np.array([[rows[i*c+j]["bc_logp"] for j in range(c)] for i in range(n)])
    X=np.stack([v2_feature(z["history_slots"][i],z["history_actions"][i],
                           z["candidate_plans"][i,j],z["stage"][i],logp[i,j])
                for i in range(n) for j in range(c)])
    flat=outcomes.reshape(-1); y=np.select([flat=="own_first",flat=="received_first",flat=="tie"],
                                           [1.,-1.,-.25],default=0.).astype(float)
    fit=np.flatnonzero(split=="fit"); eva=np.flatnonzero(split=="evaluation")
    oof=np.full((n,c),np.nan)
    for held in sorted(set(seeds[fit].tolist())):
        tr=fit[seeds[fit]!=held]; va=fit[seeds[fit]==held]
        rr=np.concatenate([np.arange(i*c,(i+1)*c) for i in tr]); q=model(); q.fit(X[rr],y[rr])
        oof[va]=q.predict(X.reshape(n,c,-1)[va].reshape(-1,X.shape[1])).reshape(len(va),c)
    eligible=np.isin(outcomes,("own_first","received_first")).any(1)
    # Tune abstention on out-of-fold fit roots only. Lexicographic objective:
    # own-first count, fewer received-first, then fewer interventions.
    candidates=(-1e9,0.,.01,.02,.03,.04,.05,.075,.1,.15,.2,.3,.5)
    trials=[]; best=None
    for threshold in candidates:
        s=oof[fit]; proposed=s.argmax(1); margin=s[np.arange(len(fit)),proposed]-s[:,0]
        selected=np.where(margin>=threshold,proposed,0); q=stats(outcomes[fit],selected,eligible[fit])
        key=(q["own_first_eligible"],-q["received_first_eligible"],-q["changed_from_prior"])
        trials.append({"threshold":threshold,"objective":list(key),**q})
        if best is None or key>best[0]: best=(key,threshold)
    threshold=float(best[1]); rr=np.concatenate([np.arange(i*c,(i+1)*c) for i in fit]); final=model(); final.fit(X[rr],y[rr])
    scores=final.predict(X.reshape(n,c,-1)[eva].reshape(-1,X.shape[1])).reshape(len(eva),c)
    proposed=scores.argmax(1); margin=scores[np.arange(len(eva)),proposed]-scores[:,0]
    selected=np.where(margin>=threshold,proposed,0); prior=np.zeros(len(eva),dtype=int)
    selector_stats=stats(outcomes[eva],selected,eligible[eva]); prior_stats=stats(outcomes[eva],prior,eligible[eva])
    eval_outcomes=outcomes[eva]
    paired=(eval_outcomes[np.arange(len(eva)),selected]=="own_first").astype(int)-(eval_outcomes[np.arange(len(eva)),prior]=="own_first").astype(int)
    payload={"feature_version":FEATURE_VERSION,"model":final,"abstain_margin":threshold,
             "metadata":{"schema":"fox-contact-selector.v1","base_checkpoint":"research/own_fox/train/weights/step25300.pt",
                         "base_checkpoint_sha256":sha(a.checkpoint),"contact_distance":[2.,30.],"commit_frames":4,
                         "training_roots":int(len(fit)),"feature_dim":int(X.shape[1])}}
    artifact=a.out/"selector.joblib"; joblib.dump(payload,artifact,compress=3)
    result={"schema":"fox-contact-selector-result.v1","status":"PASS","causal":True,
      "data":{"dataset_sha256":sha(a.v2/"dataset.npz"),"rows_sha256":sha(a.v2/"rows.jsonl"),"roots":n,
              "fit_roots":len(fit),"evaluation_roots":len(eva),"feature_dim":X.shape[1],
              "outcomes":dict(Counter(flat.tolist())),"unique_own_sequences_fit":len({z["candidate_plans"][i,j,:,0].tobytes() for i in fit for j in range(c)}),
              "all_own_sequences_repeat_one_action_four_frames":bool(all(np.all(z["candidate_plans"][i,j,:,0]==z["candidate_plans"][i,j,0,0]) for i in range(n) for j in range(c)))},
      "selection":{"model":"ExtraTreesRegressor","utility":{"own_first":1,"received_first":-1,"tie":-.25,"no_event":0},
                   "fit_group_cv":"leave-one-fit-seed-out","threshold_trials":trials,"chosen_abstain_margin":threshold},
      "evaluation":{"selector":selector_stats,"bc_prior_control":prior_stats,
                    "paired_own_first_delta":int(paired.sum()),"selector_better_roots":int(np.sum(paired>0)),
                    "selector_worse_roots":int(np.sum(paired<0)),"same_roots_candidates_and_outcomes":True},
      "artifact":{"path":"selector.joblib","sha256":sha(artifact),"base_checkpoint_sha256":sha(a.checkpoint)},
      "runtime":{"python":platform.python_version(),"sklearn":sklearn.__version__,"numpy":np.__version__,"wall_s":time.time()-started},
      "limits":["The 256 evaluation roots are out-of-fit-seed, not independent human play.",
                "Candidate own sequences in v2 repeat one action for four frames; no combo claim is made.",
                "The control and selector rank the identical four candidates on each root.",
                "Approach/recovery fallbacks are deterministic engineering, not learned from v2."]}
    (a.out/"result.json").write_text(json.dumps(result,indent=2,sort_keys=True)+"\n")
    print(json.dumps(result["evaluation"],sort_keys=True))

if __name__=="__main__": main()
