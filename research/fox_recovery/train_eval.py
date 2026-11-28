from __future__ import annotations

import argparse, json, platform, time
from collections import Counter
from pathlib import Path

import numpy as np
import model as M


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", default=str(Path(__file__).with_name("result.json")))
    ap.add_argument("--weights", default=str(Path(__file__).with_name("weights.npz")))
    a = ap.parse_args()
    t0 = time.perf_counter()
    arrs, games = M.load_cache(a.cache)
    train, val = [g for g in games if g["split"] == "train"], [g for g in games if g["split"] == "val"]
    tr = [M.game_examples(arrs, g) for g in train]
    F, A, Y, C, H = [np.concatenate([x[i] for x in tr]) for i in range(5)]
    model = M.Logistic(l2=3.0).fit(F, A, Y)
    support = Counter((int(c), int(act)) for c, act in zip(C, A))
    guard_rates = {b: float(Y[H == b].mean()) if np.any(H == b) else float(Y.mean()) for b in (False, True)}
    per_game, all_y, all_p, all_guard, recs = [], [], [], [], []
    for g in val:
        f, act, y, cell, hand = M.game_examples(arrs, g)
        p = model.predict(f, act)
        pg = np.array([guard_rates[bool(x)] for x in hand])
        p0, p1 = model.predict(f, np.zeros(len(f))), model.predict(f, np.ones(len(f)))
        choice = np.array([M.select_action(a0, a1, cell=c, support=support, min_support=30, margin=.05)
                           for a0, a1, c in zip(p0, p1, cell)])
        intervention = (choice >= 0) & (choice != act)
        m, mg = M.metrics(y, p), M.metrics(y, pg)
        per_game.append({"game": g["sha1"][:10], "model": m, "manual_guard": mg,
                         "eligible_fraction": float((choice >= 0).mean()),
                         "intervention_fraction": float(intervention.mean())})
        all_y.append(y); all_p.append(p); all_guard.append(pg); recs.append(choice)
    y, p, pg = map(np.concatenate, (all_y, all_p, all_guard))
    choice = np.concatenate(recs)
    agg, manual = M.metrics(y, p), M.metrics(y, pg)
    macro = {name: float(np.mean([r["model"][name] for r in per_game if r["model"][name] is not None]))
             for name in ("auc", "brier", "logloss")}
    manual_macro = {name: float(np.mean([r["manual_guard"][name] for r in per_game
                                        if r["manual_guard"][name] is not None]))
                    for name in ("auc", "brier", "logloss")}
    eligible = float((choice >= 0).mean())
    intervention = float(np.mean([r["intervention_fraction"] for r in per_game]))
    brier_wins = sum(r["model"]["brier"] < r["manual_guard"]["brier"] for r in per_game)
    gate = {"macro_game_auc_ge_0_60": macro["auc"] >= .60,
            "brier_beats_guard_majority_games": brier_wins > len(per_game)/2,
            "eligible_ge_0_05": eligible >= .05,
            "intervention_le_0_25": intervention <= .25}
    result = {"schema":"fox_recovery_observational_v1", "scope":"train fit; val by game; no test; non-causal",
              "environment":{"platform":platform.platform(),"numpy":np.__version__},
              "design":{"horizon_frames":60,"temporal_contract":"state/features <=F; action=u(F+1); label loss in (F,F+60]",
                        "actions":{"0":"stay |joy_x|<=16","1":"inward center-relative>=24"},
                        "min_support_per_action_cell":30,"abstain_margin":.05,
                        "features":["abs_x","y","inward_vx","vy","jumps","percent","action_id","joy_y"]},
              "train":{"games":len(train),"examples":len(Y),"outcome_prevalence":float(Y.mean()),
                       "support_cells":len(support)}, "val":{"games":len(val),"aggregate":agg,
                       "aggregate_is_frame_weighted_descriptive_only":True,"macro_by_game":macro,
                       "manual_guard":manual,"manual_macro_by_game":manual_macro,
                       "brier_game_wins":brier_wins,"per_game":per_game,
                       "eligible_fraction":eligible,"mean_intervention_fraction":intervention},
              "gate":{"status":"PASS" if all(gate.values()) else "STOP","rules":gate,
                      "failed":[k for k,v in gate.items() if not v]},
              "limitations":["conditional observational risk is not a causal action effect",
                             "selection is allowed only in train-supported cells; otherwise proposal passthrough"],
              "elapsed_seconds":time.perf_counter()-t0}
    Path(a.out).write_text(json.dumps(result,indent=2,sort_keys=True)+"\n")
    np.savez(a.weights, coef=model.coef, mean=model.mean, sd=model.sd,
             support=np.array([(c,act,n) for (c,act),n in support.items()],np.int64))
    print(json.dumps(result,indent=2,sort_keys=True))
    if result["gate"]["status"] != "PASS": raise SystemExit(2)

if __name__ == "__main__": main()
