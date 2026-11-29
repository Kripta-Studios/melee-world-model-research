#!/usr/bin/env python3
"""Fresh-seed, both-orientation long-horizon evaluation of the frozen counter."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_name, "8")

import numpy as np
import torch

from experiment import Params, install_paths, play_batch, sha256


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--brute", type=Path, required=True)
    p.add_argument("--own-checkpoint", type=Path, required=True)
    p.add_argument("--search-result", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seeds", type=int, default=4)
    p.add_argument("--seed-base", type=int, default=59261100)
    p.add_argument("--max-frame", type=int, default=2400)
    a = p.parse_args()
    if a.out.exists():
        p.error("output exists")
    install_paths(a.source, a.brute, a.repo)
    torch.set_num_threads(8)
    frozen = json.loads(a.search_result.read_text())
    best = np.asarray(frozen["search"]["best_z"], np.float64)
    param = Params.from_z(best)
    params, seeds, stages, baseline, sides = [], [], [], [], []
    for rep in range(a.seeds):
        for side in (0, 1):
            for control in (False, True):
                params.append(param); seeds.append(a.seed_base + rep)
                stages.append((31, 32)[rep % 2]); baseline.append(control); sides.append(side)
    run = play_batch(a.source, a.own_checkpoint, params, seeds, stages, baseline,
                     a.max_frame, a.seed_base + 999, sides)
    candidate = [g for g in run["games"] if not g["baseline"]]
    control = [g for g in run["games"] if g["baseline"]]
    paired = []
    for seed in sorted(set(seeds)):
        for side in (0, 1):
            c = next(g for g in candidate if g["seed"] == seed and g["candidate_side"] == side)
            b = next(g for g in control if g["seed"] == seed and g["candidate_side"] == side)
            paired.append({"seed": seed, "candidate_side": side,
                           "score_delta": c["score"] - b["score"],
                           "stock_margin_delta": c["stock_margin"] - b["stock_margin"],
                           "return_delta": c["rollout_return"] - b["rollout_return"]})
    out = {"schema": "fox_contact_counter_long_eval.v1",
           "candidate": {"name": "OWN Fox counter", "checkpoint_sha256": sha256(a.own_checkpoint),
                         "selector_params": param.__dict__},
           "opponent": {"name": "Faynt-10M-Arena", "role": "frozen rival, never candidate"},
           "design": {"fresh_seeds": sorted(set(seeds)), "both_candidate_sides": True,
                      "paired_control": "same OWN checkpoint without tactical selector",
                      "max_frame": a.max_frame},
           "candidate_score": float(sum(g["score"] for g in candidate)),
           "control_score": float(sum(g["score"] for g in control)),
           "candidate_wins": sum(g["score"] == 1 for g in candidate),
           "control_wins": sum(g["score"] == 1 for g in control),
           "candidate_mean_stock_margin": float(np.mean([g["stock_margin"] for g in candidate])),
           "control_mean_stock_margin": float(np.mean([g["stock_margin"] for g in control])),
           "paired": paired, "run": run}
    a.out.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    print(json.dumps({k: out[k] for k in ("candidate_score", "control_score", "candidate_wins",
                                          "control_wins", "candidate_mean_stock_margin",
                                          "control_mean_stock_margin")}), flush=True)


if __name__ == "__main__":
    main()
