#!/usr/bin/env python3
"""Same E2 budget using portable same-match EnvBatch checkpoint/rollback."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import platform

from benchmark import (CANDIDATES, CANDIDATE_BUDGETS, HORIZONS, PortableMatch,
                       rollout, summary_ns, time_call)


def rollback_observe(match, checkpoint):
    match.env.rollback(0, checkpoint)
    if match.env.t >= match.env.length:
        match.env.reset_cursor()
    match.env.observe()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--repeats", type=int, default=30)
    args = parser.parse_args()
    match = PortableMatch("FOX", "FOX", "FINAL_DESTINATION", seed=20261129,
                          data_dir=args.data_dir)
    try:
        from melee_brute import fox
        root = fox.corner(match, gap=11.5, hop=9)
        match.load(root)
        workspace = match.env.checkpoint(0)
        checkpoint_bytes = workspace.nbytes

        for _ in range(5):
            match.env.checkpoint(0, out=workspace)
            rollout(match, CANDIDATES[0][1], 8)
            rollback_observe(match, workspace)

        allocating = []
        reuse = []
        rollback = []
        for _ in range(100):
            match.load(root)
            allocating.extend(time_call(lambda: match.env.checkpoint(0), 1))
            reuse.extend(time_call(lambda: match.env.checkpoint(0, out=workspace), 1))
            match.step(CANDIDATES[1][1])
            rollback.extend(time_call(lambda: rollback_observe(match, workspace), 1))

        latency = {}
        for horizon in HORIZONS:
            for budget in CANDIDATE_BUDGETS:
                selected = CANDIDATES[:budget]

                def decision():
                    match.env.checkpoint(0, out=workspace)
                    for _, action in selected:
                        rollback_observe(match, workspace)
                        rollout(match, action, horizon)
                        players = match.players()
                        _ = (float(players[0]["percent"]), float(players[1]["percent"]))
                    rollback_observe(match, workspace)

                samples = []
                for _ in range(args.repeats):
                    match.load(root)
                    samples.extend(time_call(decision, 1))
                latency[f"k{budget}_h{horizon}"] = {
                    "candidate_budget": budget, "horizon_frames": horizon,
                    "simulated_frames": budget * horizon, **summary_ns(samples),
                }

        exactness = {}
        for horizon in HORIZONS:
            match.load(root)
            checkpoint = match.env.checkpoint(0)
            hashes = {}
            repeats = []
            for name, action in CANDIDATES:
                rollback_observe(match, checkpoint)
                rollout(match, action, horizon)
                first = match.save()
                rollback_observe(match, checkpoint)
                rollout(match, action, horizon)
                second = match.save()
                repeats.append(first == second)
                hashes[name] = hashlib.sha256(first).hexdigest()
            exactness[str(horizon)] = {
                "all_repeat_byte_equal": all(repeats),
                "unique_candidate_endpoints": len(set(hashes.values())),
                "endpoint_sha256": hashes,
            }

        output = {
            "schema": "e2_melee_brute_checkpoint_branch_cost.v1",
            "scope": "portable same-match checkpoint/rollback latency; no value/regret estimate",
            "platform": {"system": platform.system(), "machine": platform.machine(),
                         "python": platform.python_version()},
            "root_savestate_sha256": hashlib.sha256(root).hexdigest(),
            "checkpoint_bytes": checkpoint_bytes,
            "budget": {"candidate_counts": list(CANDIDATE_BUDGETS),
                       "horizon_frames": list(HORIZONS),
                       "decision_samples_per_cell": args.repeats},
            "primitive_latency": {
                "checkpoint_allocating": summary_ns(allocating),
                "checkpoint_preallocated": summary_ns(reuse),
                "rollback_and_observe": summary_ns(rollback),
            },
            "branch_decision_latency": latency,
            "causal_replay_check": exactness,
            "contract": "EnvBatch.checkpoint/rollback full same-match copy; not serialized and not the Linux-only msl_brute take-back",
        }
        args.out.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n")
        print(json.dumps({"cells": len(latency), "checkpoint_bytes": checkpoint_bytes,
                          "exact": all(x["all_repeat_byte_equal"] for x in exactness.values())},
                         sort_keys=True))
    finally:
        match.close()


if __name__ == "__main__":
    main()
