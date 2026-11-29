#!/usr/bin/env python3
"""Paired CPU pilot: own-Fox greedy decode versus E2 short branching."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import platform
import sys
import time

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from planner import E2Selector, joint_topk, percentile


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def decode_pair(to_inputs, centers, dtype, own, opponent):
    out = np.zeros((1, 2), dtype=dtype)
    choices = {head: np.asarray([[own[head], opponent[head]]], dtype=np.int64)
               for head in own}
    to_inputs(choices, centers, out)
    return out


def final_metrics(initial, final) -> dict:
    lost_me = int(initial["me"]["stocks"]) - int(final["me"]["stocks"])
    lost_opp = int(initial["opp"]["stocks"]) - int(final["opp"]["stocks"])
    damage = ((float(final["opp"]["percent"]) - float(initial["opp"]["percent"]))
              - (float(final["me"]["percent"]) - float(initial["me"]["percent"])))
    return {
        "stocks_me": int(final["me"]["stocks"]),
        "stocks_opp": int(final["opp"]["stocks"]),
        "percent_me": float(final["me"]["percent"]),
        "percent_opp": float(final["opp"]["percent"]),
        "stock_differential": lost_opp - lost_me,
        "damage_differential": damage,
        "proxy_reward": (lost_opp - lost_me) + 0.01 * damage,
    }


def run_arm(model, ck, seed: int, stage_id: int, max_frame: int, arm: str,
            k: int, horizon: int, commit: int, prior_weight: float) -> dict:
    from meleebot.rl.env import SelfPlay, to_inputs
    from meleebot.rl.policy import Actor
    from meleebot.schema import CHARACTERS

    fox = CHARACTERS.index("FOX")
    env = SelfPlay(1, lambda rng, i: (stage_id, fox, fox), seed=seed,
                   max_frame=max_frame, ring=256)
    actors = [Actor(model, ck, [0], side, delay=0, rank="UNKNOWN", win=None,
                    temperature=1.0, device="cpu", graphs=False) for side in (0, 1)]
    dtype = env.env.raw_action_view.dtype["players"].base
    inputs = np.zeros((1, 2), dtype=dtype)
    selector = E2Selector(env.env, horizon, commit, prior_weight) if arm == "e2_search" else None
    frames, frame_id = env.frames.copy(), env.frame_id.copy()
    initial, final, ended = None, None, False
    decisions = changes = simulated = 0
    latencies, total_latencies = [], []
    wall0 = time.perf_counter()
    try:
        for _ in range(max_frame + 900):
            start, active = frame_id == 0, frame_id >= 0
            hidden = []
            for side in (0, 1):
                chars = env.chars if side == 0 else env.chars[:, ::-1]
                token = actors[side].tokens(frames[:, side], start, chars, env.stage)
                hidden.append(actors[side].hidden(token, start, active)[0])
            opponent = joint_topk(model, hidden[1], 1)[0]
            decision0 = time.perf_counter_ns()
            own_candidates = joint_topk(model, hidden[0], k if selector is not None else 1)
            chosen = 0
            pair0 = decode_pair(to_inputs, actors[0].centers, dtype,
                                own_candidates[0].choice, opponent.choice)
            if selector is not None and bool(active[0]):
                decoded = [decode_pair(to_inputs, actors[0].centers, dtype,
                                       c.choice, opponent.choice)[0, 0]
                           for c in own_candidates]
                chosen, diag = selector.select(own_candidates, decoded, pair0[0, 1])
                decisions += 1
                changes += int(diag["changed"])
                simulated += int(diag["simulated_frames"])
                latencies.append(diag["latency_ns"] / 1e6)
                total_latencies.append((time.perf_counter_ns() - decision0) / 1e6)
            inputs[:] = decode_pair(to_inputs, actors[0].centers, dtype,
                                    own_candidates[chosen].choice, opponent.choice)
            next_frames, done, fresh = env.step(inputs)
            frames, frame_id = next_frames.copy(), env.frame_id.copy()
            if initial is None and frame_id[0] >= 0:
                initial = frames[0, 0].copy()
            if done[0]:
                final = frames[0, 0].copy()
                ended = True
                break
        if final is None:
            final = frames[0, 0].copy()
        if initial is None:
            raise RuntimeError("simulator never reached a playable frame")
        metrics = final_metrics(initial, final)
        return {
            "arm": arm, "seed": seed, "stage_id": stage_id,
            "terminal": ended,
            "actual_frames": int(max(env.frame_id[0], 0)),
            "wall_seconds": time.perf_counter() - wall0,
            "metrics": metrics,
            "search": {
                "decisions": decisions, "changes": changes,
                "change_fraction": changes / decisions if decisions else 0.0,
                "simulated_frames": simulated,
                "branch_latency_ms_p50": percentile(latencies, 0.5),
                "branch_latency_ms_p95": percentile(latencies, 0.95),
                "total_overhead_ms_p50": percentile(total_latencies, 0.5),
                "total_overhead_ms_p95": percentile(total_latencies, 0.95),
            },
        }
    finally:
        env.close()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--source-root", type=Path, required=True,
                    help="sources/mateo19182__melee-llm/train")
    ap.add_argument("--prereg", type=Path, default=HERE / "prereg.json")
    ap.add_argument("--out", type=Path, default=HERE / "result.json")
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()
    if not 1 <= args.threads <= 2:
        raise ValueError("pilot is capped at 1-2 CPU threads")
    sys.path.insert(0, str(args.source_root.resolve()))
    from meleebot.model import load

    torch.set_num_threads(args.threads)
    prereg = json.loads(args.prereg.read_text(encoding="utf-8"))
    cfg = prereg["search"]
    sim = prereg["simulator"]
    model, ck = load(args.checkpoint, "cpu")
    if model.config.pos != "rope" or model.config.features != "v1" or model.config.context != 256:
        raise ValueError("checkpoint violates the frozen own-Fox ABI")
    stages = [31, 32]
    rows = []
    for i, seed in enumerate(sim["paired_seeds"]):
        stage = stages[i % len(stages)]
        for arm in prereg["arms"]:
            rows.append(run_arm(model, ck, seed, stage, sim["max_frame"], arm,
                                prereg["policy"]["k"], cfg["horizon_frames"],
                                cfg["commit_frames"], cfg["prior_weight"]))
    pairs = []
    for seed in sim["paired_seeds"]:
        a = {r["arm"]: r for r in rows if r["seed"] == seed}
        delta = (a["e2_search"]["metrics"]["proxy_reward"]
                 - a["greedy_no_search"]["metrics"]["proxy_reward"])
        pairs.append({"seed": seed, "search_minus_greedy_proxy_reward": delta})
    deltas = [p["search_minus_greedy_proxy_reward"] for p in pairs]
    result = {
        "schema": "own_fox_e2_search_pilot.v1",
        "scope": "paired deterministic melee-sim pilot; transparent proxy, not game strength",
        "checkpoint": {"path": prereg["policy"]["checkpoint"],
                       "sha256": sha256(args.checkpoint)},
        "prereg_sha256": sha256(args.prereg),
        "code_sha256": {"planner.py": sha256(HERE / "planner.py"),
                        "pilot.py": sha256(HERE / "pilot.py")},
        "runtime": {"platform": platform.platform(), "python": platform.python_version(),
                    "torch": torch.__version__, "threads": args.threads, "cuda": False},
        "runs": rows, "pairs": pairs,
        "summary": {
            "n_pairs": len(pairs), "mean_search_minus_greedy_proxy_reward": float(np.mean(deltas)),
            "median_search_minus_greedy_proxy_reward": float(np.median(deltas)),
            "search_better_pairs": sum(x > 0 for x in deltas),
            "search_equal_pairs": sum(x == 0 for x in deltas),
        },
        "limits": [
            "E2 sees a repeated current opponent action, not a learned opponent rollout.",
            "The terminal score is an uncalibrated stock/damage/stage-safety proxy.",
            "Four short simulator pairs cannot establish Dolphin or game strength.",
            "Search is evaluated only on the checkpoint hash recorded above."
        ],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(result["summary"], sort_keys=True))


if __name__ == "__main__":
    main()
