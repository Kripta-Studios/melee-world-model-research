#!/usr/bin/env python3
"""Post-hoc mechanism diagnosis for an inactive E2 selector."""
from __future__ import annotations
import argparse, hashlib, json, sys
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from pilot import decode_pair, sha256
from planner import E2Selector, joint_topk


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--source-root", type=Path, required=True)
    ap.add_argument("--prereg", type=Path, default=HERE / "diagnostic_prereg.json")
    ap.add_argument("--out", type=Path, default=HERE / "diagnostic_result.json")
    args = ap.parse_args()
    sys.path.insert(0, str(args.source_root.resolve()))
    from meleebot.model import load
    from meleebot.rl.env import SelfPlay, to_inputs
    from meleebot.rl.policy import Actor
    from meleebot.schema import CHARACTERS

    cfg = json.loads(args.prereg.read_text())
    if sha256(args.checkpoint) != cfg["checkpoint_sha256"]:
        raise ValueError("checkpoint hash does not match diagnostic prereg")
    torch.set_num_threads(2)
    model, ck = load(args.checkpoint, "cpu")
    fox = CHARACTERS.index("FOX")
    env = SelfPlay(1, lambda rng, i: (cfg["stage_id"], fox, fox),
                   seed=cfg["seed"], max_frame=cfg["actual_frames"], ring=256)
    actors = [Actor(model, ck, [0], side, delay=0, rank="UNKNOWN", win=None,
                    device="cpu", graphs=False) for side in (0, 1)]
    dtype = env.env.raw_action_view.dtype["players"].base
    selector = E2Selector(env.env, cfg["horizon_frames"], cfg["commit_frames"],
                          cfg["prior_weight"])
    frames, frame_id = env.frames.copy(), env.frame_id.copy()
    counts = {"decisions": 0, "all_raw_actions_identical": 0, "all_proxy_tied": 0,
              "tactical_prefers_alternative": 0, "regularized_prefers_alternative": 0,
              "prior_blocks_tactical_alternative": 0}
    proxy_ranges, prior_gaps = [], []
    try:
        while counts["decisions"] < cfg["actual_frames"]:
            start, active = frame_id == 0, frame_id >= 0
            hidden = []
            for side in (0, 1):
                chars = env.chars if side == 0 else env.chars[:, ::-1]
                tok = actors[side].tokens(frames[:, side], start, chars, env.stage)
                hidden.append(actors[side].hidden(tok, start, active)[0])
            candidates = joint_topk(model, hidden[0], cfg["k"])
            opponent = joint_topk(model, hidden[1], 1)[0]
            pair = decode_pair(to_inputs, actors[0].centers, dtype,
                               candidates[0].choice, opponent.choice)
            if active[0]:
                decoded = [decode_pair(to_inputs, actors[0].centers, dtype,
                                       c.choice, opponent.choice)[0, 0]
                           for c in candidates]
                selected, diag = selector.select(candidates, decoded, pair[0, 1])
                raw = [x.tobytes() for x in decoded]
                tactical = np.asarray(diag["tactical_proxy"])
                tactical_best = int(np.argmax(tactical))
                counts["decisions"] += 1
                counts["all_raw_actions_identical"] += len(set(raw)) == 1
                counts["all_proxy_tied"] += bool(np.allclose(tactical, tactical[0], atol=1e-12))
                counts["tactical_prefers_alternative"] += tactical_best != 0
                counts["regularized_prefers_alternative"] += selected != 0
                counts["prior_blocks_tactical_alternative"] += tactical_best != 0 and selected == 0
                proxy_ranges.append(float(tactical.max() - tactical.min()))
                prior_gaps.append(float(candidates[0].logp - candidates[tactical_best].logp))
            next_frames, done, fresh = env.step(pair)
            frames, frame_id = next_frames.copy(), env.frame_id.copy()
            if done[0] and counts["decisions"] < cfg["actual_frames"]:
                raise RuntimeError("diagnostic episode ended before requested decisions")
    finally:
        env.close()
    n = counts["decisions"]
    result = {
        "schema": "own_fox_e2_search_posthoc_diagnostic_result.v1",
        "scope": "new-seed post-hoc mechanism diagnosis; greedy trajectory only",
        "checkpoint_sha256": cfg["checkpoint_sha256"], "prereg_sha256": sha256(args.prereg),
        "counts": counts,
        "fractions": {k: v / n for k, v in counts.items() if k != "decisions"},
        "proxy_range": {"max": max(proxy_ranges), "mean": float(np.mean(proxy_ranges))},
        "prior_gap_to_tactical_best": {"max": max(prior_gaps), "mean": float(np.mean(prior_gaps))},
        "conclusion_rule": "No adjusted evaluation unless tactical_prefers_alternative > 0.",
    }
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(json.dumps(result["counts"], sort_keys=True))


if __name__ == "__main__": main()
