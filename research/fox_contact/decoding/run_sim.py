#!/usr/bin/env python3
"""Paired closed-loop evaluation of causal decoders against an active rival."""
from __future__ import annotations
import argparse, hashlib, json, os, platform, sys, time
from pathlib import Path
import numpy as np
import torch

from decoder import HEADS, action_key, decode, decode_contact

SEEDS = (612901, 612902, 612903, 612904, 612905, 612906)
STAGES = (31, 32)
ARMS = ("baseline", "top_p", "change_ranked", "contact_buffer")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()


def role_seed(seed: int, side: int, role: str) -> int:
    return seed * 1009 + side * 101 + (11 if role == "candidate" else 37)


def final_outcome(initial, final, cumulative_dealt, cumulative_taken, first_hit,
                  candidate_auto_ko, opponent_auto_ko):
    margin = int(final["me"]["stocks"]) - int(final["opp"]["stocks"])
    damage = cumulative_dealt - cumulative_taken
    key_me = (int(final["me"]["stocks"]), -float(final["me"]["percent"]))
    key_op = (int(final["opp"]["stocks"]), -float(final["opp"]["percent"]))
    return {"stocks_candidate": int(final["me"]["stocks"]),
            "stocks_opponent": int(final["opp"]["stocks"]), "stock_margin": margin,
            "positive_damage_dealt": cumulative_dealt, "positive_damage_taken": cumulative_taken,
            "made_contact": cumulative_dealt > 0, "first_hit": first_hit,
            "candidate_auto_ko": candidate_auto_ko, "opponent_auto_ko": opponent_auto_ko,
            "damage_margin": damage, "score": .5 if key_me == key_op else float(key_me > key_op)}


def run_one(model, ck, seed, stage, side, arm, max_frame):
    from meleebot.rl.env import SelfPlay, to_inputs
    from meleebot.rl.policy import Actor
    from meleebot.schema import CHARACTERS
    fox = CHARACTERS.index("FOX")
    env = SelfPlay(1, lambda rng, i: (stage, fox, fox), seed=seed, max_frame=max_frame, ring=256)
    actors = [Actor(model, ck, [0], s, delay=0, rank="UNKNOWN", win=None,
                    temperature=1., device="cpu", graphs=False) for s in (0, 1)]
    gens = {r: torch.Generator().manual_seed(role_seed(seed, side, r))
            for r in ("candidate", "opponent")}
    inputs = np.zeros((1, 2), env.env.raw_action_view.dtype["players"].base)
    previous = {r: None for r in gens}; frames, frame_id = env.frames.copy(), env.frame_id.copy()
    press_phase = True
    initial = final = None; active_frames = transitions = attacks = interventions = 0
    cumulative_dealt = cumulative_taken = dealt_since_stock = taken_since_stock = 0.0
    first_hit = None; candidate_auto_ko = opponent_auto_ko = 0
    unique = set(); trajectory = hashlib.sha256(); wall0 = time.perf_counter()
    try:
        for _ in range(max_frame + 900):
            start, active = frame_id == 0, frame_id >= 0
            chosen = {}
            for role, actor_side in (("candidate", side), ("opponent", 1 - side)):
                actor = actors[actor_side]
                chars = env.chars if actor_side == 0 else env.chars[:, ::-1]
                tok = actor.tokens(frames[:, actor_side], start, chars, env.stage)
                hidden = actor.hidden(tok, start, active)[0]
                if role == "candidate" and arm == "contact_buffer":
                    f = frames[0, side]
                    dx = float(f["opp"]["pos"][0] - f["me"]["pos"][0])
                    dy = float(f["opp"]["pos"][1] - f["me"]["pos"][1])
                    proposal, meta, press_phase = decode_contact(
                        model, hidden, gens[role], previous[role], actors[0].centers, dx, dy, press_phase)
                else:
                    proposal, meta = decode(model, hidden, gens[role], arm if role == "candidate" else "baseline",
                                            previous[role])
                chosen[role] = proposal.action; previous[role] = proposal.action
                if role == "candidate": interventions += int(meta["intervened"])
            heads = {h: np.zeros((1, 2), np.int64) for h in HEADS}
            for h in HEADS:
                heads[h][0, side] = chosen["candidate"][h]
                heads[h][0, 1 - side] = chosen["opponent"][h]
            to_inputs(heads, actors[0].centers, inputs)
            before = frames[0, side].copy()
            out, done, _ = env.step(inputs); frames, frame_id = out.copy(), env.frame_id.copy()
            if bool(active[0]):
                now = action_key(chosen["candidate"]); unique.add(now)
                transitions += int(active_frames > 0 and now != last)
                attacks += int(chosen["candidate"]["buttons"] != 0 or chosen["candidate"]["cstick"] != 0)
                last = now; active_frames += 1; trajectory.update(inputs[0].tobytes())
                current = frames[0, side].copy()
                if initial is None: initial = current.copy()
                dealt = max(float(current["opp"]["percent"]) - float(before["opp"]["percent"]), 0.0)
                taken = max(float(current["me"]["percent"]) - float(before["me"]["percent"]), 0.0)
                cumulative_dealt += dealt; cumulative_taken += taken
                dealt_since_stock += dealt; taken_since_stock += taken
                if first_hit is None and (dealt > 0 or taken > 0):
                    first_hit = "candidate" if dealt > 0 and taken == 0 else ("opponent" if taken > 0 and dealt == 0 else "trade")
                if int(current["me"]["stocks"]) < int(before["me"]["stocks"]):
                    candidate_auto_ko += int(taken_since_stock == 0); taken_since_stock = 0.0
                if int(current["opp"]["stocks"]) < int(before["opp"]["stocks"]):
                    opponent_auto_ko += int(dealt_since_stock == 0); dealt_since_stock = 0.0
            if done[0]: final = frames[0, side].copy(); break
        if initial is None: raise RuntimeError("no active frame")
        if final is None: final = frames[0, side].copy()
        return {"seed": seed, "stage": stage, "candidate_side": side, "arm": arm,
                "active_frames": active_frames, "wall_seconds": time.perf_counter() - wall0,
                "decoder": {"interventions": interventions, "intervention_rate": interventions / active_frames},
                "activity": {"unique_actions": len(unique), "transition_rate": transitions / active_frames,
                             "attack_input_rate": attacks / active_frames},
                "outcome": final_outcome(initial, final, cumulative_dealt, cumulative_taken, first_hit,
                                          candidate_auto_ko, opponent_auto_ko),
                "trajectory_sha256": trajectory.hexdigest()}
    finally: env.close()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--source-root", type=Path, required=True); ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-frame", type=int, default=1800); ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args();
    if a.out.exists(): ap.error("output exists")
    sys.path.insert(0, str(a.source_root)); os.environ.setdefault("OMP_NUM_THREADS", str(a.threads))
    from meleebot.model import load
    torch.set_num_threads(a.threads); model, ck = load(a.checkpoint, "cpu")
    rows = []
    for i, seed in enumerate(SEEDS):
        for side in (0, 1):
            for arm in ARMS:
                row = run_one(model, ck, seed, STAGES[i % 2], side, arm, a.max_frame); rows.append(row)
                print(seed, side, arm, row["outcome"]["stock_margin"], flush=True)
    summary = {}
    for arm in ARMS:
        part = [r for r in rows if r["arm"] == arm]
        scores = [r["outcome"]["score"] for r in part]
        summary[arm] = {"n": len(part), "wins": sum(s == 1 for s in scores),
                        "draws": sum(s == .5 for s in scores), "losses": sum(s == 0 for s in scores),
                        "score": float(np.mean(scores)),
                        "mean_stock_margin": float(np.mean([r["outcome"]["stock_margin"] for r in part])),
                        "mean_damage_margin": float(np.mean([r["outcome"]["damage_margin"] for r in part])),
                        "contact_cells": sum(r["outcome"]["made_contact"] for r in part),
                        "first_hit_candidate": sum(r["outcome"]["first_hit"] == "candidate" for r in part),
                        "first_hit_opponent": sum(r["outcome"]["first_hit"] == "opponent" for r in part),
                        "first_hit_trade": sum(r["outcome"]["first_hit"] == "trade" for r in part),
                        "candidate_auto_ko": sum(r["outcome"]["candidate_auto_ko"] for r in part),
                        "opponent_auto_ko": sum(r["outcome"]["opponent_auto_ko"] for r in part),
                        "transition_rate": float(np.mean([r["activity"]["transition_rate"] for r in part])),
                        "attack_input_rate": float(np.mean([r["activity"]["attack_input_rate"] for r in part])),
                        "intervention_rate": float(np.mean([r["decoder"]["intervention_rate"] for r in part]))}
    base = {(r["seed"], r["candidate_side"]): r for r in rows if r["arm"] == "baseline"}
    pairs = [{"seed": r["seed"], "candidate_side": r["candidate_side"], "arm": r["arm"],
              "stock_delta_vs_baseline": r["outcome"]["stock_margin"] - base[(r["seed"], r["candidate_side"])]["outcome"]["stock_margin"],
              "score_delta_vs_baseline": r["outcome"]["score"] - base[(r["seed"], r["candidate_side"])]["outcome"]["score"]}
             for r in rows if r["arm"] != "baseline"]
    result = {"schema": "own_fox_causal_decoding.v1", "checkpoint": {"sha256": sha256(a.checkpoint)},
              "design": {"seeds": list(SEEDS), "stages": list(STAGES), "candidate_sides": [0, 1],
                         "opponent": "active identical own checkpoint, upstream T=1 autoregressive sampling",
                         "arms": list(ARMS), "max_frame": a.max_frame},
              "runtime": {"platform": platform.platform(), "python": platform.python_version(),
                          "torch": torch.__version__, "threads": a.threads},
              "summary": summary, "pairs": pairs, "runs": rows,
              "limits": ["exploratory simulator-only comparison", "no forced ranking or Dolphin strength claim",
                         "same checkpoint on both sides; opponent reacts to each changed trajectory"]}
    a.out.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(json.dumps(summary, sort_keys=True), flush=True)


if __name__ == "__main__": main()
