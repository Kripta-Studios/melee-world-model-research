#!/usr/bin/env python3
"""Paired closed-loop simulator comparison for the preregistered Fox arms."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT / "train"), str(ROOT / "adapter")]
from adapter import CausalChunkController  # noqa: E402
from model import load_checkpoint  # noqa: E402

SEEDS = tuple(range(42600, 42608))
STAGES = (31, 32)
HEADS = ("shoulder", "cstick", "stick", "buttons")


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def expose_trunk(model):
    trunk = model.trunk_model
    trunk.out, trunk.given = model.out[0], model.given[0]
    return trunk


def choice_dict(choice):
    return {name: np.asarray([int(choice[i])], np.int64) for i, name in enumerate(HEADS)}


def final_metrics(initial, final):
    lost_me = int(initial["me"]["stocks"]) - int(final["me"]["stocks"])
    lost_opp = int(initial["opp"]["stocks"]) - int(final["opp"]["stocks"])
    dealt = float(final["opp"]["percent"]) - float(initial["opp"]["percent"])
    received = float(final["me"]["percent"]) - float(initial["me"]["percent"])
    return {"stocks_me": int(final["me"]["stocks"]), "stocks_opp": int(final["opp"]["stocks"]),
            "percent_me": float(final["me"]["percent"]), "percent_opp": float(final["opp"]["percent"]),
            "stock_differential": lost_opp - lost_me, "damage_differential": dealt - received,
            "proxy_reward": lost_opp - lost_me + .01 * (dealt - received)}


@torch.inference_mode()
def run_cell(candidate_path, control_path, arm, seed, stage, candidate_side, max_frame):
    from meleebot.rl.env import SelfPlay, to_inputs
    from meleebot.rl.policy import Actor
    from meleebot.schema import CHARACTERS
    cand, cand_ck = load_checkpoint(candidate_path, "cpu")
    opp, opp_ck = load_checkpoint(control_path, "cpu")
    fox = CHARACTERS.index("FOX")
    env = SelfPlay(1, lambda rng, i: (stage, fox, fox), seed=seed, max_frame=max_frame, ring=256)
    actors = [None, None]
    actors[candidate_side] = Actor(expose_trunk(cand), cand_ck, [0], candidate_side, delay=0,
                                   rank="UNKNOWN", win=None, temperature=1, device="cpu", graphs=False)
    opponent_side = 1 - candidate_side
    actors[opponent_side] = Actor(expose_trunk(opp), opp_ck, [0], opponent_side, delay=0,
                                  rank="UNKNOWN", win=None, temperature=1, device="cpu", graphs=False)
    state = CausalChunkController(arm)
    inputs = np.zeros((1, 2), env.env.raw_action_view.dtype["players"].base)
    frames, frame_id = env.frames.copy(), env.frame_id.copy()
    initial = final = previous = None; root_sha = None; active_frames = contacts = first_damage = 0
    unique, transitions, last_choice = set(), 0, None
    wall = time.perf_counter()
    try:
        for _ in range(max_frame + 900):
            start, active = frame_id == 0, frame_id >= 0
            if bool(start[0]): state = CausalChunkController(arm)
            hidden = [None, None]
            for side in (0, 1):
                chars = env.chars if side == 0 else env.chars[:, ::-1]
                token = actors[side].tokens(frames[:, side], start, chars, env.stage)
                hidden[side] = actors[side].hidden(token, start, active)
            current = frames[0, candidate_side].copy()
            def proposal(): return cand.greedy_plan_from_hidden(hidden[candidate_side])[0][0].cpu().numpy()
            candidate_choice, _audit = state.act(current, proposal)
            opponent_choice = opp.greedy_plan_from_hidden(hidden[opponent_side])[0][0, 0].cpu().numpy()
            choices = {name: np.zeros((1, 2), np.int64) for name in HEADS}
            for i, name in enumerate(HEADS):
                choices[name][0, candidate_side] = candidate_choice[i]
                choices[name][0, opponent_side] = opponent_choice[i]
            if bool(active[0]):
                to_inputs(choices, cand.stick_centers.cpu().numpy(), inputs)
            else:
                inputs.fill(0)  # identical raw-neutral countdown for every arm
            next_frames, done, _fresh = env.step(inputs); frames, frame_id = next_frames.copy(), env.frame_id.copy()
            if bool(active[0]):
                active_frames += 1; key = tuple(map(int, candidate_choice)); unique.add(key)
                if last_choice is not None and key != last_choice: transitions += 1
                last_choice = key
                now = frames[0, candidate_side].copy()
                if initial is None:
                    initial = current.copy()
                    # Countdown controllers differ by policy but have not yet
                    # affected play. Match the causal player state, not pads.
                    root_payload = (current["me"].tobytes() + current["opp"].tobytes() +
                                    np.asarray([stage, int(frame_id[0]), *env.chars[0]], np.int64).tobytes())
                    root_sha = hashlib.sha256(root_payload).hexdigest()
                if previous is not None:
                    damaged = (float(now["me"]["percent"]) > float(previous["me"]["percent"]) or
                               float(now["opp"]["percent"]) > float(previous["opp"]["percent"]))
                    if damaged:
                        contacts += 1
                        if not first_damage: first_damage = active_frames
                previous = now
            if done[0]: final = frames[0, candidate_side].copy(); break
        if initial is None: raise RuntimeError("no active frame")
        if final is None: final = frames[0, candidate_side].copy()
        if arm == "chunk_4_8" and state.plan is not None: state.completed_lengths.append(state.cursor)
        return {"arm": arm, "seed": seed, "stage_id": stage, "candidate_side": candidate_side,
                "root_frame_sha256": root_sha, "active_frames": active_frames,
                "wall_seconds": time.perf_counter() - wall, "contacts": contacts,
                "first_damage_frame": first_damage or None, "unique_actions": len(unique),
                "transitions": transitions, "transition_frequency": transitions / max(1, active_frames),
                "replans": state.replans, "interruptions": state.interruptions,
                "event_counts": state.event_counts, "realized_block_lengths": state.completed_lengths,
                "metrics": final_metrics(initial, final)}
    finally: env.close()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--control", type=Path, required=True)
    ap.add_argument("--chunk", type=Path, required=True); ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-frame", type=int, default=1800); ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args(); torch.set_num_threads(args.threads)
    rows, roots = [], {}
    for i, seed in enumerate(SEEDS):
        stage = STAGES[i % 2]
        for side in (0, 1):
            for arm, path in (("next_control", args.control), ("chunk_4_8", args.chunk)):
                row = run_cell(path, args.control, arm, seed, stage, side, args.max_frame)
                rows.append(row); print(seed, stage, side, arm, row["metrics"], flush=True)
                key = (seed, side)
                if key in roots and roots[key] != row["root_frame_sha256"]:
                    raise RuntimeError(f"unmatched simulator root before pair acceptance: {seed}/{side}")
                roots[key] = row["root_frame_sha256"]
    # Every matched pair must begin from the byte-identical observed root.
    for seed in SEEDS:
        for side in (0, 1):
            pair = [r for r in rows if r["seed"] == seed and r["candidate_side"] == side]
            if len(pair) != 2 or len({r["root_frame_sha256"] for r in pair}) != 1:
                raise RuntimeError(f"unmatched simulator root: {seed}/{side}")
    summary = {}
    for arm in ("next_control", "chunk_4_8"):
        part = [r for r in rows if r["arm"] == arm]
        summary[arm] = {"cells": len(part)}
        for key in ("stock_differential", "damage_differential", "proxy_reward"):
            summary[arm][f"mean_{key}"] = float(np.mean([r["metrics"][key] for r in part]))
        for key in ("contacts", "unique_actions", "transition_frequency", "interruptions", "wall_seconds"):
            summary[arm][f"mean_{key}"] = float(np.mean([r[key] for r in part]))
        lengths = [x for r in part for x in r["realized_block_lengths"]]
        summary[arm]["realized_block_length_mean"] = float(np.mean(lengths)) if lengths else None
        summary[arm]["realized_block_length_counts"] = {str(x): lengths.count(x) for x in sorted(set(lengths))}
    pairs = []
    for seed in SEEDS:
        for side in (0, 1):
            by = {r["arm"]: r for r in rows if r["seed"] == seed and r["candidate_side"] == side}
            pairs.append({"seed": seed, "candidate_side": side,
                          **{f"chunk_minus_control_{k}": by["chunk_4_8"]["metrics"][k] - by["next_control"]["metrics"][k]
                             for k in ("stock_differential", "damage_differential", "proxy_reward")},
                          "chunk_minus_control_contacts": by["chunk_4_8"]["contacts"] - by["next_control"]["contacts"]})
    result = {"schema": "fox_chunks_closed_loop_v1", "scope": "paired descriptive simulator diagnostic",
              "control_sha256": sha(args.control), "chunk_sha256": sha(args.chunk),
              "opponent": {"label": "frozen newly-trained greedy next_control", "sha256": sha(args.control)},
              "seeds": list(SEEDS), "both_candidate_sides_per_seed": True, "max_frame": args.max_frame,
              "runtime": {"platform": platform.platform(), "python": platform.python_version(),
                          "torch": torch.__version__, "device": "cpu", "threads": args.threads},
              "runs": rows, "pairs": pairs, "summary": summary,
              "limits": ["reused pilot24 and simulator-only", "package contrast: loss plus deployment",
                         "frozen greedy opponent may be inactive; contacts/activity are reported", "not Dolphin strength"]}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__": main()
