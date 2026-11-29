#!/usr/bin/env python3
"""Paired CPU closed-loop diagnostic for greedy BC and persistence adapter."""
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
import torch.nn.functional as F

HEADS = ("shoulder", "cstick", "stick", "buttons")
SEEDS = (4026112901, 4026112902, 4026112903, 4026112904)
STAGES = (31, 32)
TAU = 3.253882884979248


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


@torch.inference_mode()
def greedy_and_score(model, hidden: torch.Tensor, old: dict[str, int]):
    new_h, old_h = hidden, hidden
    new, score = {}, 0.0
    for i, name in enumerate(HEADS):
        nl = model.out[i](new_h[None]).float()[0]
        ol = model.out[i](old_h[None]).float()[0]
        choice = int(nl.argmax())
        previous = int(old[name])
        score += float(F.log_softmax(nl, -1)[choice] - F.log_softmax(ol, -1)[previous])
        new[name] = choice
        if i < len(model.given):
            new_h = new_h + model.given[i](torch.as_tensor(choice))
            old_h = old_h + model.given[i](torch.as_tensor(previous))
    return new, score


def key(action):
    return tuple(int(action[h]) for h in HEADS)


def final_metrics(initial, final):
    lost_me = int(initial["me"]["stocks"]) - int(final["me"]["stocks"])
    lost_opp = int(initial["opp"]["stocks"]) - int(final["opp"]["stocks"])
    dealt = float(final["opp"]["percent"]) - float(initial["opp"]["percent"])
    received = float(final["me"]["percent"]) - float(initial["me"]["percent"])
    return {"stocks_me": int(final["me"]["stocks"]), "stocks_opp": int(final["opp"]["stocks"]),
            "percent_me": float(final["me"]["percent"]), "percent_opp": float(final["opp"]["percent"]),
            "stock_differential": lost_opp - lost_me, "damage_differential": dealt - received,
            "proxy_reward": (lost_opp - lost_me) + .01 * (dealt - received)}


def run_arm(model, ck, seed, stage, arm, max_frame):
    from meleebot.rl.env import SelfPlay, to_inputs
    from meleebot.rl.policy import Actor
    from meleebot.schema import CHARACTERS
    fox = CHARACTERS.index("FOX")
    env = SelfPlay(1, lambda rng, i: (stage, fox, fox), seed=seed, max_frame=max_frame, ring=256)
    actors = [Actor(model, ck, [0], side, delay=0, rank="UNKNOWN", win=None,
                    temperature=1.0, device="cpu", graphs=False) for side in (0, 1)]
    inputs = np.zeros((1, 2), env.env.raw_action_view.dtype["players"].base)
    neutral_stick = int(np.square(actors[0].centers).sum(1).argmin())
    previous = {"shoulder": 0, "cstick": 0, "stick": neutral_stick, "buttons": 0}
    frames, frame_id = env.frames.copy(), env.frame_id.copy()
    initial = final = previous_frame = None
    unique, transitions, active_frames = set(), 0, 0
    longest_hold = current_hold = 0
    path_distance = 0.0
    wall0 = time.perf_counter()
    try:
        for _ in range(max_frame + 900):
            start, active = frame_id == 0, frame_id >= 0
            hidden = []
            for side in (0, 1):
                chars = env.chars if side == 0 else env.chars[:, ::-1]
                token = actors[side].tokens(frames[:, side], start, chars, env.stage)
                hidden.append(actors[side].hidden(token, start, active)[0])
            own_greedy, score = greedy_and_score(model, hidden[0], previous)
            opponent, _ = greedy_and_score(model, hidden[1], previous)
            own = own_greedy
            if arm == "adapter" and key(own_greedy) != key(previous) and score < TAU:
                own = dict(previous)
            choices = {h: np.asarray([[own[h], opponent[h]]], dtype=np.int64) for h in HEADS}
            to_inputs(choices, actors[0].centers, inputs)
            next_frames, done, _fresh = env.step(inputs)
            frames, frame_id = next_frames.copy(), env.frame_id.copy()
            if bool(active[0]):
                active_frames += 1
                action_key = key(own); unique.add(action_key)
                if action_key != key(previous):
                    transitions += 1; current_hold = 1
                else:
                    current_hold += 1
                longest_hold = max(longest_hold, current_hold)
                current = frames[0, 0].copy()
                if initial is None: initial = current.copy()
                if previous_frame is not None:
                    dx = float(current["me"]["pos"][0] - previous_frame["me"]["pos"][0])
                    dy = float(current["me"]["pos"][1] - previous_frame["me"]["pos"][1])
                    path_distance += float(np.hypot(dx, dy))
                previous_frame = current
            previous = dict(own)
            if done[0]:
                final = frames[0, 0].copy(); break
        if initial is None: raise RuntimeError("no playable frame")
        if final is None: final = frames[0, 0].copy()
        dx = float(final["me"]["pos"][0] - initial["me"]["pos"][0])
        dy = float(final["me"]["pos"][1] - initial["me"]["pos"][1])
        return {"arm": arm, "seed": seed, "stage_id": stage, "active_frames": active_frames,
                "wall_seconds": time.perf_counter() - wall0, "unique_actions": len(unique),
                "transitions": transitions, "transition_frequency": transitions / max(active_frames, 1),
                "longest_hold_frames": longest_hold, "path_distance": path_distance,
                "final_displacement": float(np.hypot(dx, dy)),
                "final_position": [float(final["me"]["pos"][0]), float(final["me"]["pos"][1])],
                "metrics": final_metrics(initial, final)}
    finally:
        env.close()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--source-root", type=Path, required=True); ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--threads", type=int, default=2); ap.add_argument("--max-frame", type=int, default=1800)
    args = ap.parse_args(); sys.path.insert(0, str(args.source_root))
    from meleebot.model import load
    torch.set_num_threads(args.threads); model, ck = load(args.checkpoint, "cpu")
    rows = []
    for i, seed in enumerate(SEEDS):
        for arm in ("greedy", "adapter"):
            rows.append(run_arm(model, ck, seed, STAGES[i % 2], arm, args.max_frame))
            print(seed, arm, rows[-1]["transition_frequency"], flush=True)
    pairs = []
    for seed in SEEDS:
        by = {r["arm"]: r for r in rows if r["seed"] == seed}; g, a = by["greedy"], by["adapter"]
        drift = float(np.linalg.norm(np.asarray(a["final_position"]) - np.asarray(g["final_position"])))
        pairs.append({"seed": seed, "final_position_drift": drift,
                      "adapter_minus_greedy_damage_differential": a["metrics"]["damage_differential"] - g["metrics"]["damage_differential"],
                      "adapter_minus_greedy_path_distance": a["path_distance"] - g["path_distance"]})
    summary = {}
    for arm in ("greedy", "adapter"):
        part = [r for r in rows if r["arm"] == arm]
        summary[arm] = {k: float(np.mean([r[k] for r in part])) for k in
                        ("unique_actions", "transition_frequency", "longest_hold_frames", "path_distance", "final_displacement")}
        summary[arm]["mean_damage_differential"] = float(np.mean([r["metrics"]["damage_differential"] for r in part]))
    result = {"schema": "own-fox-persistence-closed-loop-v1", "scope": "descriptive simulator-only loop diagnostic",
              "checkpoint": {"label": "own-fox BC1000 release", "sha256": sha256(args.checkpoint)},
              "adapter_tau": TAU, "seeds": list(SEEDS), "max_frame": args.max_frame,
              "runtime": {"platform": platform.platform(), "python": platform.python_version(),
                          "torch": torch.__version__, "device": "cpu", "threads": args.threads},
              "runs": rows, "pairs": pairs, "summary": summary,
              "interpretation_limit": "n=4 deterministic simulator pairs; not validation, Dolphin, or game strength"}
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__": main()
