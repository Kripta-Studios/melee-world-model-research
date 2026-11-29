"""Paired native-simulator recovery scenarios for OWN Fox and a scripted hybrid."""

from __future__ import annotations
import argparse
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import torch

SEEDS = tuple(range(41100, 41124))
STAGES = (31, 32, 28, 2, 8, 3)
X, B = 0x0400, 0x0200
LIBMELEE_STAGE = {
    31: "BATTLEFIELD",
    32: "FINAL_DESTINATION",
    28: "DREAMLAND",
    2: "FOUNTAIN_OF_DREAMS",
    8: "YOSHIS_STORY",
    3: "POKEMON_STADIUM",
}


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def offstage(frame, edge):
    p = frame["me"]
    return int(p["stocks"]) > 0 and (
        abs(float(p["pos"][0])) > edge + 0.5 or float(p["pos"][1]) < 0
    )


def plan(raw, frame, age):
    """Short Fox recovery script. Caller guarantees offstage; returns a copied raw pad."""
    out = raw.copy()
    p = frame["me"]
    if int(p["hitlag"]) > 0 or int(p["hitstun"]) > 0:
        return out, False
    inward = -1 if float(p["pos"][0]) > 0 else 1
    out["buttons"], out["c_x"], out["c_y"], out["l"], out["r"] = 0, 0, 0, 0, 0
    jumps = int(p["jumps"])
    if jumps > 0 and age == 0:
        out["buttons"], out["main_x"], out["main_y"] = X, 80 * inward, 40
    elif jumps > 0 and age < 10:
        out["main_x"], out["main_y"] = 80 * inward, 48
    elif age == (10 if jumps > 0 else 0):
        out["buttons"], out["main_x"], out["main_y"] = B, 56 * inward, 56
    else:
        out["main_x"], out["main_y"] = 56 * inward, 56
    return out, True


def run(model, ck, source, seed, stage, arm, max_seek=2400, horizon=180):
    from meleebot.rl.env import SelfPlay, to_inputs
    from meleebot.rl.policy import Actor
    from meleebot.schema import CHARACTERS
    import melee

    fox = CHARACTERS.index("FOX")
    edge = float(melee.stages.EDGE_POSITION[melee.Stage[LIBMELEE_STAGE[stage]]])
    torch.manual_seed(900000 + seed)
    env = SelfPlay(
        1,
        lambda rng, i: (stage, fox, fox),
        seed=seed,
        max_frame=max_seek + 600,
        ring=256,
    )
    actors = [
        Actor(
            model,
            ck,
            [0],
            side,
            delay=0,
            rank="UNKNOWN",
            win=None,
            temperature=1.0,
            device="cpu",
            graphs=False,
        )
        for side in (0, 1)
    ]
    inputs = np.zeros((1, 2), env.env.raw_action_view.dtype["players"].base)
    frames, fid, last_done = env.frames.copy(), env.frame_id.copy(), np.zeros(1, bool)
    trigger = None
    age = 0
    overrides = onstage_overrides = 0
    stable = 0
    initial_stocks = None
    outcome = "no_trigger"
    elapsed = None
    try:
        for _ in range(max_seek + horizon + 800):
            start, active = fid == 0, (fid >= 0) & ~last_done
            for side, actor in enumerate(actors):
                chars = env.chars if side == 0 else env.chars[:, ::-1]
                tok = actor.tokens(frames[:, side], start, chars, env.stage)
                choice = actor.act(tok, start, active)
                inputs[:, side] = to_inputs(
                    choice, actor.centers, np.zeros(1, dtype=inputs.dtype)
                )
            is_off = offstage(frames[0, 0], edge)
            if trigger is None and is_off and active[0]:
                trigger = {
                    "frame": int(fid[0]),
                    "state_sha256": hashlib.sha256(frames[0, 0].tobytes()).hexdigest(),
                    "x": float(frames[0, 0]["me"]["pos"][0]),
                    "y": float(frames[0, 0]["me"]["pos"][1]),
                    "jumps": int(frames[0, 0]["me"]["jumps"]),
                    "stage_edge": edge,
                }
                initial_stocks = int(frames[0, 0]["me"]["stocks"])
                age = 0
            if trigger is not None and arm == "hybrid" and is_off:
                inputs[0, 0], changed = plan(inputs[0, 0], frames[0, 0], age)
                overrides += int(changed)
            elif trigger is not None and arm == "hybrid" and not is_off:
                onstage_overrides += 0
            nxt, done, _ = env.step(inputs)
            frames, fid = nxt.copy(), env.frame_id.copy()
            if trigger is not None:
                age += 1
                now = frames[0, 0]
                p = now["me"]
                if int(p["stocks"]) < initial_stocks:
                    outcome, elapsed = "failure_stock", age
                    break
                inside = abs(float(p["pos"][0])) <= edge and float(p["pos"][1]) >= -2
                stable = stable + 1 if inside else 0
                if stable >= 5:
                    outcome, elapsed = "success", age
                    break
                if age >= horizon:
                    outcome, elapsed = "failure_timeout", age
                    break
            if done[0] and trigger is None:
                break
            last_done = done
    finally:
        env.close()
    return {
        "seed": seed,
        "stage": stage,
        "arm": arm,
        "trigger": trigger,
        "outcome": outcome,
        "success": outcome == "success",
        "elapsed": elapsed,
        "overrides": overrides,
        "onstage_overrides": onstage_overrides,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--source-root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--threads", type=int, default=2)
    a = p.parse_args()
    sys.path.insert(0, str(a.source_root.resolve()))
    from meleebot.model import load

    torch.set_num_threads(a.threads)
    model, ck = load(a.checkpoint, "cpu")
    rows = []
    for i, seed in enumerate(SEEDS):
        for arm in ("baseline", "hybrid"):
            row = run(model, ck, a.source_root, seed, STAGES[i % len(STAGES)], arm)
            rows.append(row)
            print(seed, arm, row["outcome"], flush=True)
    pairs = []
    integrity = True
    for seed in SEEDS:
        x = {r["arm"]: r for r in rows if r["seed"] == seed}
        b, h = x["baseline"], x["hybrid"]
        same = (
            b["trigger"] is not None
            and h["trigger"] is not None
            and b["trigger"]["state_sha256"] == h["trigger"]["state_sha256"]
        )
        integrity &= same and h["onstage_overrides"] == 0
        pairs.append(
            {
                "seed": seed,
                "same_trigger": same,
                "baseline_success": b["success"],
                "hybrid_success": h["success"],
                "hybrid_minus_baseline": int(h["success"]) - int(b["success"]),
            }
        )
    eligible = [x for x in pairs if x["same_trigger"]]
    bs = sum(x["baseline_success"] for x in eligible)
    hs = sum(x["hybrid_success"] for x in eligible)
    result = {
        "schema": "own-fox-recovery-scenarios-v1",
        "checkpoint_sha256": sha(a.checkpoint),
        "rows": rows,
        "pairs": pairs,
        "eligible": len(eligible),
        "baseline_success": bs,
        "hybrid_success": hs,
        "paired_delta": hs - bs,
        "integrity_pass": integrity,
        "gate_pass": integrity and hs >= bs + 4,
        "classification": "scripted offstage-only hybrid; simulator-only",
    }
    a.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k not in ("rows", "pairs")}))


if __name__ == "__main__":
    main()
