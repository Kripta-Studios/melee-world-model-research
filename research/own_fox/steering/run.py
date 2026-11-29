#!/usr/bin/env python3
"""Paired MSL steering test for the own-Fox step-5300 policy."""
from __future__ import annotations
import argparse, hashlib, json, os, platform, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

HEADS = ("shoulder", "cstick", "stick", "buttons")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()


@torch.inference_mode()
def sample(model, hidden, generator):
    """Upstream autoregressive T=1 sampling with an explicit CRN generator."""
    out, h = {}, hidden
    for i, name in enumerate(HEADS):
        p = F.softmax(model.out[i](h[None]).float(), -1)[0]
        value = int(torch.multinomial(p, 1, generator=generator).item())
        out[name] = value
        if i < len(model.given): h = h + model.given[i](torch.as_tensor(value))
    return out


def role_seed(seed, role):
    return int((seed * 1_000_003 + (17 if role == "candidate" else 97)) % (2**63 - 1))


def run_one(model, ck, seed, stage, candidate_side, arm, max_frame):
    from meleebot.rl.env import SelfPlay, to_inputs
    from meleebot.rl.policy import Actor
    from meleebot.schema import CHARACTERS
    fox = CHARACTERS.index("FOX")
    env = SelfPlay(1, lambda rng, i: (stage, fox, fox), seed=seed,
                   max_frame=max_frame, ring=256)
    opponent_side = 1 - candidate_side
    candidate = Actor(model, ck, [0], candidate_side, delay=0,
                      rank="MASTER" if arm == "steered" else "UNKNOWN",
                      win=1 if arm == "steered" else None, temperature=1.0,
                      device="cpu", graphs=False)
    opponent = Actor(model, ck, [0], opponent_side, delay=0, rank="UNKNOWN",
                     win=None, temperature=1.0, device="cpu", graphs=False)
    gens = {r: torch.Generator(device="cpu").manual_seed(role_seed(seed, r))
            for r in ("candidate", "opponent")}
    inputs = np.zeros((1, 2), env.env.raw_action_view.dtype["players"].base)
    frames, fid = env.frames.copy(), env.frame_id.copy()
    active_frames = transitions = nonneutral = attacks = action_state_changes = 0
    cumulative_dealt = cumulative_taken = path_distance = 0.0
    unique, previous_raw, previous_frame, initial, final = set(), None, None, None, None
    trajectory = hashlib.sha256(); wall0 = time.perf_counter()
    try:
        for _ in range(max_frame + 900):
            start, active = fid == 0, fid >= 0
            choices = {}
            for role, actor in (("candidate", candidate), ("opponent", opponent)):
                side = actor.side
                chars = env.chars if side == 0 else env.chars[:, ::-1]
                tok = actor.tokens(frames[:, side], start, chars, env.stage)
                hidden = actor.hidden(tok, start, active)[0]
                choices[role] = sample(model, hidden, gens[role])
            joint = {h: np.zeros((1, 2), np.int64) for h in HEADS}
            for h in HEADS:
                joint[h][0, candidate_side] = choices["candidate"][h]
                joint[h][0, opponent_side] = choices["opponent"][h]
            to_inputs(joint, candidate.centers, inputs)
            before = frames[0, candidate_side].copy()
            out, done, _fresh = env.step(inputs)
            frames, fid = out.copy(), env.frame_id.copy()
            if bool(active[0]):
                active_frames += 1
                raw = inputs[0, candidate_side]; raw_bytes = raw.tobytes()
                unique.add(raw_bytes); trajectory.update(inputs[0].tobytes())
                transitions += int(previous_raw is not None and raw_bytes != previous_raw)
                previous_raw = raw_bytes
                fields = {k: int(raw[k]) for k in raw.dtype.names}
                nonneutral += int(any(fields.values()))
                attacks += int(fields["buttons"] & (0x0100 | 0x0200 | 0x0010) != 0
                               or fields["c_x"] != 0 or fields["c_y"] != 0)
                current = frames[0, candidate_side].copy()
                if initial is None: initial = current.copy()
                if previous_frame is not None:
                    path_distance += float(np.linalg.norm(current["me"]["pos"].astype(float)
                                                         - previous_frame["me"]["pos"].astype(float)))
                    action_state_changes += int(current["me"]["action"] != previous_frame["me"]["action"])
                cumulative_taken += max(float(current["me"]["percent"]) - float(before["me"]["percent"]), 0.0)
                cumulative_dealt += max(float(current["opp"]["percent"]) - float(before["opp"]["percent"]), 0.0)
                previous_frame = current
            if done[0]: final = frames[0, candidate_side].copy(); break
        if initial is None: raise RuntimeError("no playable frame")
        if final is None: final = frames[0, candidate_side].copy()
        key_me = (int(final["me"]["stocks"]), -float(final["me"]["percent"]))
        key_opp = (int(final["opp"]["stocks"]), -float(final["opp"]["percent"]))
        score = .5 if key_me == key_opp else float(key_me > key_opp)
        return {
            "seed": seed, "stage_id": stage, "candidate_side": candidate_side, "arm": arm,
            "active_frames": active_frames, "wall_seconds": time.perf_counter() - wall0,
            "sampling": {"candidate_seed": role_seed(seed, "candidate"), "opponent_seed": role_seed(seed, "opponent")},
            "outcome": {"stocks_candidate": int(final["me"]["stocks"]), "stocks_opponent": int(final["opp"]["stocks"]),
                        "stock_margin": int(final["me"]["stocks"]) - int(final["opp"]["stocks"]), "score": score,
                        "percent_candidate": float(final["me"]["percent"]), "percent_opponent": float(final["opp"]["percent"]),
                        "cumulative_damage_dealt": cumulative_dealt, "cumulative_damage_taken": cumulative_taken,
                        "damage_margin": cumulative_dealt - cumulative_taken},
            "activity": {"unique_physical_actions": len(unique), "controller_transitions": transitions,
                         "controller_transition_rate": transitions / active_frames, "nonneutral_rate": nonneutral / active_frames,
                         "attack_input_rate": attacks / active_frames,
                         "action_state_change_rate": action_state_changes / max(active_frames - 1, 1),
                         "path_distance": path_distance},
            "trajectory_sha256": trajectory.hexdigest()}
    finally: env.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--source-root", type=Path, required=True)
    ap.add_argument("--prereg", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--threads", type=int, choices=(1, 2), default=2)
    a = ap.parse_args()
    if a.out.exists(): ap.error("output exists; refusing overwrite")
    pre = json.loads(a.prereg.read_text())
    digest = sha256(a.checkpoint)
    if digest != pre["checkpoint"]["sha256"]: raise ValueError("checkpoint hash mismatch")
    sys.path.insert(0, str(a.source_root.resolve()))
    from meleebot.model import load, trained_ranks
    os.environ.setdefault("OMP_NUM_THREADS", str(a.threads)); torch.set_num_threads(a.threads)
    try: torch.set_num_interop_threads(1)
    except RuntimeError: pass
    model, ck = load(a.checkpoint, "cpu")
    if not (trained_ranks(ck) or {}).get("MASTER"): raise ValueError("checkpoint has no MASTER support")
    rows = []
    for i, seed in enumerate(pre["pairing"]["seeds"]):
        for side in pre["pairing"]["candidate_sides"]:
            for arm in pre["arms"]:
                rows.append(run_one(model, ck, seed, pre["simulator"]["stages_alternating"][i % 2],
                                    side, arm, pre["simulator"]["max_frame"]))
                print(seed, side, arm, rows[-1]["outcome"]["stock_margin"], flush=True)
    pairs = []
    for seed in pre["pairing"]["seeds"]:
        for side in pre["pairing"]["candidate_sides"]:
            by = {r["arm"]: r for r in rows if r["seed"] == seed and r["candidate_side"] == side}
            s, c = by["steered"], by["control"]
            pairs.append({"seed": seed, "candidate_side": side,
                          "steered_minus_control_stock_margin": s["outcome"]["stock_margin"] - c["outcome"]["stock_margin"],
                          "steered_minus_control_damage_margin": s["outcome"]["damage_margin"] - c["outcome"]["damage_margin"],
                          "steered_minus_control_score": s["outcome"]["score"] - c["outcome"]["score"]})
    def means(arm):
        part = [r for r in rows if r["arm"] == arm]
        return {"score": float(np.mean([r["outcome"]["score"] for r in part])),
                "stock_margin": float(np.mean([r["outcome"]["stock_margin"] for r in part])),
                "damage_margin": float(np.mean([r["outcome"]["damage_margin"] for r in part])),
                "unique_actions": float(np.mean([r["activity"]["unique_physical_actions"] for r in part])),
                "transition_rate": float(np.mean([r["activity"]["controller_transition_rate"] for r in part])),
                "nonneutral_rate": float(np.mean([r["activity"]["nonneutral_rate"] for r in part])),
                "attack_input_rate": float(np.mean([r["activity"]["attack_input_rate"] for r in part])),
                "path_distance": float(np.mean([r["activity"]["path_distance"] for r in part]))}
    result = {"schema": "own_fox_steering_msl.v1", "scope": "paired simulator-only steering test",
              "checkpoint": {"label": pre["checkpoint"]["label"], "sha256": digest},
              "prereg_sha256": sha256(a.prereg), "code_sha256": sha256(Path(__file__)),
              "runtime": {"platform": platform.platform(), "python": platform.python_version(),
                          "torch": torch.__version__, "threads": a.threads, "device": "cpu"},
              "runs": rows, "pairs": pairs,
              "summary": {"control": means("control"), "steered": means("steered"),
                          "mean_paired_stock_delta": float(np.mean([p["steered_minus_control_stock_margin"] for p in pairs])),
                          "mean_paired_damage_delta": float(np.mean([p["steered_minus_control_damage_margin"] for p in pairs])),
                          "steering_better_stock_cells": sum(p["steered_minus_control_stock_margin"] > 0 for p in pairs),
                          "steering_equal_stock_cells": sum(p["steered_minus_control_stock_margin"] == 0 for p in pairs)},
              "limits": ["n=32 paired seed/side cells", "simulator only; no Dolphin or game-strength claim",
                         "opponent policy/random stream is fixed by role but reacts to changed observations",
                         "single checkpoint, temperature and horizon; no multiplicity-adjusted confirmatory inference"]}
    a.out.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(json.dumps(result["summary"], sort_keys=True))


if __name__ == "__main__": main()
