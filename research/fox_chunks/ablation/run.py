#!/usr/bin/env python3
"""Exploratory 2x2: learned targets crossed with execution commitment.

This intentionally reuses the two frozen fox_chunks checkpoints and changes no
weights.  The opponent has its own RNG stream: candidate-hidden computation is
wrapped in fork_rng, so its otherwise-unused sample cannot advance the T=1
opponent's random stream.
"""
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
CHUNKS = HERE.parent
sys.path[:0] = [str(CHUNKS / "train"), str(CHUNKS / "adapter")]
from adapter import CausalChunkController  # noqa: E402
from model import load_checkpoint  # noqa: E402

SEEDS = (42700, 42701, 42702, 42703)
STAGES = (31, 32)
WEIGHTS = ("next_control", "chunk_4_8")
DECODERS = ("per_frame", "commit_4_8")
HEADS = ("shoulder", "cstick", "stick", "buttons")


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def expose_trunk(model):
    """Give the stock streaming Actor the chunk policy's horizon-1 heads."""
    trunk = model.trunk_model
    trunk.out, trunk.given = model.out[0], model.given[0]
    return trunk


def final_metrics(initial, final, dealt, received):
    lost_me = int(initial["me"]["stocks"]) - int(final["me"]["stocks"])
    lost_opp = int(initial["opp"]["stocks"]) - int(final["opp"]["stocks"])
    return {
        "stocks_me": int(final["me"]["stocks"]),
        "stocks_opp": int(final["opp"]["stocks"]),
        "stocks_lost_me": lost_me,
        "stocks_lost_opp": lost_opp,
        "stock_differential": lost_opp - lost_me,
        "positive_percent_dealt": dealt,
        "positive_percent_received": received,
        "damage_differential": dealt - received,
        "proxy_reward": lost_opp - lost_me + 0.01 * (dealt - received),
    }


@torch.inference_mode()
def run_cell(candidate_path, opponent_path, weight_arm, decoder, seed, stage,
             candidate_side, max_frame, policy_seed):
    from meleebot.model import load
    from meleebot.rl.env import SelfPlay, to_inputs
    from meleebot.rl.policy import Actor
    from meleebot.schema import CHARACTERS

    candidate, candidate_ck = load_checkpoint(candidate_path, "cpu")
    opponent, opponent_ck = load(opponent_path, "cpu")
    if candidate_ck.get("arm") != weight_arm:
        raise RuntimeError(f"checkpoint arm mismatch: {candidate_ck.get('arm')} != {weight_arm}")
    fox = CHARACTERS.index("FOX")
    env = SelfPlay(1, lambda rng, i: (stage, fox, fox), seed=seed,
                   max_frame=max_frame, ring=256)
    opponent_side = 1 - candidate_side
    candidate_actor = Actor(expose_trunk(candidate), candidate_ck, [0], candidate_side,
                            delay=0, rank="UNKNOWN", win=None, temperature=1.0,
                            device="cpu", graphs=False)
    opponent_actor = Actor(opponent, opponent_ck, [0], opponent_side,
                           delay=0, rank="UNKNOWN", win=None, temperature=1.0,
                           device="cpu", graphs=False)
    # Decoder identity is deliberately independent of the checkpoint identity.
    state = CausalChunkController("next_control" if decoder == "per_frame" else "chunk_4_8")
    inputs = np.zeros((1, 2), env.env.raw_action_view.dtype["players"].base)
    frames, frame_id = env.frames.copy(), env.frame_id.copy()
    initial = final = previous = None
    root_sha = None
    active_frames = contacts = transitions = 0
    first_damage = first_dealt = first_received = None
    first_damage_actor = None
    dealt = received = 0.0
    last_choice = None
    unique = set()
    torch.manual_seed(policy_seed)
    wall0 = time.perf_counter()
    try:
        for _ in range(max_frame + 900):
            start, active = frame_id == 0, frame_id >= 0
            if bool(start[0]):
                state = CausalChunkController("next_control" if decoder == "per_frame" else "chunk_4_8")

            cand_chars = env.chars if candidate_side == 0 else env.chars[:, ::-1]
            cand_token = candidate_actor.tokens(frames[:, candidate_side], start,
                                                cand_chars, env.stage)
            # Actor.hidden also draws an unused sample.  Isolate that draw so
            # the common T=1 opponent stream is unchanged across all 2x2 cells.
            with torch.random.fork_rng(devices=[]):
                hidden = candidate_actor.hidden(cand_token, start, active)

            opp_chars = env.chars if opponent_side == 0 else env.chars[:, ::-1]
            opp_token = opponent_actor.tokens(frames[:, opponent_side], start,
                                              opp_chars, env.stage)
            opponent_choice = opponent_actor.act(opp_token, start, active)

            current = frames[0, candidate_side].copy()

            def proposal():
                return candidate.greedy_plan_from_hidden(hidden)[0][0].cpu().numpy()

            candidate_choice, _audit = state.act(current, proposal)
            # The policies still warm their causal caches during countdown,
            # but countdown controllers are forced neutral.  Otherwise the
            # last pre-frame input can change frame 0 and break the 2x2 CRN.
            inputs[...] = np.zeros_like(inputs)
            if bool(active[0]):
                # Each policy owns a different learned k-means stick vocabulary.
                # Decode each physical port with its own centers before stepping.
                candidate_choices = {name: np.asarray([int(candidate_choice[i])], np.int64)
                                     for i, name in enumerate(HEADS)}
                to_inputs(candidate_choices, candidate.stick_centers.cpu().numpy(),
                          inputs[:, candidate_side])
                to_inputs(opponent_choice, opponent_actor.centers, inputs[:, opponent_side])
            next_frames, done, _fresh = env.step(inputs)
            frames, frame_id = next_frames.copy(), env.frame_id.copy()

            if bool(active[0]):
                active_frames += 1
                key = tuple(map(int, candidate_choice))
                unique.add(key)
                if last_choice is not None and key != last_choice:
                    transitions += 1
                last_choice = key
                now = frames[0, candidate_side].copy()
                if initial is None:
                    initial = current.copy()
                    root_sha = hashlib.sha256(
                        current["me"].tobytes() + current["opp"].tobytes()
                    ).hexdigest()
                if previous is not None:
                    d_dealt = max(0.0, float(now["opp"]["percent"]) -
                                  float(previous["opp"]["percent"]))
                    d_received = max(0.0, float(now["me"]["percent"]) -
                                     float(previous["me"]["percent"]))
                    dealt += d_dealt
                    received += d_received
                    if d_dealt > 0 and first_dealt is None:
                        first_dealt = active_frames
                    if d_received > 0 and first_received is None:
                        first_received = active_frames
                    if d_dealt > 0 or d_received > 0:
                        contacts += 1
                        if first_damage is None:
                            first_damage = active_frames
                            first_damage_actor = ("both" if d_dealt > 0 and d_received > 0
                                                  else "candidate_dealt" if d_dealt > 0
                                                  else "candidate_received")
                previous = now
            if done[0]:
                final = frames[0, candidate_side].copy()
                break

        if initial is None:
            raise RuntimeError("no active frame")
        if final is None:
            final = frames[0, candidate_side].copy()
        if decoder == "commit_4_8" and state.plan is not None:
            state.completed_lengths.append(state.cursor)
        return {
            "weight_arm": weight_arm,
            "decoder": decoder,
            "seed": seed,
            "policy_seed": policy_seed,
            "stage_id": stage,
            "candidate_side": candidate_side,
            "root_frame_sha256": root_sha,
            "active_frames": active_frames,
            "wall_seconds": time.perf_counter() - wall0,
            "contacts": contacts,
            "first_damage_frame": first_damage,
            "first_damage_actor": first_damage_actor,
            "first_dealt_frame": first_dealt,
            "first_received_frame": first_received,
            "unique_actions": len(unique),
            "transitions": transitions,
            "transition_frequency": transitions / max(1, active_frames),
            "replans": state.replans,
            "replans_per_active_frame": state.replans / max(1, active_frames),
            "interruptions": state.interruptions,
            "event_counts": state.event_counts,
            "realized_block_lengths": state.completed_lengths,
            "metrics": final_metrics(initial, final, dealt, received),
        }
    finally:
        env.close()


def condition_summary(rows):
    out = {}
    for weight in WEIGHTS:
        for decoder in DECODERS:
            part = [r for r in rows if r["weight_arm"] == weight and r["decoder"] == decoder]
            key = f"{weight}__{decoder}"
            out[key] = {"cells": len(part)}
            for metric in ("stock_differential", "damage_differential", "proxy_reward"):
                out[key][f"mean_{metric}"] = float(np.mean([r["metrics"][metric] for r in part]))
            for metric in ("contacts", "replans", "replans_per_active_frame", "interruptions",
                           "wall_seconds", "first_damage_frame"):
                values = [r[metric] for r in part if r[metric] is not None]
                out[key][f"mean_{metric}"] = float(np.mean(values)) if values else None
            lengths = [x for r in part for x in r["realized_block_lengths"]]
            out[key]["realized_block_length_mean"] = float(np.mean(lengths)) if lengths else None
            out[key]["realized_block_length_counts"] = {
                str(x): lengths.count(x) for x in sorted(set(lengths))
            }
    return out


def contrasts(rows):
    blocks = []
    for seed in SEEDS:
        for side in (0, 1):
            by = {(r["weight_arm"], r["decoder"]): r for r in rows
                  if r["seed"] == seed and r["candidate_side"] == side}
            row = {"seed": seed, "candidate_side": side}
            for metric in ("stock_differential", "damage_differential", "proxy_reward"):
                value = lambda w, d: by[(w, d)]["metrics"][metric]
                train_pf = value("chunk_4_8", "per_frame") - value("next_control", "per_frame")
                train_commit = value("chunk_4_8", "commit_4_8") - value("next_control", "commit_4_8")
                decode_next = value("next_control", "commit_4_8") - value("next_control", "per_frame")
                decode_chunk = value("chunk_4_8", "commit_4_8") - value("chunk_4_8", "per_frame")
                row.update({
                    f"weight_effect_per_frame_{metric}": train_pf,
                    f"weight_effect_commit_{metric}": train_commit,
                    f"decoder_effect_next_{metric}": decode_next,
                    f"decoder_effect_chunk_{metric}": decode_chunk,
                    f"interaction_{metric}": decode_chunk - decode_next,
                })
            blocks.append(row)
    keys = [k for k in blocks[0] if k not in ("seed", "candidate_side")]
    return blocks, {f"mean_{key}": float(np.mean([r[key] for r in blocks])) for key in keys}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--next", type=Path, required=True)
    ap.add_argument("--chunk", type=Path, required=True)
    ap.add_argument("--opponent", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--prereg", type=Path, required=True)
    ap.add_argument("--max-frame", type=int, default=1800)
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    paths = {"next_control": args.next, "chunk_4_8": args.chunk}
    prereg = json.loads(args.prereg.read_text())
    expected = prereg["artifacts"]
    observed = {"next_control": sha(args.next), "chunk_4_8": sha(args.chunk),
                "opponent_step25300": sha(args.opponent)}
    for key, digest in observed.items():
        if digest != expected[key]["sha256"]:
            raise RuntimeError(f"hash mismatch for {key}: {digest}")

    rows = []
    conditions = [(w, d) for w in WEIGHTS for d in DECODERS]
    for i, seed in enumerate(SEEDS):
        stage = STAGES[i % 2]
        for side in (0, 1):
            # Frozen rotation reduces a simple order trend without inspecting outcomes.
            offset = (i * 2 + side) % len(conditions)
            order = conditions[offset:] + conditions[:offset]
            for weight, decoder in order:
                policy_seed = 527000 + seed * 2 + side
                row = run_cell(paths[weight], args.opponent, weight, decoder,
                               seed, stage, side, args.max_frame, policy_seed)
                rows.append(row)
                print(seed, stage, side, weight, decoder, row["metrics"], flush=True)

    for seed in SEEDS:
        for side in (0, 1):
            part = [r for r in rows if r["seed"] == seed and r["candidate_side"] == side]
            if len(part) != 4 or len({r["root_frame_sha256"] for r in part}) != 1:
                raise RuntimeError(f"unmatched 2x2 root: {seed}/{side}")

    block_contrasts, mean_contrasts = contrasts(rows)
    result = {
        "schema": "fox_chunks_weight_decoder_ablation_v1",
        "scope": "complementary exploratory simulator-only 2x2",
        "prereg_sha256": sha(args.prereg),
        "artifacts": observed,
        "seeds": list(SEEDS),
        "both_candidate_sides_per_seed": True,
        "max_frame": args.max_frame,
        "temperature": {"candidate": "greedy_argmax", "opponent_step25300": 1.0},
        "crn": "same simulator seed/root and isolated opponent sampling stream within seed/stage/side block; trajectories diverge after candidate actions",
        "runtime": {"platform": platform.platform(), "python": platform.python_version(),
                    "torch": torch.__version__, "device": "cpu", "threads": args.threads},
        "runs": rows,
        "summary": condition_summary(rows),
        "contrasts": block_contrasts,
        "mean_contrasts": mean_contrasts,
        "limits": ["exploratory n=8 blocks", "simulator only", "reused pilot24-trained weights",
                   "positive percent increments undercount stock-ending hits", "not Dolphin strength"],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"summary": result["summary"], "mean_contrasts": mean_contrasts}, sort_keys=True))


if __name__ == "__main__":
    main()
