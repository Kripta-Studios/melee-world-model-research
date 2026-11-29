#!/usr/bin/env python3
"""Small exact-prefix fair-vs-nair counterfactual with a root-level holdout."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ARMS = ("fair", "nair")
BUTTON_A, BUTTON_X = 0x0100, 0x0400
TRAIN_SEEDS = (934210, 934211, 934212, 934213)
HOLDOUT_SEEDS = (934310, 934311, 934312, 934313)
FEATURES = ("gap", "own_percent", "opp_percent", "opp_abs_x", "relative_y")


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def attack_input(row, arm: str, age: int, dx: float):
    """One short-hop aerial; resume the frozen backbone after 20 frames."""
    if age >= 20:
        return row
    out = row.copy(); toward = 80 if dx >= 0 else -80
    out["main_x"], out["main_y"] = np.int8(toward), np.int8(0)
    out["c_x"] = out["c_y"] = np.int8(0); out["buttons"] = np.uint16(0)
    out["l"] = out["r"] = 0
    if age < 2:
        out["buttons"] = np.uint16(BUTTON_X)
    elif arm == "fair" and 4 <= age < 7:
        out["c_x"] = np.int8(toward)
    elif arm == "nair" and 4 <= age < 7:
        out["buttons"] = np.uint16(BUTTON_A)
    if age >= 10:
        out["main_y"] = np.int8(-80)
    return out


def run_one(checkpoint, approach_weights, seed: int, side: int, arm: str,
            root_target: int | None, max_prefix: int, horizon: int):
    from meleebot.model import load
    from meleebot.rl import env as E
    from meleebot.rl.env import SelfPlay, to_inputs
    from meleebot.rl.policy import Actor
    from meleebot.schema import CHARACTERS
    from farm.common import Frame
    from farm.faynt import FayntBrain
    from research.fox_contact.approach_q.train import QEntrySelector

    fox = CHARACTERS.index("FOX")

    class Fixed(SelfPlay):
        def _configure(self, ids):
            cfg = []
            for lane0 in ids:
                lane = int(lane0); self._next_stage[lane] = E.fe.STAGE_INDEX[31]
                self._next_chars[lane] = (fox, fox); self.games += 1
                players = tuple(self.msl.PlayerConfig(int(E.INTERNAL[fox]), controller_port=p) for p in range(2))
                cfg.append(self.msl.MatchConfig(stage=31, seed=seed, max_frame=max_prefix+horizon+30,
                                                players=players))
            self.env.configure_matches(cfg, env_ids=np.asarray(ids))

    torch.manual_seed(seed * 1009 + side * 101 + 17); np.random.seed(seed)
    model, ck = load(checkpoint, "cpu"); model.eval().requires_grad_(False)
    env = Fixed(1, seed=0, max_frame=max_prefix+horizon+30)
    actor = Actor(model, ck, [0], side, delay=0, rank="UNKNOWN", win=None,
                  temperature=1., device="cpu", graphs=False)
    faynt = FayntBrain("faynt:10M-Base,temperature=1", [(0, 2 if side == 0 else 1)],
                       seed=seed * 1009 + 991, check=False, graph=False)
    torch.manual_seed(seed * 1009 + side * 101 + 17)
    inputs = np.zeros((1, 2), env.env.raw_action_view.dtype["players"].base)
    previous = np.zeros(1, dtype=env.env.raw_action_view.dtype)
    frames, frame_id = env.frames.copy(), env.frame_id.copy()
    last_done = np.zeros(1, bool); has_input = np.zeros(1, bool)
    selector = QEntrySelector(["approach_q"], [side], approach_weights, [True], [True])
    prefix = hashlib.sha256(); root = None; age = 0; prev_gap = 999.
    dealt = taken = 0.; start_stocks = None
    try:
        for _ in range(max_prefix + horizon + 300):
            start = frame_id == 0; active = (frame_id >= 0) & ~last_done
            chars = env.chars if side == 0 else env.chars[:, ::-1]
            choice = actor.act(actor.tokens(frames[:, side], start, chars, env.stage), start, active)
            own = to_inputs(choice, actor.centers, np.zeros(1, dtype=inputs.dtype))
            selected = selector.apply(frames, own, active)
            me, opp = frames[0, side]["me"], frames[0, side]["opp"]
            dx = float(opp["pos"][0] - me["pos"][0]); gap = abs(dx)
            y, oy = float(me["pos"][1]), float(opp["pos"][1])
            entering = (int(frame_id[0]) > 60 and prev_gap > 30 >= gap >= 16
                        and y > -3 and oy > -3 and abs(y - oy) <= 12
                        and abs(float(me["pos"][0])) < 58)
            if root is None and entering and (root_target is None or int(frame_id[0]) == root_target):
                root = {"frame": int(frame_id[0]), "gap": gap,
                        "own_percent": float(me["percent"]), "opp_percent": float(opp["percent"]),
                        "opp_abs_x": abs(float(opp["pos"][0])), "relative_y": oy-y,
                        "own_stocks": int(me["stocks"]), "opp_stocks": int(opp["stocks"])}
                start_stocks = (root["own_stocks"], root["opp_stocks"])
                if root_target is None:
                    return {"root": root, "prefix_sha256": prefix.hexdigest()}
            if root is not None:
                selected[0] = attack_input(selected[0], arm, age, dx)
            inputs[0, side] = selected[0]
            ff = Frame(env.env.current_frame, previous, has_input, start, np.ones(1, bool))
            inputs[0, 1-side] = faynt.act(ff)[0]
            if root is None:
                prefix.update(frames[0].tobytes()); prefix.update(inputs[0].tobytes())
            before = frames[0, side].copy(); out, done, _ = env.step(inputs)
            frames, frame_id = out.copy(), env.frame_id.copy()
            if root is not None:
                age += 1; now = frames[0, side]
                dealt += max(float(now["opp"]["percent"])-float(before["opp"]["percent"]), 0.)
                taken += max(float(now["me"]["percent"])-float(before["me"]["percent"]), 0.)
                if age >= horizon or done[0]:
                    own_lost = start_stocks[0] - int(now["me"]["stocks"])
                    opp_lost = start_stocks[1] - int(now["opp"]["stocks"])
                    value = dealt - 1.25*taken + 80*opp_lost - 100*own_lost
                    return {"root": root, "prefix_sha256": prefix.hexdigest(), "arm": arm,
                            "frames": age, "damage_dealt": dealt, "damage_taken": taken,
                            "own_stocks_lost": own_lost, "opp_stocks_lost": opp_lost,
                            "return": value}
            prev_gap = gap; previous["players"][:, :2] = inputs
            has_input[:] = True; last_done = done
            if done[0] or (root is None and int(frame_id[0]) > max_prefix):
                break
        return {"root": None, "prefix_sha256": prefix.hexdigest(), "reason": "no_entry_root"}
    finally:
        env.close()


def learn_stump(groups):
    candidates = []
    for feature in FEATURES:
        values = sorted({g["root"][feature] for g in groups})
        thresholds = values if len(values) == 1 else [(a+b)/2 for a, b in zip(values, values[1:])]
        for threshold in thresholds:
            for low_arm in ARMS:
                high_arm = ARMS[1-ARMS.index(low_arm)]
                regret = sum(max(g["returns"].values()) - g["returns"][low_arm if g["root"][feature] <= threshold else high_arm]
                             for g in groups)
                candidates.append((regret, feature, threshold, low_arm, high_arm))
    regret, feature, threshold, low_arm, high_arm = min(candidates)
    return {"feature": feature, "threshold": threshold, "low_arm": low_arm,
            "high_arm": high_arm, "train_regret": regret}


def chosen(model, root):
    return model["low_arm"] if root[model["feature"]] <= model["threshold"] else model["high_arm"]


def evaluate(model, groups):
    n = len(groups); regrets = []
    correct = 0; selected_return = fair = nair = oracle = 0.
    for g in groups:
        arm = chosen(model, g["root"]); best = max(g["returns"], key=g["returns"].get)
        correct += arm == best; selected_return += g["returns"][arm]
        fair += g["returns"]["fair"]; nair += g["returns"]["nair"]
        oracle += g["returns"][best]; regrets.append(g["returns"][best]-g["returns"][arm])
    return {"roots": n, "accuracy": correct/n if n else None,
            "mean_return": selected_return/n if n else None,
            "mean_regret": sum(regrets)/n if n else None,
            "always_fair_mean_return": fair/n if n else None,
            "always_nair_mean_return": nair/n if n else None,
            "oracle_mean_return": oracle/n if n else None}


def main():
    p = argparse.ArgumentParser(); p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--source", type=Path, required=True); p.add_argument("--brute", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True); p.add_argument("--approach-model", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True); p.add_argument("--threads", type=int, default=2)
    p.add_argument("--max-prefix", type=int, default=2400); p.add_argument("--horizon", type=int, default=120)
    a = p.parse_args(); [sys.path.insert(0, str(q)) for q in (a.repo, a.source/"train", a.brute)]
    torch.set_num_threads(a.threads); approach = json.loads(a.approach_model.read_text())
    groups = []; t0 = time.monotonic()
    for split, seeds in (("train", TRAIN_SEEDS), ("holdout", HOLDOUT_SEEDS)):
        for j, seed in enumerate(seeds):
            side = j % 2
            discovery = run_one(a.checkpoint, approach["weights"], seed, side, "nair", None,
                                a.max_prefix, a.horizon)
            if discovery["root"] is None:
                groups.append({"split": split, "seed": seed, "side": side, "supported": False})
                continue
            returns = {}; branches = {}
            for arm in ARMS:
                b = run_one(a.checkpoint, approach["weights"], seed, side, arm,
                            discovery["root"]["frame"], a.max_prefix, a.horizon)
                if b["prefix_sha256"] != discovery["prefix_sha256"]:
                    raise RuntimeError(f"prefix mismatch seed={seed} arm={arm}")
                returns[arm] = b["return"]; branches[arm] = {k: b[k] for k in
                    ("return", "damage_dealt", "damage_taken", "own_stocks_lost", "opp_stocks_lost")}
            groups.append({"split": split, "seed": seed, "side": side, "supported": True,
                           "prefix_sha256": discovery["prefix_sha256"], "root": discovery["root"],
                           "returns": returns, "branches": branches})
    train = [g for g in groups if g["split"] == "train" and g["supported"]]
    holdout = [g for g in groups if g["split"] == "holdout" and g["supported"]]
    if len(train) < 2 or not holdout:
        raise RuntimeError(f"insufficient roots train={len(train)} holdout={len(holdout)}")
    model = learn_stump(train); train_eval = evaluate(model, train); holdout_eval = evaluate(model, holdout)
    best_baseline = max(holdout_eval["always_fair_mean_return"], holdout_eval["always_nair_mean_return"])
    payload = {"schema": "fox-contact-fair-nair-counterfactual-v1",
        "method": "deterministic full-prefix replay per branch; Faynt cache/RNG reset identically",
        "exactness": {"prefix_hash_required": True, "native_checkpoint_claimed": False},
        "arms": list(ARMS), "train_seeds": list(TRAIN_SEEDS), "holdout_seeds": list(HOLDOUT_SEEDS),
        "horizon": a.horizon, "model": model, "train": train_eval, "holdout": holdout_eval,
        "promote": holdout_eval["mean_return"] > best_baseline,
        "groups": groups, "seconds": time.monotonic()-t0,
        "checkpoint_sha256": sha(a.checkpoint), "approach_policy_sha256": sha(a.approach_model)}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(payload, indent=2, sort_keys=True)+"\n")
    print(json.dumps({"model": model, "train": train_eval, "holdout": holdout_eval,
                      "promote": payload["promote"]}, sort_keys=True))


if __name__ == "__main__":
    main()
