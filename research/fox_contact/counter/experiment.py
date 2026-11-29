#!/usr/bin/env python3
"""Local exact-simulator search for an OWN Fox policy against Faynt Arena.

The candidate backbone is the repository's independently trained ``own_fox``
checkpoint.  Faynt is loaded only for the frozen opponent through its native
Hugging Face runtime.  A small CEM search tunes a deployable tactical selector;
no Faynt tensor is copied into the candidate.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_name, "8")

import numpy as np
import torch


BUTTON_A = 0x0100
BUTTON_B = 0x0200
BUTTON_X = 0x0400
BUTTON_Z = 0x0010


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


@dataclass(frozen=True)
class Params:
    """Seven bounded CEM coordinates used by the online selector."""

    edge_x: float
    recover_y: float
    near: float
    far: float
    attack_bias: float
    jump_bias: float
    shield_bias: float

    @classmethod
    def from_z(cls, z) -> "Params":
        z = np.clip(np.asarray(z, np.float64), -2.5, 2.5)
        return cls(
            edge_x=float(47 + 8 * z[0]),
            recover_y=float(-3 + 7 * z[1]),
            near=float(7 + 2.5 * z[2]),
            far=float(24 + 8 * z[3]),
            attack_bias=float(z[4]),
            jump_bias=float(z[5]),
            shield_bias=float(z[6]),
        )


def _toward(dx: np.ndarray) -> np.ndarray:
    return np.where(dx >= 0, 80, -80).astype(np.int8)


class TacticalSelector:
    """State-only macro selector over a small physical-controller repertoire.

    The policy never reads Faynt hidden state or weights.  ``apply`` receives
    the OWN checkpoint's decoded controller and may substitute one of five
    transparent tactics: recovery, approach, jab/shine, short-hop aerial, or
    shield.  Every substitution is representable by the arena controller ABI.
    """

    def __init__(self, params: list[Params], baseline: np.ndarray, candidate_side: np.ndarray):
        self.params = params
        self.baseline = np.asarray(baseline, bool)
        self.candidate_side = np.asarray(candidate_side, np.int64)
        self.age = np.zeros(len(params), np.int64)
        self.selected = {k: 0 for k in ("baseline", "recover", "approach", "attack", "jump", "shield")}

    def apply(self, frames: np.ndarray, raw: np.ndarray, active: np.ndarray) -> np.ndarray:
        out = raw.copy()
        self.age += active
        for i, p in enumerate(self.params):
            if not active[i] or self.baseline[i]:
                self.selected["baseline"] += int(active[i])
                continue
            me, opp = frames[i, self.candidate_side[i]]["me"], frames[i, self.candidate_side[i]]["opp"]
            x, y = float(me["pos"][0]), float(me["pos"][1])
            dx = float(opp["pos"][0] - x)
            dy = float(opp["pos"][1] - y)
            distance = math.hypot(dx, dy)
            row = out[i]
            # Recovery has absolute priority and points toward stage centre.
            if abs(x) > p.edge_x or y < p.recover_y:
                row["main_x"] = np.int8(-80 if x > 0 else 80)
                row["main_y"] = np.int8(80 if y < -8 else 35)
                row["c_x"] = row["c_y"] = 0
                jumps = int(me["jumps"])
                phase = int(self.age[i] % 12)
                row["buttons"] = np.uint16(BUTTON_X if jumps > 0 and phase < 2 else
                                            (BUTTON_B if y < -18 and phase < 3 else 0))
                self.selected["recover"] += 1
            elif distance > p.far:
                row["main_x"] = np.int8(80 if dx >= 0 else -80)
                row["main_y"] = 0
                row["c_x"] = row["c_y"] = 0
                row["buttons"] = 0
                self.selected["approach"] += 1
            elif distance < p.near:
                # CEM chooses among deterministic close-range macro families.
                phase = int(self.age[i] % 10)
                if p.shield_bias > max(p.attack_bias, p.jump_bias) and phase < 3:
                    row["main_x"] = row["main_y"] = 0
                    row["buttons"] = 0
                    row["l"] = 140
                    self.selected["shield"] += 1
                elif p.jump_bias > p.attack_bias:
                    row["main_x"] = np.int8(80 if dx >= 0 else -80)
                    row["buttons"] = np.uint16(BUTTON_X if phase < 2 else BUTTON_A)
                    self.selected["jump"] += 1
                else:
                    row["main_x"] = np.int8(80 if dx >= 0 else -80)
                    row["main_y"] = np.int8(-80 if phase < 3 else 0)
                    row["buttons"] = np.uint16(BUTTON_B if phase < 3 else BUTTON_A)
                    self.selected["attack"] += 1
            else:
                # Mid range: dash-grab every 12 frames, otherwise retain OWN BC.
                if self.age[i] % 12 < 3:
                    row["main_x"] = np.int8(80 if dx >= 0 else -80)
                    row["buttons"] = np.uint16(BUTTON_Z)
                    self.selected["attack"] += 1
                else:
                    self.selected["baseline"] += 1
        return out


def install_paths(source: Path, brute: Path, repo: Path) -> None:
    for value in (source / "train", brute, repo / "ops" / "mac"):
        if str(value) not in sys.path:
            sys.path.insert(0, str(value))
    os.environ.setdefault("MSL_CORE_LIBRARY", str(brute / "build/melee_core/python-release/libmelee_core.so"))
    os.environ.setdefault("MSL_DATA_DIR", str(Path.home() / "melee-data/msl-data"))
    os.environ["FARM_FAYNT_DEVICE"] = "cpu"
    os.environ.setdefault("FARM_FAYNT_THREADS", "8")


def play_batch(source: Path, own_checkpoint: Path, params: list[Params], seeds: list[int],
               stages: list[int], baseline: list[bool], max_frame: int, policy_seed: int,
               candidate_side: list[int] | None = None) -> dict:
    """Play one fixed batch with explicit candidate slot for orientation balance."""
    from meleebot.model import load
    from meleebot.rl import env as E
    from meleebot.rl.env import SelfPlay, to_inputs
    from meleebot.rl.policy import Actor
    from meleebot.schema import CHARACTERS
    from farm.common import Frame
    from farm.faynt import FayntBrain

    n = len(seeds)
    candidate_side = list(candidate_side if candidate_side is not None else [0] * n)
    if not (len(params) == len(stages) == len(baseline) == n):
        raise ValueError("batch columns differ")
    if len(candidate_side) != n or any(side not in (0, 1) for side in candidate_side):
        raise ValueError("candidate_side must contain one 0/1 per lane")
    fox = CHARACTERS.index("FOX")

    class Fixed(SelfPlay):
        def _configure(self, ids):
            configs = []
            for lane in ids:
                lane = int(lane)
                chars = (fox, fox)
                self._next_stage[lane] = E.fe.STAGE_INDEX[int(stages[lane])]
                self._next_chars[lane] = chars
                self.games += 1
                configs.append(self.msl.MatchConfig(
                    stage=int(stages[lane]), seed=int(seeds[lane]) & 0xFFFFFFFF,
                    max_frame=self.max_frame,
                    players=tuple(self.msl.PlayerConfig(int(E.INTERNAL[c]), controller_port=port)
                                  for port, c in enumerate(chars))))
            self.env.configure_matches(configs, env_ids=np.asarray(ids))

    torch.manual_seed(policy_seed)
    np.random.seed(policy_seed)
    model, checkpoint = load(own_checkpoint, "cpu")
    model.eval().requires_grad_(False)
    env = Fixed(n, seed=0, max_frame=max_frame)
    own_actors = []
    for side in (0, 1):
        idx = np.asarray([i for i, value in enumerate(candidate_side) if value == side])
        if len(idx):
            own_actors.append(Actor(model, checkpoint, idx, side, delay=0, rank="UNKNOWN", win=None,
                                    temperature=1.0, device="cpu", graphs=False))
    faynt = FayntBrain("faynt:10M-Arena,temperature=1",
                       [(i, 2 if candidate_side[i] == 0 else 1) for i in range(n)],
                       seed=policy_seed + 991, check=False, graph=False)
    inputs = np.zeros((n, 2), env.env.raw_action_view.dtype["players"].base)
    previous = np.zeros(n, dtype=env.env.raw_action_view.dtype)
    frames, frame_id = env.frames.copy(), env.frame_id.copy()
    last_done = np.zeros(n, bool)
    finished = np.zeros(n, bool)
    has_input = np.zeros(n, bool)
    selector = TacticalSelector(params, np.asarray(baseline), np.asarray(candidate_side))
    damage = np.zeros((n, 2), np.float64)
    terminal = [None] * n
    started = time.monotonic()
    try:
        while not finished.all():
            start = frame_id == 0
            active = (frame_id >= 0) & ~last_done & ~finished
            own = np.zeros(n, dtype=inputs.dtype)
            for actor in own_actors:
                idx, side = actor.idx, actor.side
                chars = env.chars[idx] if side == 0 else env.chars[idx, ::-1]
                token = actor.tokens(frames[idx, side], start[idx], chars, env.stage[idx])
                choice = actor.act(token, start[idx], active[idx])
                own[idx] = to_inputs(choice, actor.centers, np.zeros(len(idx), dtype=inputs.dtype))
            selected = selector.apply(frames, own, active)
            for lane, side in enumerate(candidate_side):
                inputs[lane, side] = selected[lane]

            ff = Frame(env.env.current_frame, previous, has_input, start, ~finished)
            faynt_rows = faynt.act(ff)
            for j, (lane, port) in enumerate(faynt.seats):
                if not finished[lane]:
                    inputs[lane, port - 1] = faynt_rows[j]
            before = frames.copy()
            out, done, _fresh = env.step(inputs)
            frames = out.copy()
            for lane in np.flatnonzero(~finished):
                for side in (0, 1):
                    old = float(before[lane, side]["me"]["percent"])
                    new = float(frames[lane, side]["me"]["percent"])
                    damage[lane, side] += max(new - old, 0.0)
            previous["players"][:, :2] = inputs
            has_input |= ~finished
            for lane in np.flatnonzero(done & ~finished):
                side = candidate_side[lane]
                me = frames[lane, side]
                stocks = [int(me["me"]["stocks"]), int(me["opp"]["stocks"])]
                percents = [float(me["me"]["percent"]), float(me["opp"]["percent"])]
                key0, key1 = (stocks[0], -percents[0]), (stocks[1], -percents[1])
                winner = -1 if key0 == key1 else int(key1 > key0)
                terminal[lane] = {"stocks": stocks, "percents": percents, "winner": winner,
                                  "frame": int(frame_id[lane])}
                finished[lane] = True
            last_done, frame_id = done, env.frame_id.copy()
    finally:
        env.close()
    games = []
    for i, t in enumerate(terminal):
        score = 0.5 if t["winner"] < 0 else float(t["winner"] == 0)
        side = candidate_side[i]
        reward = ((t["stocks"][0] - t["stocks"][1]) +
                  0.01 * (damage[i, 1 - side] - damage[i, side]))
        games.append({"lane": i, "seed": seeds[i], "stage": stages[i], "baseline": baseline[i],
                      "candidate_side": side,
                      "score": score, "stock_margin": t["stocks"][0] - t["stocks"][1],
                      "damage_dealt": float(damage[i, 1 - side]),
                      "damage_taken": float(damage[i, side]),
                      "damage_margin": float(damage[i, 1 - side] - damage[i, side]),
                      "rollout_return": float(reward), "terminal": t})
    return {"games": games, "seconds": time.monotonic() - started,
            "selector_counts": selector.selected}


def cem_search(args, source: Path, own: Path) -> tuple[np.ndarray, list[dict]]:
    rng = np.random.default_rng(args.search_seed)
    mean, std = np.zeros(7), np.ones(7)
    history = []
    for iteration in range(args.iterations):
        population = rng.normal(mean, std, size=(args.population, 7))
        # Preserve an unmodified-centre member each generation.
        population[0] = mean
        zs, seeds, stages, baseline, owner = [], [], [], [], []
        for member, z in enumerate(population):
            for rep in range(args.train_seeds):
                zs.append(Params.from_z(z))
                seeds.append(args.train_seed_base + iteration * 1000 + member * 20 + rep)
                stages.append((31, 32)[rep % 2])
                baseline.append(False)
                owner.append(member)
        run = play_batch(source, own, zs, seeds, stages, baseline, args.max_frame,
                         args.policy_seed + iteration)
        returns = np.zeros(args.population)
        for game, member in zip(run["games"], owner):
            returns[member] += game["rollout_return"] / args.train_seeds
        elite = np.argsort(returns)[-args.elite:]
        mean = population[elite].mean(0)
        std = np.maximum(population[elite].std(0), 0.15)
        history.append({"iteration": iteration, "returns": returns.tolist(),
                        "elite": elite.tolist(), "mean": mean.tolist(), "std": std.tolist(),
                        "seconds": run["seconds"]})
        print(json.dumps(history[-1]), flush=True)
    return mean, history


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--brute", type=Path, required=True)
    ap.add_argument("--own-checkpoint", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--population", type=int, default=6)
    ap.add_argument("--elite", type=int, default=2)
    ap.add_argument("--iterations", type=int, default=2)
    ap.add_argument("--train-seeds", type=int, default=2)
    ap.add_argument("--eval-seeds", type=int, default=6)
    ap.add_argument("--max-frame", type=int, default=1200)
    ap.add_argument("--search-seed", type=int, default=55261129)
    ap.add_argument("--policy-seed", type=int, default=56261129)
    ap.add_argument("--train-seed-base", type=int, default=57261100)
    ap.add_argument("--eval-seed-base", type=int, default=58261100)
    args = ap.parse_args()
    if args.out.exists():
        ap.error("output exists")
    install_paths(args.source, args.brute, args.repo)
    torch.set_num_threads(8)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    best, history = cem_search(args, args.source, args.own_checkpoint)
    p = Params.from_z(best)
    params, seeds, stages, baseline, sides = [], [], [], [], []
    for rep in range(args.eval_seeds):
        for side in (0, 1):
            for is_baseline in (False, True):
                params.append(p)
                seeds.append(args.eval_seed_base + rep)
                stages.append((31, 32)[rep % 2])
                baseline.append(is_baseline)
                sides.append(side)
    evaluation = play_batch(args.source, args.own_checkpoint, params, seeds, stages,
                            baseline, args.max_frame, args.policy_seed + 100, sides)
    cand = [g for g in evaluation["games"] if not g["baseline"]]
    ctrl = [g for g in evaluation["games"] if g["baseline"]]
    result = {
        "schema": "fox_contact_counter_cem.v1",
        "identity": {
            "candidate": "OWN Fox step25300 plus learned tactical selector",
            "candidate_checkpoint": args.own_checkpoint.name,
            "candidate_sha256": sha256(args.own_checkpoint),
            "opponent": "Faynt-10M-Arena native checkpoint (frozen)",
        },
        "search": {"method": "CEM over exact-simulator rollout return", "history": history,
                   "best_z": best.tolist(), "params": p.__dict__},
        "evaluation": {**evaluation,
            "candidate_score": float(sum(g["score"] for g in cand)),
            "baseline_score": float(sum(g["score"] for g in ctrl)),
            "candidate_mean_stock_margin": float(np.mean([g["stock_margin"] for g in cand])),
            "baseline_mean_stock_margin": float(np.mean([g["stock_margin"] for g in ctrl])),
            "fresh_seeds": sorted(set(g["seed"] for g in cand)),
        },
        "abi": {"observations": "meleebot.schema.FRAME from exact melee-brute state",
                "candidate_action": "raw controller dtype buttons,u16; axes,i8; triggers,u8",
                "opponent_runtime": "Faynt native parser+codec+KV cache on CPU",
                "deployable_without_rollback": True},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"out": str(args.out), "params": p.__dict__,
                      "candidate_score": result["evaluation"]["candidate_score"],
                      "baseline_score": result["evaluation"]["baseline_score"]}), flush=True)


if __name__ == "__main__":
    main()
