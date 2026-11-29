#!/usr/bin/env python3
"""Isolated-candidate Expert Iteration control with a frozen policy opponent."""
from __future__ import annotations

import argparse, hashlib, json, math, platform, time
from pathlib import Path
import numpy as np
import torch

from pilot import (MACROS, Net, action, actual_step, episode, features, fixed_env,
                   priors_value, reward, train)


class CandidateSearch:
    """Root PUCT for one candidate; the opponent always uses one frozen policy."""
    def __init__(self, env, sims=16, chunk=4, depth=2, c=1.4):
        self.env, self.raw = env, env.env
        self.sims, self.chunk, self.depth, self.c = sims, chunk, depth, c
        self.workspace = self.raw.checkpoint(0)

    def restore(self):
        self.raw.rollback(0, self.workspace)
        if self.raw.t >= self.raw.length:
            self.raw.reset_cursor()
        self.raw.observe()

    def run(self, candidate, opponent, side, uniform, rollout_seed):
        self.raw.checkpoint(0, out=self.workspace)
        root = self.raw.current_frame[0]["slots"][:2].copy()
        learned_prior, _ = priors_value(candidate, features(root, side))
        prior = np.ones(len(MACROS)) / len(MACROS) if uniform else learned_prior
        n = np.zeros(len(MACROS), np.int32)
        w = np.zeros(len(MACROS), float)
        dtype = self.raw.raw_action_view.dtype["players"].base
        pair = np.zeros(2, dtype=dtype)
        rng = np.random.default_rng(rollout_seed)
        for _ in range(self.sims):
            total = max(int(n.sum()), 1)
            q = np.divide(w, np.maximum(n, 1))
            chosen = int(np.argmax(q + self.c * prior * math.sqrt(total) / (1 + n)))
            self.restore()
            for depth in range(self.depth):
                slots = self.raw.current_frame[0]["slots"][:2]
                # The depth-1 rollout policy and value evaluator are identical in
                # uniform and guided arms. Only the root PUCT prior changes.
                own = chosen if depth == 0 else int(np.argmax(priors_value(
                    candidate, features(slots, side))[0]))
                opp_p = priors_value(opponent, features(slots, 1-side))[0]
                other = int(rng.choice(len(MACROS), p=opp_p / opp_p.sum()))
                acts = (own, other) if side == 0 else (other, own)
                for frame in range(self.chunk):
                    now = self.raw.current_frame[0]["slots"][:2]
                    pair[0] = action(dtype, MACROS[acts[0]], now[0], now[1], frame)
                    pair[1] = action(dtype, MACROS[acts[1]], now[1], now[0], frame)
                    if self.raw.t >= self.raw.length:
                        self.raw.reset_cursor()
                    self.raw.raw_action_view[self.raw.t]["players"][0, :2] = pair
                    self.raw.step()
            end = self.raw.current_frame[0]["slots"][:2]
            _, leaf = priors_value(candidate, features(end, side))
            score = reward(root, end, side) + .5 * leaf
            n[chosen] += 1
            w[chosen] += score
        self.restore()
        return n, {"expansions": self.sims,
                   "native_steps": self.sims*self.chunk*self.depth}


def isolated_episode(candidate, opponent, seed, stage, source, mode, side,
                     sims=16, max_frame=900):
    env = fixed_env(seed, stage, max_frame, source)
    search = CandidateSearch(env, sims=sims)
    initial = None
    terminal = "horizon"
    budget = {"expansions": 0, "native_steps": 0}
    own_rng = np.random.default_rng(seed + 1777)
    opp_rng = np.random.default_rng(seed + 2777)
    decisions = 0
    try:
        while env.frame_id[0] < 0:
            actual_step(env, 0, 0, search.chunk)
        for _ in range(max_frame // search.chunk):
            slots = env.env.current_frame[0]["slots"][:2].copy()
            if initial is None:
                initial = slots.copy()
            own_p = priors_value(candidate, features(slots, side))[0]
            if mode in ("uniform", "guided"):
                own_p, used = search.run(candidate, opponent, side,
                                         mode == "uniform",
                                         seed*100000 + decisions)
                budget = {k: budget[k] + used[k] for k in budget}
            opp_p = priors_value(opponent, features(slots, 1-side))[0]
            own = int(own_rng.choice(len(MACROS), p=own_p/own_p.sum()))
            other = int(opp_rng.choice(len(MACROS), p=opp_p/opp_p.sum()))
            a, b = (own, other) if side == 0 else (other, own)
            done = actual_step(env, a, b, search.chunk)
            decisions += 1
            end = env.env.current_frame[0]["slots"][:2]
            if (int(end[0]["stocks"]) < int(initial[0]["stocks"]) or
                    int(end[1]["stocks"]) < int(initial[1]["stocks"])):
                terminal = "stock"
                break
            if done:
                terminal = "game"
                break
        end = env.env.current_frame[0]["slots"][:2].copy()
        z = float(np.tanh(2*reward(initial, end, side)))
        return {"seed": seed, "stage": stage, "mode": mode,
                "candidate_side": side, "candidate_value": z,
                "terminal": terminal, "stocks": [int(end[0]["stocks"]), int(end[1]["stocks"])],
                "percents": [float(end[0]["percent"]), float(end[1]["percent"])],
                "decisions": decisions, **budget}
    finally:
        env.close()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def evaluate(candidate, initial, opponent, seeds, source, sims, modes):
    rows = []
    for seed in seeds:
        for side in (0, 1):
            for mode in modes:
                net = initial if mode == "initial_policy" else candidate
                actual_mode = "policy" if mode.endswith("policy") else mode
                row = isolated_episode(net, opponent, seed,
                                       31 if seed % 2 == 0 else 32,
                                       source, actual_mode, side, sims)
                row["mode"] = mode
                rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--sims", type=int, default=16)
    ap.add_argument("--cycles", type=int, default=3)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    torch.manual_seed(94001); np.random.seed(94001)
    net = Net(); net.policy.bias.data[MACROS.index("approach")] = 1.
    initial = Net(); initial.load_state_dict(net.state_dict()); initial.eval()
    opponent = Net(); opponent.load_state_dict(initial.state_dict()); opponent.eval()
    initial_path = args.out/"snapshot_initial.pt"
    torch.save(initial.state_dict(), initial_path)
    replay, cycles = [], []
    for cycle in range(args.cycles):
        before = Net(); before.load_state_dict(net.state_dict()); before.eval()
        dev_seeds = tuple(range(94200 + cycle*20, 94208 + cycle*20))
        generated, games = [], []
        generation_started = time.perf_counter()
        for i, seed in enumerate(dev_seeds):
            rows, game = episode(before, before, seed, (31, 32)[i % 2],
                                 args.source, "guided", args.sims, collect=True)
            generated.extend(rows); games.append(game)
        generation_seconds = time.perf_counter() - generation_started
        replay.extend(generated)
        stats = train(net, replay, before, epochs=40)
        net.eval()
        path = args.out/f"snapshot_cycle{cycle+1}.pt"
        torch.save(net.state_dict(), path)
        diagnostic = tuple(range(94300 + cycle*10, 94304 + cycle*10))
        evaluation = evaluate(net, initial, opponent, diagnostic, args.source,
                              args.sims, ("initial_policy", "final_policy"))
        cycles.append({"cycle": cycle+1, "development_seeds": list(dev_seeds),
                       "development": games, "new_examples": len(generated),
                       "replay_examples": len(replay),
                       "generation_seconds": generation_seconds,
                       "examples_per_second": len(generated)/generation_seconds,
                       "train": stats, "diagnostic_seeds": list(diagnostic),
                       "evaluation": evaluation, "snapshot_sha256": sha(path)})
    final_seeds = tuple(range(94400, 94412))
    final = evaluate(net, initial, opponent, final_seeds, args.source, args.sims,
                     ("initial_policy", "final_policy", "uniform", "guided"))
    result = {
        "schema": "fox_contact_expert_iteration_isolated.v1",
        "method": "depth-2 candidate-only root PUCT; frozen policy opponent",
        "macros": list(MACROS),
        "seeds": {"development_by_cycle": [c["development_seeds"] for c in cycles],
                  "diagnostic_by_cycle": [c["diagnostic_seeds"] for c in cycles],
                  "untouched_final": list(final_seeds)},
        "budget": {"sims": args.sims, "depth": 2, "chunk": 4,
                   "native_steps_per_candidate_search": args.sims*8},
        "opponent": "frozen initial own network; policy-only in every arm",
        "cycles": cycles, "final_evaluation": final,
        "snapshot_initial_sha256": sha(initial_path),
        "runtime": {"platform": platform.platform(), "torch": torch.__version__,
                    "wall_seconds": time.perf_counter()-started},
        "limits": ["first-stock or 900-frame truncated episodes, not full-game AlphaZero",
                   "root-only PUCT with a common learned depth-1 rollout",
                   "uniform changes only the candidate root prior",
                   "no human or rival actions used as targets"]}
    (args.out/"result.json").write_text(json.dumps(result, indent=2,
                                                    sort_keys=True,
                                                    allow_nan=False)+"\n")
    print(json.dumps({"wall_seconds": result["runtime"]["wall_seconds"],
                      "final_games": len(final),
                      "examples": len(replay)}, sort_keys=True))


if __name__ == "__main__":
    main()
