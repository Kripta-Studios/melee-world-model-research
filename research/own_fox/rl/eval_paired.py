"""Paired short-horizon simulator evaluation of an RL candidate against its BC parent."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch


def file_sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("baseline", type=Path)
    p.add_argument("candidate", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--seeds", default=",".join(str(x) for x in range(38100, 38116)))
    p.add_argument("--max-frame", type=int, default=1200)
    p.add_argument("--policy-seed", type=int, default=38199)
    p.add_argument("--threads", type=int, choices=(1, 2), default=2)
    a = p.parse_args()
    seeds = [int(x) for x in a.seeds.split(",")]
    if a.out.exists():
        p.error("output exists; refusing overwrite")
    sys.path.insert(0, str(a.source.resolve() / "train"))
    from meleebot.model import load
    from meleebot.rl import env as E
    from meleebot.rl.env import SelfPlay, to_inputs
    from meleebot.rl.policy import Actor
    from meleebot.schema import CHARACTERS

    os.environ.setdefault("OMP_NUM_THREADS", str(a.threads))
    torch.set_num_threads(a.threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    torch.manual_seed(a.policy_seed)
    np.random.seed(a.policy_seed)
    base, bck = load(a.baseline, "cpu")
    cand, cck = load(a.candidate, "cpu")
    if base.config != cand.config:
        raise SystemExit("config mismatch")
    base.requires_grad_(False).eval()
    cand.requires_grad_(False).eval()
    fox = CHARACTERS.index("FOX")
    n = 2 * len(seeds)
    stage_ids = [E.STAGE_IDS[i % len(E.STAGE_IDS)] for i in range(len(seeds))]

    class Paired(SelfPlay):
        def _configure(self, ids):
            cfgs = []
            for lane in ids:
                pair = int(lane) // 2
                stage, chars = stage_ids[pair], (fox, fox)
                self._next_stage[lane], self._next_chars[lane] = E.fe.STAGE_INDEX[int(stage)], chars
                self.games += 1
                cfgs.append(self.msl.MatchConfig(
                    stage=int(stage), seed=seeds[pair], max_frame=self.max_frame,
                    players=tuple(self.msl.PlayerConfig(int(E.INTERNAL[c]), controller_port=port)
                                  for port, c in enumerate(chars))))
            self.env.configure_matches(cfgs, env_ids=np.asarray(ids))

    env = Paired(n, seed=0, max_frame=a.max_frame)
    even, odd = np.arange(0, n, 2), np.arange(1, n, 2)
    actors = [
        Actor(cand, cck, even, 0, delay=0, device="cpu", graphs=False),
        Actor(base, bck, odd, 0, delay=0, device="cpu", graphs=False),
        Actor(base, bck, even, 1, delay=0, device="cpu", graphs=False),
        Actor(cand, cck, odd, 1, delay=0, device="cpu", graphs=False),
    ]
    inputs = np.zeros((n, 2), env.env.raw_action_view.dtype["players"].base)
    frames, fid = env.frames.copy(), env.frame_id.copy()
    last_done, finished = np.zeros(n, bool), np.zeros(n, bool)
    damage = np.zeros((n, 2), np.float64)
    nonneutral = np.zeros((n, 2), np.int64)
    changes = np.zeros((n, 2), np.int64)
    decisions = np.zeros((n, 2), np.int64)
    prev_inputs = np.zeros_like(inputs)
    hashes = [hashlib.sha256() for _ in range(n)]
    terminal = [None] * n
    try:
        while not finished.all():
            start = fid == 0
            active = (fid >= 0) & ~last_done & ~finished
            for actor in actors:
                idx, side = actor.idx, actor.side
                view = frames[idx, side]
                chars = env.chars[idx] if side == 0 else env.chars[idx, ::-1]
                tok = actor.tokens(view, start[idx], chars, env.stage[idx])
                choice = actor.act(tok, start[idx], active[idx])
                # Advanced indexing returns a copy; assign the decoded rows back explicitly.
                decoded = to_inputs(choice, actor.centers, np.zeros(len(idx), dtype=inputs.dtype))
                inputs[idx, side] = decoded
            for lane in np.flatnonzero(~finished):
                hashes[lane].update(inputs[lane].tobytes())
                for side in (0, 1):
                    raw = inputs[lane, side]
                    nonneutral[lane, side] += int(any(int(raw[k]) != 0 for k in raw.dtype.names))
                    changes[lane, side] += int(raw.tobytes() != prev_inputs[lane, side].tobytes())
                    decisions[lane, side] += 1
            prev_inputs[:] = inputs
            before = frames.copy()
            out, done, _fresh = env.step(inputs)
            frames = out.copy()
            for lane in np.flatnonzero(~finished):
                for side in (0, 1):
                    old = float(before[lane, side]["me"]["percent"])
                    new = float(frames[lane, side]["me"]["percent"])
                    damage[lane, side] += max(new - old, 0.0)
            for lane in np.flatnonzero(done & ~finished):
                me = frames[lane, 0]
                stocks = [int(me["me"]["stocks"]), int(me["opp"]["stocks"])]
                percents = [float(me["me"]["percent"]), float(me["opp"]["percent"])]
                key0, key1 = (stocks[0], -percents[0]), (stocks[1], -percents[1])
                winner = -1 if key0 == key1 else int(key1 > key0)
                terminal[lane] = dict(stocks=stocks, percents=percents, winner_side=winner,
                                      frames=int(fid[lane]))
                finished[lane] = True
            last_done, fid = done, env.frame_id.copy()
    finally:
        env.close()

    games = []
    for lane in range(n):
        candidate_side = lane % 2
        t = terminal[lane]
        win = 0.5 if t["winner_side"] < 0 else float(t["winner_side"] == candidate_side)
        games.append(dict(pair=lane // 2, seed=seeds[lane // 2], stage=int(stage_ids[lane // 2]),
                          candidate_side=candidate_side, candidate_win=win,
                          candidate_stock_margin=t["stocks"][candidate_side] - t["stocks"][1-candidate_side],
                          candidate_damage_dealt=float(damage[lane, 1-candidate_side]),
                          candidate_damage_taken=float(damage[lane, candidate_side]),
                          trajectory_sha256=hashes[lane].hexdigest(), terminal=t,
                          candidate_nonneutral_rate=float(nonneutral[lane, candidate_side] / decisions[lane, candidate_side]),
                          baseline_nonneutral_rate=float(nonneutral[lane, 1-candidate_side] / decisions[lane, 1-candidate_side]),
                          candidate_change_rate=float(changes[lane, candidate_side] / decisions[lane, candidate_side]),
                          baseline_change_rate=float(changes[lane, 1-candidate_side] / decisions[lane, 1-candidate_side])))
    result = dict(schema="own-fox-rl-paired-eval-v1", baseline_sha256=file_sha(a.baseline),
                  candidate_sha256=file_sha(a.candidate), pairs=len(seeds), games=len(games),
                  candidate_score=sum(g["candidate_win"] for g in games),
                  mean_stock_margin=float(np.mean([g["candidate_stock_margin"] for g in games])),
                  mean_damage_margin=float(np.mean([g["candidate_damage_dealt"]-g["candidate_damage_taken"] for g in games])),
                  unique_trajectories=len({g["trajectory_sha256"] for g in games}),
                  mean_candidate_nonneutral=float(np.mean([g["candidate_nonneutral_rate"] for g in games])),
                  mean_baseline_nonneutral=float(np.mean([g["baseline_nonneutral_rate"] for g in games])),
                  mean_candidate_change=float(np.mean([g["candidate_change_rate"] for g in games])),
                  mean_baseline_change=float(np.mean([g["baseline_change_rate"] for g in games])),
                  games_detail=games,
                  interpretation="Short paired simulator diagnostic; not a strength claim")
    a.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "games_detail"}))


if __name__ == "__main__":
    main()
