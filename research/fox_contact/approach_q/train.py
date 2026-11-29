#!/usr/bin/env python3
"""Train a contextual far-entry selector against frozen native Faynt Arena.

Only candidate macro IDs and episode returns are learned.  Opponent controller
rows are consumed by the simulator but are never written to the dataset.
"""
from __future__ import annotations

import argparse, hashlib, json, math, os, sys, time
from collections import Counter
from pathlib import Path

for _n in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_n, "4")

import numpy as np
import torch

BUTTON_A, BUTTON_B, BUTTON_X = 0x0100, 0x0200, 0x0400
ARMS = ("ground", "sh_nair", "overshoot_front", "overshoot_cross",
        "shield_advance", "height_laser")
FEATURES = ("bias", "far", "vertical", "candidate_high", "near_edge")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()


def feature(frame, side: int) -> np.ndarray:
    me, opp = frame[side]["me"], frame[side]["opp"]
    x, y = float(me["pos"][0]), float(me["pos"][1])
    dx, dy = float(opp["pos"][0] - x), float(opp["pos"][1] - y)
    gap = abs(dx)
    return np.asarray((1., np.clip((gap - 30.) / 35., -1., 1.),
                       np.clip(dy / 25., -1., 1.), float(y > 8),
                       float(abs(x) > 38)), np.float64)


class EntrySelector:
    """Execute one auditable physical macro per lane only at long range."""
    def __init__(self, arms, sides):
        self.arms, self.sides = list(arms), np.asarray(sides, np.int64)
        self.phase = np.zeros(len(arms), np.int64)
        self.context_sum = np.zeros((len(arms), len(FEATURES)), np.float64)
        self.context_n = np.zeros(len(arms), np.int64)
        self.counts = Counter()

    def apply(self, frames, raw, active):
        out = raw.copy()
        for i in np.flatnonzero(active):
            side, arm = self.sides[i], self.arms[i]
            me, opp = frames[i, side]["me"], frames[i, side]["opp"]
            x, y = float(me["pos"][0]), float(me["pos"][1])
            dx = float(opp["pos"][0] - x); gap = abs(dx)
            # Preserve the independently-trained actor outside far-entry neutral.
            if gap < 27 or y < -3 or abs(x) > 52:
                self.phase[i] = 0; self.counts["backbone"] += 1; continue
            row, toward = out[i], (80 if dx >= 0 else -80)
            p = int(self.phase[i] % 16); self.phase[i] += 1
            row["main_x"], row["main_y"] = np.int8(toward), np.int8(0)
            row["c_x"] = row["c_y"] = 0; row["buttons"] = 0; row["l"] = row["r"] = 0
            if arm == "ground":
                pass
            elif arm == "sh_nair":
                row["buttons"] = np.uint16(BUTTON_X if p < 2 else (BUTTON_A if 3 <= p < 6 else 0))
            elif arm == "overshoot_front":
                row["main_x"] = np.int8(toward if p < 11 else -toward)
            elif arm == "overshoot_cross":
                row["main_x"] = np.int8(toward if p < 13 else -toward)
                row["buttons"] = np.uint16(BUTTON_X if p in (8, 9) else 0)
            elif arm == "shield_advance":
                row["main_x"] = np.int8(toward if p < 7 else 0)
                row["l"] = np.uint8(150 if 7 <= p < 13 else 0)
            elif arm == "height_laser":
                row["main_x"] = np.int8(toward if p >= 7 else 0)
                row["buttons"] = np.uint16(BUTTON_X if p < 2 else (BUTTON_B if p in (4, 5) else 0))
            self.context_sum[i] += feature(frames[i], side); self.context_n[i] += 1
            self.counts[arm] += 1
        return out


class QEntrySelector(EntrySelector):
    def __init__(self, arms, sides, weights, q_mask, safe_exit_mask=None, conversion_arms=None,
                 conversion_weights=None):
        super().__init__(arms, sides)
        self.weights = {k: np.asarray(v, float) for k, v in weights.items()}
        self.q_mask = np.asarray(q_mask, bool)
        self.safe_exit_mask = np.zeros(len(arms), bool) if safe_exit_mask is None else np.asarray(safe_exit_mask, bool)
        self.exit_remaining = np.zeros(len(arms), np.int64)
        self.conversion_arms = list(conversion_arms or ["backbone"] * len(arms))
        self.conversion_current = list(self.conversion_arms)
        self.conversion_weights = ({k: np.asarray(v,float) for k,v in conversion_weights.items()}
                                   if conversion_weights else None)
        self.conversion_remaining = np.zeros(len(arms), np.int64)
        self.conversion_window = np.zeros(len(arms), np.int64)
        self.conversion_cooldown = np.zeros(len(arms), np.int64)
        self.conversion_triggers = np.zeros(len(arms), np.int64)
        self.conversion_context_sum = np.zeros((len(arms), 4), np.float64)

    def trigger_safe_exit(self, lane):
        if self.safe_exit_mask[lane]: self.exit_remaining[lane] = 18

    def apply(self, frames, raw, active):
        # Hold each choice for a complete physical macro cycle, then reconsider.
        self.conversion_window = np.maximum(self.conversion_window - active, 0)
        self.conversion_cooldown = np.maximum(self.conversion_cooldown - active, 0)
        for i in np.flatnonzero(active):
            side = self.sides[i]; me, opp = frames[i, side]["me"], frames[i, side]["opp"]
            gap = abs(float(opp["pos"][0] - me["pos"][0])); pct = float(opp["percent"])
            edge = abs(float(opp["pos"][0]))
            vulnerable = gap <= 20 and (pct >= 55 or edge >= 37) and float(me["pos"][1]) > -4
            if (self.conversion_arms[i] != "backbone" and vulnerable and
                    self.conversion_cooldown[i] == 0 and self.conversion_remaining[i] == 0):
                self.conversion_remaining[i] = 14; self.conversion_window[i] = 90
                self.conversion_cooldown[i] = 120; self.conversion_triggers[i] += 1
                self.conversion_context_sum[i] += (1., np.clip((pct-55)/80,-1,1),
                                                   np.clip((edge-30)/30,-1,1),
                                                   np.clip(float(opp["pos"][1]-me["pos"][1])/25,-1,1))
                if self.conversion_arms[i] == "conversion_q":
                    cx = self.conversion_context_sum[i] / self.conversion_triggers[i]
                    self.conversion_current[i] = max(self.conversion_weights,
                        key=lambda a: float(self.conversion_weights[a] @ cx))
        converting = self.conversion_remaining > 0
        exiting = self.exit_remaining > 0
        for i in np.flatnonzero(active & self.q_mask & ~exiting & ~converting):
            if self.phase[i] % 16 == 0:
                x = feature(frames[i], self.sides[i])
                self.arms[i] = max(self.weights, key=lambda a: float(self.weights[a] @ x))
        out = super().apply(frames, raw, active & ~exiting & ~converting)
        for i in np.flatnonzero(active & exiting):
            side = self.sides[i]; me, opp = frames[i, side]["me"], frames[i, side]["opp"]
            x = float(me["pos"][0]); gap = abs(float(opp["pos"][0] - x)); r = self.exit_remaining[i]
            row = out[i]; row["main_y"] = row["c_x"] = row["c_y"] = 0
            row["buttons"] = 0; row["l"] = row["r"] = 0
            if r > 10 and gap < 22:
                row["main_x"] = 0; row["l"] = np.uint8(150); self.counts["safe_exit_shield"] += 1
            else:
                row["main_x"] = np.int8(-80 if x > 0 else 80); self.counts["safe_exit_centre"] += 1
            self.exit_remaining[i] -= 1
        for i in np.flatnonzero(active & converting):
            side = self.sides[i]; me, opp = frames[i, side]["me"], frames[i, side]["opp"]
            dx = float(opp["pos"][0] - me["pos"][0]); toward = 80 if dx >= 0 else -80
            p = 14 - int(self.conversion_remaining[i]); arm = self.conversion_current[i]
            row = out[i]; row["main_x"] = np.int8(toward); row["main_y"] = 0
            row["c_x"] = row["c_y"] = 0; row["buttons"] = 0; row["l"] = row["r"] = 0
            if arm == "usmash": row["c_y"] = np.int8(80 if 2 <= p < 6 else 0)
            elif arm == "shine":
                row["main_y"] = np.int8(-80 if p < 4 else 0); row["buttons"] = np.uint16(BUTTON_B if p < 4 else (BUTTON_X if p in (5,6) else 0))
            elif arm == "bair":
                row["buttons"] = np.uint16(BUTTON_X if p < 2 else 0); row["c_x"] = np.int8(-toward if 4 <= p < 8 else 0)
            elif arm == "uair":
                row["buttons"] = np.uint16(BUTTON_X if p < 2 else 0); row["c_y"] = np.int8(80 if 4 <= p < 8 else 0)
            elif arm == "edge_bair":
                row["main_x"] = np.int8(toward if p < 5 else -toward); row["buttons"] = np.uint16(BUTTON_X if p in (3,4) else 0)
                row["c_x"] = np.int8(-toward if 6 <= p < 10 else 0)
            self.counts[f"convert_{arm}"] += 1; self.conversion_remaining[i] -= 1
        return out


def play_population(source: Path, own_checkpoint: Path, arms, seeds, stages, sides,
                    max_frame: int, policy_seed: int, selector_weights=None, q_mask=None,
                    safe_exit_mask=None, conversion_arms=None, conversion_weights=None):
    from meleebot.model import load
    from meleebot.rl import env as E
    from meleebot.rl.env import SelfPlay, to_inputs
    from meleebot.rl.policy import Actor
    from meleebot.schema import CHARACTERS
    from farm.common import Frame
    from farm.faynt import FayntBrain
    n, fox = len(arms), CHARACTERS.index("FOX")

    class Fixed(SelfPlay):
        def _configure(self, ids):
            configs = []
            for lane0 in ids:
                lane = int(lane0); self._next_stage[lane] = E.fe.STAGE_INDEX[int(stages[lane])]
                self._next_chars[lane] = (fox, fox); self.games += 1
                configs.append(self.msl.MatchConfig(stage=int(stages[lane]), seed=int(seeds[lane]),
                    max_frame=self.max_frame, players=tuple(self.msl.PlayerConfig(int(E.INTERNAL[fox]),
                    controller_port=p) for p in range(2))))
            self.env.configure_matches(configs, env_ids=np.asarray(ids))

    torch.manual_seed(policy_seed); np.random.seed(policy_seed)
    model, checkpoint = load(own_checkpoint, "cpu"); model.eval().requires_grad_(False)
    env = Fixed(n, seed=0, max_frame=max_frame)
    actors = []
    for side in (0, 1):
        idx = np.asarray([i for i, s in enumerate(sides) if s == side])
        if len(idx): actors.append(Actor(model, checkpoint, idx, side, delay=0, rank="UNKNOWN",
            win=None, temperature=1., device="cpu", graphs=False))
    faynt = FayntBrain("faynt:10M-Arena,temperature=1",
        [(i, 2 if sides[i] == 0 else 1) for i in range(n)], seed=policy_seed + 701,
        check=False, graph=False)
    inputs = np.zeros((n, 2), env.env.raw_action_view.dtype["players"].base)
    previous = np.zeros(n, dtype=env.env.raw_action_view.dtype)
    frames, frame_id = env.frames.copy(), env.frame_id.copy()
    last_done = np.zeros(n, bool); finished = np.zeros(n, bool); has_input = np.zeros(n, bool)
    selector = (QEntrySelector(arms, sides, selector_weights, q_mask, safe_exit_mask, conversion_arms,
                               conversion_weights) if selector_weights is not None
                else EntrySelector(arms, sides))
    dealt = np.zeros(n); taken = np.zeros(n); safe = np.zeros(n, np.int64)
    unsafe = np.zeros(n, np.int64); stocks = np.zeros(n, np.int64)
    reply_damage = np.zeros(n); safe_last = np.full(n, -1000, np.int64); elapsed = np.zeros(n, np.int64)
    conversion_damage_taken = np.zeros(n); conversion_stocks = np.zeros(n, np.int64)
    terminal = [None] * n; started = time.monotonic()
    try:
        while not finished.all():
            start = frame_id == 0; active = (frame_id >= 0) & ~last_done & ~finished
            own = np.zeros(n, dtype=inputs.dtype)
            for actor in actors:
                idx, side = actor.idx, actor.side
                chars = env.chars[idx] if side == 0 else env.chars[idx, ::-1]
                choice = actor.act(actor.tokens(frames[idx, side], start[idx], chars, env.stage[idx]),
                                   start[idx], active[idx])
                own[idx] = to_inputs(choice, actor.centers, np.zeros(len(idx), dtype=inputs.dtype))
            chosen = selector.apply(frames, own, active)
            for i, side in enumerate(sides): inputs[i, side] = chosen[i]
            ff = Frame(env.env.current_frame, previous, has_input, start, ~finished)
            rival = faynt.act(ff)
            for j, (lane, port) in enumerate(faynt.seats):
                if not finished[lane]: inputs[lane, port - 1] = rival[j]
            before = frames.copy(); out, done, _ = env.step(inputs); frames = out.copy()
            for i in np.flatnonzero(active):
                elapsed[i] += 1
                side = sides[i]; old, new = before[i, side], frames[i, side]
                dd = max(float(new["opp"]["percent"]) - float(old["opp"]["percent"]), 0.)
                dt = max(float(new["me"]["percent"]) - float(old["me"]["percent"]), 0.)
                gap = abs(float(old["opp"]["pos"][0] - old["me"]["pos"][0]))
                dealt[i] += dd; taken[i] += dt
                if gap <= 18 and dd > 0 and dt == 0 and elapsed[i] - safe_last[i] >= 90:
                    safe[i] += 1; safe_last[i] = elapsed[i]
                    if hasattr(selector, "trigger_safe_exit"): selector.trigger_safe_exit(i)
                if 0 < elapsed[i] - safe_last[i] <= 90: reply_damage[i] += dt
                if dt > 0 and dd == 0: unsafe[i] += 1
                stocks[i] += max(int(old["opp"]["stocks"]) - int(new["opp"]["stocks"]), 0)
                if hasattr(selector, "conversion_window") and selector.conversion_window[i] > 0:
                    conversion_damage_taken[i] += dt
                    conversion_stocks[i] += max(int(old["opp"]["stocks"]) - int(new["opp"]["stocks"]), 0)
            previous["players"][:, :2] = inputs; has_input |= ~finished
            for i in np.flatnonzero(done & ~finished):
                side = sides[i]; f = frames[i, side]
                terminal[i] = {"candidate_stocks": int(f["me"]["stocks"]),
                    "opponent_stocks": int(f["opp"]["stocks"]), "frame": int(frame_id[i])}
                finished[i] = True
            last_done, frame_id = done, env.frame_id.copy()
    finally: env.close()
    rows = []
    for i, arm in enumerate(arms):
        # A genuinely safe close opening is the primary objective.  Stocks are
        # secondary; unanswered hits and damage margin regularize suicidal entry.
        reward = 20.0 * safe[i] - 1.0 * unsafe[i] + .01 * (dealt[i] - taken[i]) + 8.0 * stocks[i]
        ctx = selector.context_sum[i] / max(selector.context_n[i], 1)
        rows.append({"arm": arm, "seed": int(seeds[i]), "stage": int(stages[i]),
            "candidate_side": int(sides[i]), "context_mean": ctx.tolist(),
            "entry_frames": int(selector.context_n[i]), "safe_close_openings": int(safe[i]),
            "unsafe_hits_taken": int(unsafe[i]), "damage_dealt": float(dealt[i]),
            "damage_taken": float(taken[i]), "stocks_taken": int(stocks[i]),
            "post_contact_reply_damage_90f": float(reply_damage[i]),
            "conversion_triggers": int(selector.conversion_triggers[i]) if hasattr(selector,"conversion_triggers") else 0,
            "conversion_context_mean": ((selector.conversion_context_sum[i] / selector.conversion_triggers[i]).tolist()
                if hasattr(selector,"conversion_triggers") and selector.conversion_triggers[i] else [0.,0.,0.,0.]),
            "conversion_stocks_90f": int(conversion_stocks[i]),
            "conversion_counter_damage_90f": float(conversion_damage_taken[i]),
            "return": float(reward), "terminal": terminal[i]})
    return rows, dict(selector.counts), time.monotonic() - started


def fit(rows, ridge=.5):
    weights = {}
    for arm in ARMS:
        part = [r for r in rows if r["arm"] == arm]
        x = np.asarray([r["context_mean"] for r in part]); y = np.asarray([r["return"] for r in part])
        weights[arm] = np.linalg.solve(x.T @ x + ridge * np.eye(len(FEATURES)), x.T @ y).tolist()
    return weights


def main():
    p = argparse.ArgumentParser(); p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--source", type=Path, required=True); p.add_argument("--brute", type=Path, required=True)
    p.add_argument("--own-checkpoint", type=Path, required=True); p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seeds", type=int, default=2); p.add_argument("--max-frame", type=int, default=600)
    p.add_argument("--threads", type=int, default=4); p.add_argument("--seed-base", type=int, default=71261100)
    a = p.parse_args();
    if a.out.exists(): p.error("output exists")
    for q in (a.source / "train", a.brute, a.repo / "ops" / "mac"):
        if str(q) not in sys.path: sys.path.insert(0, str(q))
    os.environ.setdefault("MSL_CORE_LIBRARY", str(a.brute / "build/melee_core/python-release/libmelee_core.so"))
    os.environ.setdefault("MSL_DATA_DIR", str(Path.home() / "melee-data/msl-data")); os.environ["FARM_FAYNT_DEVICE"] = "cpu"
    torch.set_num_threads(a.threads)
    arms=[]; seeds=[]; stages=[]; sides=[]
    for rep in range(a.seeds):
        for side in (0, 1):
            for arm in ARMS:
                arms.append(arm); seeds.append(a.seed_base + rep); stages.append((31,32)[rep%2]); sides.append(side)
    rows, counts, seconds = play_population(a.source, a.own_checkpoint, arms, seeds, stages, sides,
                                             a.max_frame, a.seed_base + 999)
    result = {"schema":"fox_contact_approach_q.v1", "method":"paired fixed-arm episodes + ridge contextual bandit",
        "identity":{"candidate_checkpoint_sha256":sha256(a.own_checkpoint),
                    "opponent":"frozen Faynt-10M-Arena; controller actions never serialized"},
        "features":FEATURES, "arms":ARMS, "weights":fit(rows), "rows":rows,
        "selector_counts":counts, "seconds":seconds,
        "reward":"20*safe_close_opening - unanswered_hit_taken + .01*damage_margin + 8*stocks_taken"}
    a.out.parent.mkdir(parents=True, exist_ok=True); a.out.write_text(json.dumps(result,indent=2,sort_keys=True)+"\n")
    print(json.dumps({"out":str(a.out),"seconds":seconds,"best_mean":max(ARMS,key=lambda arm:np.mean([r['return'] for r in rows if r['arm']==arm]))}),flush=True)

if __name__ == "__main__": main()
