#!/usr/bin/env python3
"""E2 v3 pilot: public action/phase state, isolated rival, prior floor."""
from __future__ import annotations
import argparse, hashlib, json, math, platform, time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

from pilot import fixed_env, reward, train
from v3_repertoire import Executor, FEATURE_NAMES, Macro, features_v3

N_ACTIONS = len(Macro)
DECISION_FRAMES = 12
# All eight options have native traces. LEDGE_EXIT was admitted only after the
# natural-hang same-root receipt in v3_ledge_validated/result.json passed.
ACTION_MASK = np.ones(N_ACTIONS, dtype=bool)


class NetV3(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(len(FEATURE_NAMES), 96), nn.Tanh(),
                                  nn.Linear(96, 96), nn.Tanh())
        self.policy = nn.Linear(96, N_ACTIONS)
        self.value = nn.Linear(96, 1)

    def forward(self, x):
        h = self.body(x)
        return self.policy(h), torch.tanh(self.value(h)).squeeze(-1)


def pv(net, x, floor=.10, uniform=False):
    with torch.inference_mode():
        logits, value = net(torch.as_tensor(x)[None])
    if uniform:
        prior = ACTION_MASK.astype(np.float64)/ACTION_MASK.sum()
    else:
        learned = logits.softmax(-1)[0].numpy().astype(np.float64)
        learned[~ACTION_MASK] = 0; learned /= learned.sum()
        prior = (1-floor)*learned + floor*ACTION_MASK/ACTION_MASK.sum()
    return prior/prior.sum(), float(value[0])


def _rows(dtype, slots, a, b, stage):
    ex0, ex1 = Executor(), Executor(); ex0.start(Macro(a)); ex1.start(Macro(b))
    for _ in range(DECISION_FRAMES):
        pair = np.zeros(2, dtype=dtype)
        if not ex0.ready: pair[0] = ex0.step(dtype, slots, 0, stage)
        if not ex1.ready: pair[1] = ex1.step(dtype, slots, 1, stage)
        yield pair


def bare_macro(raw, a, b, stage):
    dtype = raw.raw_action_view.dtype["players"].base
    for pair in _rows(dtype, raw.current_frame[0]["slots"][:2], a, b, stage):
        if raw.t >= raw.length: raw.reset_cursor()
        raw.raw_action_view[raw.t]["players"][0, :2] = pair
        raw.step()


def actual_macro(env, a, b, stage):
    dtype = env.env.raw_action_view.dtype["players"].base
    done = False
    for pair in _rows(dtype, env.env.current_frame[0]["slots"][:2], a, b, stage):
        _, d, _ = env.step(pair[None]); done = bool(d[0])
        if done: break
    return done


class SearchV3:
    def __init__(self, env, stage, sims=8, depth=2, c=1.4, floor=.10):
        self.env, self.raw, self.stage = env, env.env, stage
        self.sims, self.depth, self.c, self.floor = sims, depth, c, floor
        self.workspace = self.raw.checkpoint(0)

    def restore(self):
        self.raw.rollback(0, self.workspace)
        if self.raw.t >= self.raw.length: self.raw.reset_cursor()
        self.raw.observe()

    def run(self, candidate, opponent, side, uniform, seed):
        self.raw.checkpoint(0, out=self.workspace)
        root = self.raw.current_frame[0]["slots"][:2].copy()
        prior, _ = pv(candidate, features_v3(root, side, self.stage), self.floor, uniform)
        n, w = np.zeros(N_ACTIONS, np.int32), np.zeros(N_ACTIONS, float)
        rng = np.random.default_rng(seed)
        for _ in range(self.sims):
            total = max(int(n.sum()), 1); q = np.divide(w, np.maximum(n, 1))
            chosen = int(np.argmax(q + self.c*prior*math.sqrt(total)/(1+n)))
            self.restore()
            for depth in range(self.depth):
                slots = self.raw.current_frame[0]["slots"][:2]
                own = chosen if depth == 0 else int(np.argmax(pv(
                    candidate, features_v3(slots, side, self.stage), self.floor)[0]))
                opp_p, _ = pv(opponent, features_v3(slots, 1-side, self.stage), self.floor)
                other = int(rng.choice(N_ACTIONS, p=opp_p))
                a, b = (own, other) if side == 0 else (other, own)
                bare_macro(self.raw, a, b, self.stage)
            end = self.raw.current_frame[0]["slots"][:2]
            _, leaf = pv(candidate, features_v3(end, side, self.stage), self.floor)
            n[chosen] += 1; w[chosen] += reward(root, end, side) + .5*leaf
        self.restore()
        return n, {"expansions": self.sims,
                   "native_steps": self.sims*self.depth*DECISION_FRAMES}


def active(env, stage):
    while env.frame_id[0] < 0: actual_macro(env, Macro.NOOP, Macro.NOOP, stage)


def episode(candidate, opponent, seed, stage, source, sims, collect=False,
            policy_only=False, side=0, max_frame=720):
    env = fixed_env(seed, stage, max_frame, source); search = SearchV3(env, stage, sims)
    rng0, rng1 = np.random.default_rng(seed+101), np.random.default_rng(seed+202)
    records, initial, terminal = [], None, "game"
    budget = {"expansions": 0, "native_steps": 0}
    try:
        active(env, stage)
        for decision in range(max_frame//DECISION_FRAMES):
            slots = env.env.current_frame[0]["slots"][:2].copy()
            if initial is None: initial = slots.copy()
            if policy_only:
                visits, _ = pv(candidate, features_v3(slots, side, stage))
            else:
                visits, used = search.run(candidate, opponent, side, False,
                                           seed*1000+decision)
                budget = {k: budget[k]+used[k] for k in budget}
            target = visits/visits.sum()
            if collect: records.append((features_v3(slots, side, stage), target, 1))
            opp_p, _ = pv(opponent, features_v3(slots, 1-side, stage))
            own = int(rng0.choice(N_ACTIONS, p=target))
            other = int(rng1.choice(N_ACTIONS, p=opp_p))
            a, b = (own, other) if side == 0 else (other, own)
            done = actual_macro(env, a, b, stage)
            end = env.env.current_frame[0]["slots"][:2]
            if (int(end[0]["stocks"]) < int(initial[0]["stocks"]) or
                    int(end[1]["stocks"]) < int(initial[1]["stocks"])):
                terminal = "stock"; break
            if done: break
        end = env.env.current_frame[0]["slots"][:2].copy()
        z = float(np.tanh(2*reward(initial, end, side)))
        return [(x, p, z) for x, p, _ in records], {
            "seed": seed, "side": side, "terminal": terminal, "value": z,
            "stocks": [int(end[0]["stocks"]), int(end[1]["stocks"])], **budget}
    finally: env.close()


def _seek_close(env, target=28, max_steps=180):
    """Deterministic, policy-independent approach used only to select roots."""
    dtype=env.env.raw_action_view.dtype["players"].base
    for _ in range(max_steps):
        slots=env.env.current_frame[0]["slots"][:2]
        if abs(float(slots[1]["pos_x"])-float(slots[0]["pos_x"])) <= target: break
        pair=np.zeros((1,2),dtype=dtype)
        pair[0,0]["main_x"]=80 if float(slots[1]["pos_x"])>=float(slots[0]["pos_x"]) else -80
        pair[0,1]["main_x"]=80 if float(slots[0]["pos_x"])>=float(slots[1]["pos_x"]) else -80
        _,done,_=env.step(pair)
        if bool(done[0]): break


def target_quality(candidate, opponent, seed, stage, source, sims, side, seek_close=False):
    """Back both priors from an identical root with a common 120-frame rollout."""
    env = fixed_env(seed, stage, 360, source); raw = env.env
    try:
        active(env, stage)
        if seek_close: _seek_close(env)
        root = raw.current_frame[0]["slots"][:2].copy()
        outer = raw.checkpoint(0); rows = {}
        for mode in ("uniform", "guided"):
            raw.rollback(0, outer)
            if raw.t >= raw.length: raw.reset_cursor()
            raw.observe()
            search = SearchV3(env, stage, sims)
            visits, used = search.run(candidate, opponent, side, mode == "uniform", seed+99)
            # Reproducible sampling avoids the action-0 artefact when uniform
            # PUCT allocates exactly equal visits to every option.
            choice_rng = np.random.default_rng(seed+404)
            chosen = int(choice_rng.choice(N_ACTIONS, p=visits/visits.sum()))
            opp_rng = np.random.default_rng(seed+303)
            for depth in range(10):
                slots = raw.current_frame[0]["slots"][:2]
                own = chosen if depth == 0 else int(np.argmax(pv(
                    candidate, features_v3(slots, side, stage))[0]))
                opp_p, _ = pv(opponent, features_v3(slots, 1-side, stage))
                other = int(opp_rng.choice(N_ACTIONS, p=opp_p))
                a, b = (own, other) if side == 0 else (other, own)
                bare_macro(raw, a, b, stage)
            end = raw.current_frame[0]["slots"][:2]
            rows[mode] = {"action": chosen, "value": reward(root, end, side),
                          "visits": visits.tolist(), **used,
                          "backed_native_steps": used["native_steps"]+120}
        return {"seed": seed, "side": side, "stage": stage,
                "root_gap":abs(float(root[1]["pos_x"])-float(root[0]["pos_x"])), **rows,
                "guided_minus_uniform": rows["guided"]["value"]-rows["uniform"]["value"]}
    finally: env.close()


def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(); p.add_argument("--source", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True); p.add_argument("--sims", type=int, default=8)
    p.add_argument("--cycles", type=int, default=2); p.add_argument("--dev-n",type=int,default=4)
    p.add_argument("--quality-n",type=int,default=4); p.add_argument("--final-n",type=int,default=6)
    p.add_argument("--seed-base",type=int,default=96000); a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=False); started = time.perf_counter()
    torch.manual_seed(96001); np.random.seed(96001)
    net = NetV3(); initial = NetV3(); initial.load_state_dict(net.state_dict()); initial.eval()
    opponent = NetV3(); opponent.load_state_dict(initial.state_dict()); opponent.eval()
    init_path = a.out/"snapshot_initial.pt"; torch.save(initial.state_dict(), init_path)
    replay, cycles = [], []
    for cycle in range(a.cycles):
        before = NetV3(); before.load_state_dict(net.state_dict()); before.eval()
        generated, games = [], []
        dev_seeds=list(range(a.seed_base+100+cycle*50,a.seed_base+100+cycle*50+a.dev_n))
        for i, seed in enumerate(dev_seeds):
            rows, game = episode(before, opponent, seed, (31,32)[i%2], a.source,
                                 a.sims, collect=True, side=i%2)
            generated += rows; games.append(game)
        replay += generated; stats = train(net, replay, before, epochs=40); net.eval()
        path = a.out/f"snapshot_cycle{cycle+1}.pt"; torch.save(net.state_dict(), path)
        quality_seeds=list(range(a.seed_base+400+cycle*50,
                                 a.seed_base+400+cycle*50+a.quality_n))
        quality = [target_quality(net, opponent, seed, (31,32)[i%2], a.source,
                                  a.sims, i%2)
                   for i, seed in enumerate(quality_seeds)]
        cycles.append({"cycle": cycle+1, "new_examples": len(generated),
                       "replay_examples": len(replay), "development": games,
                       "development_seeds":dev_seeds,"quality_seeds":quality_seeds,
                       "target_quality": quality, "train": stats,
                       "snapshot_sha256": sha(path)})
    final = []
    final_quality_seeds=list(range(a.seed_base+800,a.seed_base+800+a.final_n))
    final_quality=[target_quality(net,opponent,seed,(31,32)[i%2],a.source,a.sims,i%2)
                   for i,seed in enumerate(final_quality_seeds)]
    final_direct_seeds=list(range(a.seed_base+900,a.seed_base+900+a.final_n))
    for i, seed in enumerate(final_direct_seeds):
        for label, model in (("initial", initial), ("learned", net)):
            _, game = episode(model, opponent, seed, (31,32)[i%2], a.source,
                              a.sims, policy_only=True, side=i%2)
            game["model"] = label; final.append(game)
    result = {"schema":"fox_contact_expert_iteration_v3_pilot.v1",
      "method":"candidate-only depth-2 root PUCT; 10% uniform prior floor; public action/phase ABI",
      "feature_names":list(FEATURE_NAMES), "macros":[m.name for m in Macro],
      "masked_macros":[],
      "budget":{"sims":a.sims,"depth":2,"decision_frames":12,
                "native_steps_per_search":a.sims*24},
      "seeds":{"development_by_cycle":[c["development_seeds"] for c in cycles],
               "quality_by_cycle":[c["quality_seeds"] for c in cycles],
               "final_quality":final_quality_seeds,"final_direct":final_direct_seeds},
      "cycles":cycles,"final_quality":final_quality,"final_direct":final,"initial_sha256":sha(init_path),
      "runtime":{"platform":platform.platform(),"torch":torch.__version__,
                 "wall_seconds":time.perf_counter()-started},
      "limits":["target quality is a common-root 120-frame backed return, not a game outcome",
                "first-stock or 720-frame training/direct episodes", "no teacher weights or actions"]}
    (a.out/"result.json").write_text(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+"\n")
    print(json.dumps({"wall_seconds":result["runtime"]["wall_seconds"],
                      "examples":len(replay)},sort_keys=True))


if __name__ == "__main__": main()
