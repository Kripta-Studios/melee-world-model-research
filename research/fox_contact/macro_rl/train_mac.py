#!/usr/bin/env python3
"""Local Mac CEM over complete Duelist macros against real Faynt farm brains."""
from __future__ import annotations
import argparse, json, os, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
if str(REPO) not in sys.path: sys.path.insert(0, str(REPO))

from research.fox_contact.macro_rl.macro_policy import BOUNDS, MacroParams, LearnedMacroPolicy


def install_macro_brain(populations):
    from farm import run as farm_run
    from farm.common import Brain

    class MacroBrain(Brain):
        def __init__(self, spec, seats, seed=0, check=False, graph=True):
            super().__init__(seats, check)
            key = spec.partition(":")[2]
            self.params = populations[key]
            self.policies, self.prev, self.metrics = {}, {}, {}

        def reader(self, port): return lambda gs: gs

        def decide(self, states, frame):
            for i, (lane, port) in enumerate(self.seats):
                if lane not in states: continue
                idx = lane % len(self.params); gs = states[lane]
                if frame.fresh[lane] or i not in self.policies:
                    if self.params[idx] is None:
                        from research.fox_contact.duelist.policy import DuelistPolicy
                        policy = DuelistPolicy(port, 3 - port, style="frozen_v1")
                    else:
                        policy = LearnedMacroPolicy(port, 3 - port, MacroParams.from_vector(self.params[idx]))
                    policy.setup(self.controllers[i]); self.policies[i] = policy
                    self.prev[i] = None
                    self.metrics[i] = {"candidate": idx, "damage_dealt": 0., "damage_taken": 0.,
                                       "stocks_taken": 0, "stocks_lost": 0, "frames": 0}
                me, opp = gs.players[port], gs.players[3 - port]
                old = self.prev[i]; m = self.metrics[i]
                if old is not None:
                    m["damage_dealt"] += max(float(opp.percent) - old[1], 0.)
                    m["damage_taken"] += max(float(me.percent) - old[0], 0.)
                    m["stocks_taken"] += max(old[3] - int(opp.stock), 0)
                    m["stocks_lost"] += max(old[2] - int(me.stock), 0)
                self.prev[i] = (float(me.percent), float(opp.percent), int(me.stock), int(opp.stock))
                m["frames"] += 1; self.policies[i].step(gs)

        def report(self):
            out = []
            for i, m in sorted(self.metrics.items()):
                row = dict(m); row["seat"] = list(self.seats[i]); row["telemetry"] = self.policies[i].telemetry()
                out.append(row)
            return {"macro_metrics": out}

    old_brain = farm_run.brain
    def brain(kind, spec, seats, seed, check, graph):
        return MacroBrain(spec, seats, seed, check, graph) if kind == "macro" else old_brain(kind, spec, seats, seed, check, graph)
    farm_run.KINDS = tuple(dict.fromkeys((*farm_run.KINDS, "macro")))
    farm_run.brain = brain
    return farm_run


def evaluate(farm_run, populations, key, vectors, opponent, seed, episodes, stages):
    populations[key] = [None if v is None else list(map(float, v)) for v in vectors]
    pop = len(vectors); games = pop * episodes
    a = farm_run.Player.parse(f"macro:{key}/FOX")
    b = farm_run.Player.parse(f"faynt:{opponent},temperature=1/FOX")
    rows, frames, reports = farm_run.play(a, b, games, lanes=games, seed=seed,
                                           quiet=True, graph=True, stages=stages)
    report = reports[f"macro:{key}"]["macro_metrics"]
    by = []
    for i in range(pop):
        part = [r for r in report if r["candidate"] == i]
        totals = {k: float(sum(r[k] for r in part)) for k in
                  ("damage_dealt", "damage_taken", "stocks_taken", "stocks_lost")}
        totals["objective"] = (totals["damage_dealt"] + 140 * totals["stocks_taken"]
                               - .25 * totals["damage_taken"] - 45 * totals["stocks_lost"])
        totals["games"] = len(part); by.append(totals)
    return {"opponent": opponent, "seed": seed, "stages": stages, "vectors": populations[key],
            "metrics": by, "games": rows, "simulated_frames": frames}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--population", type=int, default=6); ap.add_argument("--generations", type=int, default=2)
    ap.add_argument("--episodes", type=int, default=2); ap.add_argument("--seed", type=int, default=772900)
    ap.add_argument("--train-opponent", default="10M-Base")
    ap.add_argument("--eval-opponents", default="10M-Base,10M-Arena")
    a = ap.parse_args(); a.out.mkdir(parents=True, exist_ok=False)
    populations = {}; farm_run = install_macro_brain(populations)
    rng = np.random.default_rng(a.seed)
    mean = np.asarray(MacroParams().vector(), float)
    sigma = np.asarray([4, 18, 3, 5, 8, 5, 3], float)
    lo, hi = np.asarray([b[0] for b in BOUNDS]), np.asarray([b[1] for b in BOUNDS])
    trace = []; started = time.time()
    for generation in range(a.generations):
        pop = np.clip(rng.normal(mean, sigma, (a.population, len(mean))), lo, hi); pop[0] = mean
        ev = evaluate(farm_run, populations, f"train{generation}", pop, a.train_opponent,
                      a.seed + generation * 1000, a.episodes, ["BATTLEFIELD", "FINAL_DESTINATION"])
        scores = np.asarray([m["objective"] for m in ev["metrics"]]); elite = scores.argsort()[-2:]
        mean = pop[elite].mean(0); sigma = np.maximum(pop[elite].std(0), np.asarray([.5, 2, .5, .5, 1, .5, .5]))
        ev["elite"] = elite.tolist(); ev["scores"] = scores.tolist(); trace.append(ev)
        print("generation", generation, "scores", scores.tolist(), "elite", elite.tolist(), flush=True)
    learned = np.clip(mean, lo, hi); baseline = np.asarray(MacroParams().vector(), float)
    final = {}
    for j, opponent in enumerate(x.strip() for x in a.eval_opponents.split(",") if x.strip()):
        final[opponent] = evaluate(farm_run, populations, f"eval{j}", [None, learned], opponent,
                                   a.seed + 10000 + j * 1000, 4,
                                   ["BATTLEFIELD", "FINAL_DESTINATION"])
    result = {"schema": "fox_contact_macro_cem.v1", "seed": a.seed,
              "config": {"population": a.population, "generations": a.generations,
                         "episodes_per_member": a.episodes,
                         "objective": "damage_dealt + 140*stocks_taken - .25*damage_taken - 45*stocks_lost",
                         "train_opponent": a.train_opponent, "eval_opponents": a.eval_opponents.split(",")},
              "baseline": baseline.tolist(), "learned": learned.tolist(), "trace": trace, "final": final,
              "wall_seconds": time.time() - started,
              "limits": ["local simulator only", "evaluation opponents are declared in config",
                         "macro scheduler learned; macro implementations frozen from Duelist"]}
    (a.out / "result.json").write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
    (a.out / "learned_params.json").write_text(json.dumps({"params": MacroParams.from_vector(learned).__dict__}, indent=2) + "\n")
    print(json.dumps({"learned": learned.tolist(), "final": {k: v["metrics"] for k, v in final.items()}}, sort_keys=True))


if __name__ == "__main__": main()
