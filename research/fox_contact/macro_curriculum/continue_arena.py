#!/usr/bin/env python3
"""Continue on development roots only, then open one new holdout cohort."""
import argparse, json
from pathlib import Path
import numpy as np
from research.fox_contact.macro_curriculum.policy import TACTICS, prior_weights
from research.fox_contact.macro_curriculum.train import play_population, roots


def population(inc, rng, n, sigma):
    prior=prior_weights(); out=[inc.copy(), .75*inc+.25*prior, .5*inc+.5*prior]
    laser=inc.copy(); laser[TACTICS.index("laser"),[1,9]]+=(1.5,1.5); out.append(laser)
    punish=inc.copy(); punish[TACTICS.index("usmash"),[2,5]]+=(1.,2.); punish[TACTICS.index("grab"),6]+=2; out.append(punish)
    while len(out)<n: out.append(inc+rng.normal(0,sigma,inc.shape))
    return out


def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--previous",type=Path,required=True); ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--population",type=int,default=10); ap.add_argument("--generations",type=int,default=4)
    ap.add_argument("--dev-roots",type=int,default=8); ap.add_argument("--holdout-roots",type=int,default=12)
    ap.add_argument("--seed",type=int,default=880200); a=ap.parse_args(); a.out.mkdir(parents=True,exist_ok=False)
    old=json.loads(a.previous.read_text()); inc=np.asarray(old["incumbent_weights"],float); rng=np.random.default_rng(a.seed); trace=[]
    dev=roots(882000,a.dev_roots)
    for gen in range(a.generations):
        pop=population(inc,rng,a.population,.35/(1+gen*.2)); ev=play_population(pop,"10M-Arena",dev,a.seed+gen)
        keys=[tuple(x["selection_key"]) for x in ev["summary"]]; best=max(range(len(keys)),key=keys.__getitem__)
        accepted=keys[best]>keys[0]
        if accepted: inc=pop[best].copy()
        trace.append(dict(generation=gen,best=best,accepted=accepted,keys=[list(k) for k in keys],evaluation=ev))
        print("arena_continue",gen,best,accepted,keys,flush=True)
    holdouts={
      "10M-Base":play_population([prior_weights(),inc],"10M-Base",roots(893000,a.holdout_roots),a.seed+900),
      "10M-Arena":play_population([prior_weights(),inc],"10M-Arena",roots(894000,a.holdout_roots),a.seed+901)}
    result=dict(schema="fox_contact_macro_curriculum_continuation.v1",previous=str(a.previous),seed=a.seed,
                incumbent_weights=inc.tolist(),trace=trace,holdouts=holdouts,
                consumed_holdout_seeds={k:[r["seed"] for r in v["roots"]] for k,v in holdouts.items()})
    (a.out/"result.json").write_text(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+"\n")
    np.savez(a.out/"champion.npz",weights=inc,tactics=np.asarray(TACTICS))
    print(json.dumps({k:v["summary"] for k,v in holdouts.items()},sort_keys=True),flush=True)

if __name__=="__main__": main()
