#!/usr/bin/env python3
"""Incumbent-preserving Base→Arena curriculum over contextual full macros."""
from __future__ import annotations
import argparse, json, os, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
from research.fox_contact.macro_curriculum.policy import ContextMacroPolicy, N_FEATURES, TACTICS, prior_weights

STAGES = ("BATTLEFIELD", "FINAL_DESTINATION")


class CandidateBrain:
    def __init__(self, seats, lane_candidate, population):
        from farm.common import Brain
        class Impl(Brain):
            def reader(s, port): return lambda gs: gs
            def decide(s, states, frame):
                for i, (lane, port) in enumerate(s.seats):
                    if lane not in states: continue
                    if frame.fresh[lane] or i not in s.policies:
                        p = ContextMacroPolicy(port, 3-port, population[lane_candidate[lane]])
                        p.setup(s.controllers[i]); s.policies[i] = p; s.prev[i] = None
                        s.metrics[i] = dict(candidate=lane_candidate[lane], lane=lane, damage_dealt=0.,
                                            damage_taken=0., stocks_taken=0, stocks_lost=0, frames=0)
                    gs=states[lane]; me,op=gs.players[port],gs.players[3-port]; old=s.prev[i]; m=s.metrics[i]
                    if old is not None:
                        m["damage_dealt"] += max(float(op.percent)-old[1],0.)
                        m["damage_taken"] += max(float(me.percent)-old[0],0.)
                        m["stocks_taken"] += max(old[3]-int(op.stock),0)
                        m["stocks_lost"] += max(old[2]-int(me.stock),0)
                    s.prev[i]=(float(me.percent),float(op.percent),int(me.stock),int(op.stock)); m["frames"]+=1
                    s.policies[i].step(gs)
        self.impl = Impl(seats, False); self.impl.policies={}; self.impl.prev={}; self.impl.metrics={}
    def act(self, frame): return self.impl.act(frame)
    @property
    def seats(self): return self.impl.seats
    def report(self): return list(self.impl.metrics.values())


def play_population(population, opponent, roots, seed):
    import melee, melee_sim as msl
    from farm.common import Frame
    from farm.faynt import FayntBrain
    from farm.run import DATA, RING, TIMER
    from melee_llm.sim.state import SIM_STAGE
    p, r = len(population), len(roots); lanes=p*r
    lane_candidate=np.repeat(np.arange(p),r); lane_root=np.tile(np.arange(r),p)
    ports=np.asarray([roots[j][2] for j in lane_root])
    env=msl.EnvBatch(batch_size=lanes,length=RING,action_format="raw",data_dir=str(DATA))
    configs=[]
    for lane in range(lanes):
        root_seed,stage_name,_=roots[lane_root[lane]]
        configs.append(msl.MatchConfig(stage=SIM_STAGE[melee.Stage[stage_name]],seed=root_seed,max_frame=TIMER,
            players=tuple(msl.PlayerConfig(melee.Character.FOX.value,controller_port=i) for i in (0,1))))
    env.configure_matches(configs,env_ids=np.arange(lanes)); env.reset_all()
    cand=CandidateBrain([(i,int(ports[i])) for i in range(lanes)],lane_candidate,population)
    faynt=FayntBrain(f"faynt:{opponent},temperature=1",[(i,3-int(ports[i])) for i in range(lanes)],seed=seed,
                     check=False,graph=True)
    active=np.ones(lanes,bool); fresh=np.ones(lanes,bool); has=np.zeros(lanes,bool)
    inputs=np.zeros(lanes,dtype=env.raw_action_view.dtype); results=[]; frames=0
    try:
        while active.any():
            if env.t>=env.length: env.reset_cursor()
            obs=env.current_frame; frame=Frame(obs,inputs,has,fresh,active,None); raw=env.raw_action_view[env.t]
            for seats,rows in ((cand.seats,cand.act(frame)),(faynt.seats,faynt.act(frame))):
                for (lane,port),row in zip(seats,rows):
                    if active[lane]: raw[lane]["players"][port-1]=row
            t=env.t; env.step(active.astype(np.uint8)); frames+=int(active.sum()); np.copyto(inputs,raw,where=active)
            has|=active; fresh[:]=False; done=active & env.terminal_view[t]["done"].astype(bool)
            if done.any():
                obs=env.current_frame
                for lane in np.flatnonzero(done):
                    slots={int(s["source_player"]):s for s in obs[lane]["slots"] if s["source_player"]<2}
                    mine=int(ports[lane])-1; theirs=1-mine; sa,sb=int(slots[mine]["stocks"]),int(slots[theirs]["stocks"])
                    pa,pb=float(slots[mine]["percent"]),float(slots[theirs]["percent"])
                    lead=(sa-sb) or (pb-pa)
                    root_seed,stage_name,_=roots[lane_root[lane]]
                    results.append(dict(candidate=int(lane_candidate[lane]),root=int(lane_root[lane]),seed=root_seed,
                        stage=stage_name,port=int(ports[lane]),score=.5 if lead==0 else float(lead>0),
                        stocks_candidate=sa,stocks_opponent=sb,stock_margin=sa-sb,
                        timeout=bool(env.terminal_view[t][lane]["max_frame_reached"]),frames=int(obs[lane]["frame_id"])+123))
                    active[lane]=False
    finally: env.close()
    metrics=cand.report(); summary=[]
    for i in range(p):
        m=[x for x in metrics if x["candidate"]==i]; g=[x for x in results if x["candidate"]==i]
        s={k:float(sum(x[k] for x in m)) for k in ("damage_dealt","damage_taken","stocks_taken","stocks_lost")}
        s.update(wins=sum(x["score"]==1 for x in g),draws=sum(x["score"]==.5 for x in g),
                 losses=sum(x["score"]==0 for x in g),timeouts=sum(x["timeout"] for x in g),games=len(g))
        s["selection_key"]=[s["wins"],s["stocks_taken"],s["damage_dealt"]-.25*s["damage_taken"]]
        summary.append(s)
    return dict(opponent=opponent,roots=[dict(seed=x[0],stage=x[1],port=x[2]) for x in roots],summary=summary,
                games=results,simulated_frames=frames)


def roots(base,n): return [(base+i,STAGES[i%2],1+i%2) for i in range(n)]


def mutate(incumbent,rng,population,sigma):
    out=[incumbent.copy()]
    # Explicit complete-tactic candidates requested by the curriculum.
    laser=incumbent.copy(); laser[TACTICS.index("laser"),[1,9]] += (2.5,2.0); out.append(laser)
    punish=incumbent.copy(); punish[TACTICS.index("usmash"),[2,5]] += (1.5,3.0); punish[TACTICS.index("grab"),6]+=3
    out.append(punish)
    while len(out)<population: out.append(incumbent+rng.normal(0,sigma,incumbent.shape))
    return out


def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--out",type=Path,required=True); ap.add_argument("--population",type=int,default=8)
    ap.add_argument("--generations",type=int,default=3); ap.add_argument("--dev-roots",type=int,default=4)
    ap.add_argument("--holdout-roots",type=int,default=8); ap.add_argument("--seed",type=int,default=880100)
    a=ap.parse_args(); a.out.mkdir(parents=True,exist_ok=False); rng=np.random.default_rng(a.seed)
    incumbent=prior_weights(); trace=[]; started=time.time()
    curriculum=(("10M-Base",roots(881000,a.dev_roots)),("10M-Arena",roots(882000,a.dev_roots)))
    for phase,(opponent,dev) in enumerate(curriculum):
        for gen in range(a.generations):
            pop=mutate(incumbent,rng,a.population,.55/(1+gen*.25)); ev=play_population(pop,opponent,dev,a.seed+phase*100+gen)
            keys=[tuple(x["selection_key"]) for x in ev["summary"]]; best=max(range(len(keys)),key=keys.__getitem__)
            accepted=keys[best]>keys[0]
            if accepted: incumbent=pop[best].copy()
            trace.append(dict(phase=opponent,generation=gen,best=best,accepted=accepted,keys=[list(k) for k in keys],evaluation=ev))
            print(opponent,gen,"best",best,"accepted",accepted,"keys",keys,flush=True)
    holdouts={}
    for j,(opponent,base) in enumerate((("10M-Base",891000),("10M-Arena",892000))):
        holdouts[opponent]=play_population([prior_weights(),incumbent],opponent,roots(base,a.holdout_roots),a.seed+900+j)
    result=dict(schema="fox_contact_macro_curriculum.v1",config=dict(population=a.population,generations=a.generations,
        dev_roots=a.dev_roots,holdout_roots=a.holdout_roots,seed=a.seed,
        selection="lexicographic wins, stocks taken, damage dealt - .25 damage taken",
        dev_seeds={x[0]:[r[0] for r in x[1]] for x in curriculum},holdout_seeds={k:[r["seed"] for r in v["roots"]] for k,v in holdouts.items()}),
        incumbent_weights=incumbent.tolist(),trace=trace,holdouts=holdouts,wall_seconds=time.time()-started)
    (a.out/"result.json").write_text(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+"\n")
    np.savez(a.out/"champion.npz",weights=incumbent,tactics=np.asarray(TACTICS))
    print(json.dumps({k:v["summary"] for k,v in holdouts.items()},sort_keys=True),flush=True)

if __name__=="__main__": main()
