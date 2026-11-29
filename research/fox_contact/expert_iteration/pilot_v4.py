#!/usr/bin/env python3
"""V4: actionable natural roots and compute-matched successive halving."""
from __future__ import annotations
import argparse, hashlib, json, platform, time
from pathlib import Path
import numpy as np
import torch

from pilot import fixed_env, reward, train
from pilot_v3 import NetV3, N_ACTIONS, active, actual_macro, bare_macro, pv
from v3_repertoire import features_v3

LEVELS=((2,3,4),(4,6,2),(8,10,1)) # branches, 12-frame decisions, survivors


def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()


def draw(p,u): return int(np.searchsorted(np.cumsum(p),min(float(u),1-1e-12)))


def open_root(candidate,opponent,spec,source):
    env=fixed_env(spec["seed"],spec["stage"],1200,source);active(env,spec["stage"])
    r0=np.random.default_rng(spec["seed"]+11);r1=np.random.default_rng(spec["seed"]+22)
    for _ in range(spec["step"]):
        slots=env.env.current_frame[0]["slots"][:2]
        p0,_=pv(candidate,features_v3(slots,0,spec["stage"]));p1,_=pv(opponent,features_v3(slots,1,spec["stage"]))
        if actual_macro(env,int(r0.choice(N_ACTIONS,p=p0)),int(r1.choice(N_ACTIONS,p=p1)),spec["stage"]):break
    return env


def branch_return(raw,workspace,root,candidate,opponent,side,stage,first,uniforms,decisions):
    raw.rollback(0,workspace)
    if raw.t>=raw.length:raw.reset_cursor()
    raw.observe()
    for depth in range(decisions):
        slots=raw.current_frame[0]["slots"][:2]
        own=first if depth==0 else int(np.argmax(pv(candidate,features_v3(slots,side,stage))[0]))
        op,_=pv(opponent,features_v3(slots,1-side,stage));other=draw(op,uniforms[depth])
        a,b=(own,other) if side==0 else (other,own);bare_macro(raw,a,b,stage)
        end=raw.current_frame[0]["slots"][:2]
        if int(end[0]["stocks"])<int(root[0]["stocks"]) or int(end[1]["stocks"])<int(root[1]["stocks"]):break
    end=raw.current_frame[0]["slots"][:2]
    return float(reward(root,end,side))


def table(raw,workspace,root,candidate,opponent,side,stage,actions,branches,decisions,seed):
    rng=np.random.default_rng(seed);u=rng.random((branches,decisions));out={}
    for action in actions:
        out[action]=[branch_return(raw,workspace,root,candidate,opponent,side,stage,action,u[b],decisions)
                     for b in range(branches)]
    return out,branches*decisions*12*len(actions)


def halving(raw,workspace,root,candidate,opponent,side,stage,uniform,seed):
    learned,_=pv(candidate,features_v3(root,side,stage));prior=np.ones(N_ACTIONS)/N_ACTIONS if uniform else .75*learned+.25/N_ACTIONS
    alive=list(range(N_ACTIONS));alloc=np.zeros(N_ACTIONS,float);cost=0;levels=[];finalists=None;final_stats=None
    for level,(branches,decisions,keep) in enumerate(LEVELS):
        scores,used=table(raw,workspace,root,candidate,opponent,side,stage,alive,branches,decisions,seed+100*level)
        cost+=used
        means={a:float(np.mean(scores[a])) for a in alive}
        ses={a:float(np.std(scores[a],ddof=1)/np.sqrt(branches)) if branches>1 else 0. for a in alive}
        # Small mixed-prior tie-break; outcome differences dominate.
        tie=np.random.default_rng(seed+777+level).random(N_ACTIONS)
        ranked=sorted(alive,key=lambda a:(means[a]+.02*prior[a],tie[a]),reverse=True)
        tie_pairs=sum(np.isclose(means[a],means[b],atol=1e-12) for i,a in enumerate(alive) for b in alive[i+1:])
        for a in alive:alloc[a]+=branches
        if level==len(LEVELS)-1:finalists=alive.copy();final_stats=(means,ses)
        alive=ranked[:keep];levels.append({"branches":branches,"frames":decisions*12,"means":means,"survivors":alive.copy()})
        levels[-1]["standard_errors"]=ses;levels[-1]["outcome_tie_pairs"]=int(tie_pairs);levels[-1]["tie_order"]=tie.tolist()
    # Ten percent keeps eliminated options represented. The other 90% is split
    # between final actions by return difference relative to pooled uncertainty.
    target=.10*alloc/alloc.sum();means,ses=final_stats
    scale=np.sqrt(sum(ses[a]**2 for a in finalists))+.02
    logits=np.asarray([means[a]/scale for a in finalists]);logits-=logits.max();q=np.exp(np.clip(logits,-30,0));q/=q.sum()
    for a,mass in zip(finalists,q):target[a]+=.90*mass
    return {"selected":alive[0],"target":target.tolist(),"target_basis":"10% allocation floor; 90% finalist return/pooled-SE softmax",
            "finalists":finalists,"levels":levels,"native_steps":cost,"prior":prior.tolist()}


def analyze(candidate,initial,opponent,spec,source,sims_seed,with_search=True):
    env=open_root(initial,opponent,spec,source);raw=env.env
    try:
        root=raw.current_frame[0]["slots"][:2].copy();workspace=raw.checkpoint(0)
        oracle,cost=table(raw,workspace,root,candidate,opponent,spec["side"],spec["stage"],range(N_ACTIONS),8,10,sims_seed+9000)
        means=np.asarray([np.mean(oracle[a]) for a in range(N_ACTIONS)])
        learned,_=pv(candidate,features_v3(root,spec["side"],spec["stage"]))
        base,_=pv(initial,features_v3(root,spec["side"],spec["stage"]))
        row={**spec,"root_gap":abs(float(root[1]["pos_x"])-float(root[0]["pos_x"])),
             "features":features_v3(root,spec["side"],spec["stage"]).tolist(),
             "oracle_means":means.tolist(),"support_range":float(means.max()-means.min()),
             "oracle_action":int(np.argmax(means)),"oracle_value":float(means.max()),
             "uniform_action_value":float(means.mean()),"learned_action":int(np.argmax(learned)),
             "learned_action_value":float(means[int(np.argmax(learned))]),
             "initial_action":int(np.argmax(base)),"initial_action_value":float(means[int(np.argmax(base))]),
             "oracle_native_steps":cost}
        if with_search:
            row["uniform_search"]=halving(raw,workspace,root,candidate,opponent,spec["side"],spec["stage"],True,sims_seed)
            row["guided_search"]=halving(raw,workspace,root,candidate,opponent,spec["side"],spec["stage"],False,sims_seed)
            row["uniform_selected_value"]=float(means[row["uniform_search"]["selected"]])
            row["guided_selected_value"]=float(means[row["guided_search"]["selected"]])
        return row
    finally:env.close()


def specs(start,n):
    strata=((31,0),(31,1),(32,0),(32,1))
    return [{"seed":start+i,"stage":strata[i%4][0],"side":strata[i%4][1],"step":3+(i*7)%36} for i in range(n)]


def main():
    p=argparse.ArgumentParser();p.add_argument("--source",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--initial-snapshot",type=Path,required=True);p.add_argument("--cycles",type=int,default=3)
    p.add_argument("--pool",type=int,default=32);p.add_argument("--take",type=int,default=12)
    p.add_argument("--holdout-pool",type=int,default=48);p.add_argument("--holdout-take",type=int,default=16)
    p.add_argument("--natural-n",type=int,default=32);p.add_argument("--seed-offset",type=int,default=0);a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False);started=time.perf_counter();torch.manual_seed(99001);np.random.seed(99001)
    net=NetV3();net.load_state_dict(torch.load(a.initial_snapshot,weights_only=True));net.eval()
    initial=NetV3();initial.load_state_dict(net.state_dict());initial.eval();opponent=NetV3();opponent.load_state_dict(initial.state_dict());opponent.eval()
    torch.save(initial.state_dict(),a.out/"snapshot_initial.pt");replay=[];cycles=[]
    for cycle in range(a.cycles):
        before=NetV3();before.load_state_dict(net.state_dict());before.eval()
        pool=[analyze(before,initial,opponent,s,a.source,s["seed"]+cycle*10000,True)
              for s in specs(99100+a.seed_offset+cycle*100,a.pool)]
        eligible=[r for r in pool if r["support_range"]>=.05]
        chosen=sorted(eligible,key=lambda r:r["support_range"],reverse=True)[:a.take]
        if not chosen:raise RuntimeError("no actionable development roots")
        new=[(np.asarray(r["features"],np.float32),np.asarray(r["guided_search"]["target"],np.float32),
              float(np.tanh(r["oracle_value"]))) for r in chosen]
        replay+=new;stats=train(net,replay,before,epochs=50);net.eval();path=a.out/f"snapshot_cycle{cycle+1}.pt";torch.save(net.state_dict(),path)
        cycles.append({"cycle":cycle+1,"pool":pool,"selected_seeds":[r["seed"] for r in chosen],
          "selection":{"generated":len(pool),"eligible":len(eligible),"trained":len(chosen),
                       "excluded_below_support":len(pool)-len(eligible),"excluded_by_cap":max(0,len(eligible)-len(chosen))},
          "actionable_rate":len(eligible)/len(pool),"new_examples":len(new),
          "replay_examples":len(replay),"train":stats,"snapshot_sha256":sha(path)})
    # Reserved actionable pool: selection uses only support, never arm result.
    hold_pool=[analyze(net,initial,opponent,s,a.source,s["seed"]+30000,True) for s in specs(99500+a.seed_offset,a.holdout_pool)]
    hold_eligible=[r for r in hold_pool if r["support_range"]>=.05]
    actionable=sorted(hold_eligible,key=lambda r:r["support_range"],reverse=True)[:a.holdout_take]
    # Full natural distribution is unfiltered and omits search to keep external evaluation independent of conditioning.
    natural=[analyze(net,initial,opponent,s,a.source,s["seed"]+40000,False) for s in specs(99600+a.seed_offset,a.natural_n)]
    result={"schema":"fox_contact_expert_iteration_v4.v1","method":"natural roots; 36/72/120f successive halving with shared opponent quantiles",
      "levels":[{"branches":b,"frames":d*12,"keep":k} for b,d,k in LEVELS],
      "search_native_steps":sum(b*d*12*n for (b,d,k),n in zip(LEVELS,(8,4,2))),
      "oracle_native_steps_per_root":8*8*10*12,"actionable_threshold":.05,"cycles":cycles,
      "holdout_pool":hold_pool,"actionable_holdout":actionable,"natural_external":natural,
      "holdout_selection":{"generated":len(hold_pool),"eligible":len(hold_eligible),"evaluated_conditioned":len(actionable),
        "excluded_below_support":len(hold_pool)-len(hold_eligible),"excluded_by_cap":max(0,len(hold_eligible)-len(actionable))},
      "seeds":{"development":[[r["seed"] for r in c["pool"]] for c in cycles],
               "holdout_pool":list(range(99500+a.seed_offset,99500+a.seed_offset+a.holdout_pool)),
               "natural_external":list(range(99600+a.seed_offset,99600+a.seed_offset+a.natural_n))},
      "runtime":{"platform":platform.platform(),"torch":torch.__version__,"wall_seconds":time.perf_counter()-started},
      "limits":["oracle is eight shared-response branches to 120 frames, not game-theoretic value",
                "actionable holdout is support-conditioned; natural_external remains unfiltered"]}
    (a.out/"result.json").write_text(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+"\n")
    print(json.dumps({"wall_seconds":result["runtime"]["wall_seconds"],"actionable":len(actionable),"natural":len(natural)}))
if __name__=="__main__":main()
