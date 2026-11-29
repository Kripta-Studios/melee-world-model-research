#!/usr/bin/env python3
"""Equal-compute own-opponent population versus single-copy training pilot."""
from __future__ import annotations
import argparse,hashlib,json,os,sys,time
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from research.fox_contact.macro_curriculum.policy import ContextMacroPolicy,prior_weights
from research.fox_contact.macro_curriculum.train import mutate

OPPONENTS=("duelist","learned_ledge","contested_ledge","frontier")
STRATA=(("BATTLEFIELD",1),("BATTLEFIELD",2),("FINAL_DESTINATION",1),("FINAL_DESTINATION",2))


def policy(name,port,champion,frontier):
    if name=="duelist":
        from research.fox_contact.duelist.policy import DuelistPolicy
        return DuelistPolicy(port,3-port,style="population_duelist")
    if name=="learned_ledge":
        from research.fox_contact.macro_curriculum.ledge_policy import LedgeContextPolicy
        return LedgeContextPolicy(port,3-port,champion,style="population_learned_ledge")
    if name=="contested_ledge":
        from research.fox_contact.macro_curriculum.ledge_policy import ContestedLedgePolicy
        return ContestedLedgePolicy(port,3-port,champion,style="population_contested_ledge")
    return ContextMacroPolicy(port,3-port,frontier,style="population_frontier")


class OwnBrain:
    def __init__(self,seats,factory,track=False):
        from farm.common import Brain
        outer=self
        class Impl(Brain):
            def reader(s,port):return lambda gs:gs
            def decide(s,states,frame):
                for i,(lane,port) in enumerate(s.seats):
                    if lane not in states:continue
                    if frame.fresh[lane] or i not in s.policies:
                        p=outer.factory(lane,port);p.setup(s.controllers[i]);s.policies[i]=p;s.prev[i]=None
                        if outer.track:s.metrics[i]={"lane":lane,"damage_dealt":0.,"damage_taken":0.,"stocks_taken":0,"stocks_lost":0,"frames":0}
                    gs=states[lane]
                    if outer.track:
                        me,op=gs.players[port],gs.players[3-port];old=s.prev[i];m=s.metrics[i]
                        if old is not None:
                            m["damage_dealt"]+=max(float(op.percent)-old[1],0);m["damage_taken"]+=max(float(me.percent)-old[0],0)
                            m["stocks_taken"]+=max(old[3]-int(op.stock),0);m["stocks_lost"]+=max(old[2]-int(me.stock),0)
                        s.prev[i]=(float(me.percent),float(op.percent),int(me.stock),int(op.stock));m["frames"]+=1
                    s.policies[i].step(gs)
        self.factory,self.track=factory,track;self.impl=Impl(seats,False);self.impl.policies={};self.impl.prev={};self.impl.metrics={}
    def act(self,frame):return self.impl.act(frame)
    @property
    def seats(self):return self.impl.seats
    def report(self):return list(self.impl.metrics.values())


def play_own(candidates,roots,opponent_names,champion,frontier):
    import melee,melee_sim as msl
    from farm.common import Frame
    from farm.run import DATA,RING,TIMER
    from melee_llm.sim.state import SIM_STAGE
    p,r=len(candidates),len(roots);lanes=p*r;lc=np.repeat(np.arange(p),r);lr=np.tile(np.arange(r),p)
    ports=np.asarray([roots[j][2] for j in lr]);env=msl.EnvBatch(batch_size=lanes,length=RING,action_format="raw",data_dir=str(DATA))
    cfg=[]
    for lane in range(lanes):
        seed,stage,_=roots[lr[lane]];cfg.append(msl.MatchConfig(stage=SIM_STAGE[melee.Stage[stage]],seed=seed,max_frame=TIMER,
          players=tuple(msl.PlayerConfig(melee.Character.FOX.value,controller_port=i) for i in (0,1))))
    env.configure_matches(cfg,env_ids=np.arange(lanes));env.reset_all()
    cand=OwnBrain([(i,int(ports[i])) for i in range(lanes)],lambda lane,port:policy("learned_ledge",port,candidates[lc[lane]],frontier),True)
    opp=OwnBrain([(i,3-int(ports[i])) for i in range(lanes)],lambda lane,port:policy(opponent_names[lr[lane]],port,champion,frontier),False)
    active=np.ones(lanes,bool);fresh=np.ones(lanes,bool);has=np.zeros(lanes,bool);inputs=np.zeros(lanes,dtype=env.raw_action_view.dtype);games=[];frames=0
    try:
        while active.any():
            if env.t>=env.length:env.reset_cursor()
            obs=env.current_frame;frame=Frame(obs,inputs,has,fresh,active,None);raw=env.raw_action_view[env.t]
            for seats,rows in ((cand.seats,cand.act(frame)),(opp.seats,opp.act(frame))):
                for (lane,port),row in zip(seats,rows):
                    if active[lane]:raw[lane]["players"][port-1]=row
            t=env.t;env.step(active.astype(np.uint8));frames+=int(active.sum());np.copyto(inputs,raw,where=active);has|=active;fresh[:]=False
            done=active&env.terminal_view[t]["done"].astype(bool)
            if done.any():
                obs=env.current_frame
                for lane in np.flatnonzero(done):
                    slots={int(s["source_player"]):s for s in obs[lane]["slots"] if s["source_player"]<2};mine=int(ports[lane])-1;other=1-mine
                    sa,sb=int(slots[mine]["stocks"]),int(slots[other]["stocks"]);pa,pb=float(slots[mine]["percent"]),float(slots[other]["percent"])
                    games.append({"candidate":int(lc[lane]),"root":int(lr[lane]),"seed":roots[lr[lane]][0],"stage":roots[lr[lane]][1],
                      "port":int(ports[lane]),"opponent":opponent_names[lr[lane]],"stocks_candidate":sa,"stocks_opponent":sb,
                      "stock_margin":sa-sb,"ko_win":bool(sb==0 and sa>0),"ko_loss":bool(sa==0 and sb>0),
                      "timeout":bool(env.terminal_view[t][lane]["max_frame_reached"]),"frames":int(obs[lane]["frame_id"])+123,
                      "percent_candidate":pa,"percent_opponent":pb});active[lane]=False
    finally:env.close()
    metrics=cand.report();summary=[]
    for i in range(p):
        g=[x for x in games if x["candidate"]==i];m=[x for x in metrics if x["lane"]//r==i]
        s={"games":len(g),"ko_wins":sum(x["ko_win"] for x in g),"ko_losses":sum(x["ko_loss"] for x in g),
          "timeouts":sum(x["timeout"] for x in g),"terminal_stock_margin":sum(x["stock_margin"] for x in g)}
        for k in ("stocks_taken","stocks_lost","damage_dealt","damage_taken"):s[k]=float(sum(x[k] for x in m))
        s["key"]=[s["ko_wins"],s["terminal_stock_margin"],s["stocks_taken"],s["damage_dealt"]-.25*s["damage_taken"]]
        summary.append(s)
    return {"roots":[{"seed":s,"stage":st,"port":p} for s,st,p in roots],"opponent_names":list(opponent_names),
            "summary":summary,"games":games,"simulated_frames":frames}


def roots(base,n):return [(base+i,*STRATA[i%4]) for i in range(n)]


def contextual_selector(probe):
    selected={};receipts={}
    for stage,port in STRATA:
        rows=[g for g in probe["games"] if g["stage"]==stage and g["port"]==port]
        by={}
        for name in OPPONENTS:
            r=[g for g in rows if g["opponent"]==name]
            # Adversary minimizes real KOs, margin, then opponent stocks lost.
            by[name]=[sum(x["ko_win"] for x in r),sum(x["stock_margin"] for x in r),sum(4-x["stocks_opponent"] for x in r)]
        chosen=min(OPPONENTS,key=lambda n:tuple(by[n]));selected[f"{stage}:P{port}"]=chosen;receipts[f"{stage}:P{port}"]=by
    return selected,receipts


def assignment(selected,rs):return [selected[f"{stage}:P{port}"] for _,stage,port in rs]


def base_holdout(weights,rs,seed):
    from research.fox_contact.macro_curriculum.refine_base import run_policy
    spec={"mode":"parent","stocks":4,"percent":0,"gap":0,"frames":0}
    result,_=run_policy(weights,spec,rs,seed)
    result["summary"]["ko_wins"]=sum(g["stocks_opponent"]==0 and g["stocks_candidate"]>0 for g in result["games"])
    result["summary"]["ko_losses"]=sum(g["stocks_candidate"]==0 and g["stocks_opponent"]>0 for g in result["games"])
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument("--champion",type=Path,required=True);p.add_argument("--frontier",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True);p.add_argument("--population",type=int,default=4);p.add_argument("--probe-roots",type=int,default=8)
    p.add_argument("--train-roots",type=int,default=8);p.add_argument("--holdout-roots",type=int,default=12);p.add_argument("--seed",type=int,default=908777)
    p.add_argument("--root-base",type=int,default=908000);p.add_argument("--holdout-base",type=int,default=911000);p.add_argument("--faynt-seed",type=int,default=950001);a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False);started=time.time();champ=np.load(a.champion,allow_pickle=False)["weights"]
    frontier=np.asarray(json.loads(a.frontier.read_text())["weights"],float);rng=np.random.default_rng(a.seed);noise=rng.normal(0,.45,(a.population-1,*champ.shape))
    candidates=[champ.copy()]+[champ+n for n in noise];arms={};probe_rs=roots(a.root_base,a.probe_roots);train_rs=roots(a.root_base+100,a.train_roots)
    # Population arm: all four policies on every probe root.
    expanded=[r for r in probe_rs for _ in OPPONENTS];names=list(OPPONENTS)*len(probe_rs)
    probe=play_own([champ],expanded,names,champ,frontier);selector,selector_receipt=contextual_selector(probe)
    ev=play_own(candidates,train_rs,assignment(selector,train_rs),champ,frontier);best=max(range(a.population),key=lambda i:tuple(ev["summary"][i]["key"]))
    accepted=tuple(ev["summary"][best]["key"])>tuple(ev["summary"][0]["key"]);pop_w=candidates[best] if accepted else champ
    arms["population"]={"probe":probe,"selector":selector,"selector_receipt":selector_receipt,"train":ev,"best":best,"accepted":accepted}
    # Equal-compute control: four exact learned_ledge copies per probe root.
    control_probe=play_own([champ],expanded,["learned_ledge"]*len(expanded),champ,frontier)
    control_selector={f"{stage}:P{port}":"learned_ledge" for stage,port in STRATA}
    control_ev=play_own(candidates,train_rs,assignment(control_selector,train_rs),champ,frontier);cbest=max(range(a.population),key=lambda i:tuple(control_ev["summary"][i]["key"]))
    caccepted=tuple(control_ev["summary"][cbest]["key"])>tuple(control_ev["summary"][0]["key"]);single_w=candidates[cbest] if caccepted else champ
    arms["single_copy"]={"probe":control_probe,"selector":control_selector,"train":control_ev,"best":cbest,"accepted":caccepted}
    hold=roots(a.holdout_base,a.holdout_roots);holdout={"population":base_holdout(pop_w,hold,a.faynt_seed),"single_copy":base_holdout(single_w,hold,a.faynt_seed)}
    np.savez(a.out/"population_champion.npz",weights=pop_w);np.savez(a.out/"single_copy_champion.npz",weights=single_w)
    result={"schema":"fox_contact_own_opponent_population.v1","design":{"training_opponents":"own policies only",
      "opponent_population":list(OPPONENTS),"equal_full_game_count_and_max_frame_budget":True,"probe_games_per_arm":len(expanded),
      "candidate_games_per_arm":a.population*a.train_roots,"full_games":True,"selection_key":"KO wins, terminal stock margin, stocks taken, damage margin",
      "base_used_only_for_fresh_holdout":True},"seeds":{"probe":[r[0] for r in probe_rs],"train":[r[0] for r in train_rs],"base_holdout":[r[0] for r in hold]},
      "parent_sha256":hashlib.sha256(a.champion.read_bytes()).hexdigest(),"arms":arms,"holdout_base":holdout,"wall_seconds":time.time()-started,
      "limits":["single-copy probe repeats each exact root four times solely to equalize native game compute","one training generation pilot"]}
    (a.out/"result.json").write_text(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+"\n")
    print(json.dumps({"selector":selector,"best":best,"accepted":accepted,"control_best":cbest,"control_accepted":caccepted,
      "base_population":holdout["population"]["summary"],"base_single":holdout["single_copy"]["summary"],"wall":result["wall_seconds"]},sort_keys=True))
if __name__=="__main__":main()
