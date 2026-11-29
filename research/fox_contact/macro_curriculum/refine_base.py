#!/usr/bin/env python3
"""Full-game Base refinement over the frozen learned_ledge parent."""
from __future__ import annotations
import argparse,hashlib,json,os,sys,time
from pathlib import Path
import numpy as np

if os.environ.get("FARM_FAYNT_DEVICE"):
    import faynt_backend_override  # installs the portable CPU/MPS backend before farm.faynt

HERE=Path(__file__).resolve().parent


def state_bytes(gs):
    out=[]
    for port in (1,2):
        p=gs.players[port];out.extend((int(p.action.value),int(p.action_frame),round(float(p.position.x),4),
          round(float(p.position.y),4),round(float(p.percent),3),int(p.stock)))
    return json.dumps(out,separators=(",",":" )).encode()


class ResidualPolicy:
    """Composition wrapper: parent is authoritative unless a bounded late-stock gate fires."""
    def __init__(self,port,opponent_port,weights,spec):
        from research.fox_contact.macro_curriculum.ledge_policy import LedgeContextPolicy
        self.parent=LedgeContextPolicy(port,opponent_port,weights,style="learned_ledge_parent")
        self.port,self.opponent_port,self.spec=port,opponent_port,spec;self.override_count=0;self.last_override=False
        self.pending_miss=0;self.pending_percent=0.;self.miss_ready=False
    def setup(self,controller):self.parent.setup(controller)
    def __getattr__(self,name):return getattr(self.parent,name)
    def _residual(self,gs,base):
        from melee_llm.state import LEDGE,SHIELDING,actionable,attack_phase,edge_x,in_hitstun
        me,op=gs.players[self.port],gs.players[self.opponent_port];self.last_override=False
        if self.spec["mode"]=="parent" or me.action in LEDGE or base["action"] in ("recover","ledge") or not actionable(me):return base
        if int(me.stock)>self.spec["stocks"] or float(me.percent)<self.spec["percent"] or not me.on_ground:return base
        dx=float(op.position.x-me.position.x);gap=abs(dx);toward=1 if dx>=0 else -1
        op_v=float((op.speed_ground_x_self if op.on_ground else op.speed_air_x_self)+op.speed_x_attack)
        closing=op_v*toward<-.10;op_toward=(float(me.position.x)>=float(op.position.x))==bool(op.facing)
        threat=op_toward and closing;mode=self.spec["mode"]
        choice=None
        if mode=="shield" and threat and gap<=self.spec["gap"] and float(me.shield_strength)>18:choice={"action":"shield","frames":self.spec["frames"]}
        elif mode=="retreat" and closing and gap<=self.spec["gap"]:choice={"action":"dash_dance","frames":self.spec["frames"]}
        elif mode=="mixed" and closing and gap<=self.spec["gap"]:
            choice=({"action":"shield","frames":8} if gap<self.spec["split"] and float(me.shield_strength)>18 else {"action":"dash_dance","frames":8})
        elif mode=="space" and int(me.stock)<=int(op.stock):
            if threat and gap<self.spec["split"] and float(me.shield_strength)>18:choice={"action":"shield","frames":8}
            elif gap>=self.spec["split"] and (dx>=0)==bool(me.facing) and abs(float(me.position.x))<float(edge_x(gs.stage))-15:choice={"action":"laser","jump":"none","count":1}
        elif mode in ("nair_abstain","nair_shield","confirm_only"):
            phase=attack_phase(op);confirmed=in_hitstun(op) or phase=="endlag" or op.action in SHIELDING
            targeted=(base["action"]=="nair" or (mode=="confirm_only" and base["action"] in ("usmash","grab")))
            if targeted and not confirmed:
                if mode=="nair_shield" and threat and gap<self.spec["split"] and float(me.shield_strength)>18:choice={"action":"shield","frames":self.spec["frames"]}
                else:choice={"action":"dash_dance","frames":self.spec["frames"]}
        elif mode in ("miss_retreat","miss_shield","miss_mixed") and self.miss_ready:
            if mode=="miss_shield" and threat and gap<self.spec["split"] and float(me.shield_strength)>18:choice={"action":"shield","frames":self.spec["frames"]}
            elif mode=="miss_mixed" and threat and gap<self.spec["split"] and float(me.shield_strength)>18:choice={"action":"shield","frames":self.spec["frames"]}
            else:choice={"action":"dash_dance","frames":self.spec["frames"]}
            self.miss_ready=False
        if choice is not None and choice!=base:self.override_count+=1;self.last_override=True;return choice
        return base
    def decide(self,gs):return self._residual(gs,self.parent.decide(gs))
    def step(self,gs):
        # Reuse the exact parent executor while replacing only its decision for this frame.
        original=self.parent.decide;base=original(gs);me,op=gs.players[self.port],gs.players[self.opponent_port]
        if self.miss_ready and float(me.percent)<self.spec["percent"]:self.miss_ready=False
        if self.pending_miss:
            if float(op.percent)>self.pending_percent+.25:self.pending_miss=0
            else:
                self.pending_miss-=1
                if self.pending_miss==0:self.miss_ready=True
        if (self.spec["mode"].startswith("miss_") and base["action"]=="nair" and
                int(me.stock)<=self.spec["stocks"] and float(me.percent)>=self.spec["percent"] and not self.pending_miss):
            self.pending_miss=self.spec["delay"];self.pending_percent=float(op.percent);self.miss_ready=False
        self.parent.decide=lambda _:self._residual(gs,base)
        try:self.parent.step(gs)
        finally:self.parent.decide=original
    def telemetry(self):return {**self.parent.telemetry(),"residual_spec":self.spec,"residual_overrides":self.override_count}


class CandidateBrain:
    def __init__(self,seats,weights,spec):
        from farm.common import Brain
        outer=self
        class Impl(Brain):
          def reader(s,port):return lambda gs:gs
          def decide(s,states,frame):
           for i,(lane,port) in enumerate(s.seats):
            if lane not in states:continue
            if frame.fresh[lane] or i not in s.policies:
             p=ResidualPolicy(port,3-port,weights,spec);p.setup(s.controllers[i]);s.policies[i]=p;s.prev[i]=None;s.digest[i]=b"";s.prefixes[i]={}
             s.metrics[i]={"lane":lane,"damage_dealt":0.,"damage_taken":0.,"last2_dealt":0.,"last2_taken":0.,"stocks_taken":0,"stocks_lost":0,"frames":0,"first_override_frame":None,"first_override_prefix":None}
            gs=states[lane];me,op=gs.players[port],gs.players[3-port];m=s.metrics[i];old=s.prev[i]
            s.digest[i]=hashlib.sha256(s.digest[i]+state_bytes(gs)).digest();s.prefixes[i][m["frames"]]=s.digest[i].hex()
            if old is not None:
             dd=max(float(op.percent)-old[1],0);dt=max(float(me.percent)-old[0],0);m["damage_dealt"]+=dd;m["damage_taken"]+=dt
             if old[2]<=2:m["last2_dealt"]+=dd;m["last2_taken"]+=dt
             m["stocks_taken"]+=max(old[3]-int(op.stock),0);m["stocks_lost"]+=max(old[2]-int(me.stock),0)
            before=s.policies[i].override_count;s.policies[i].step(gs)
            if s.policies[i].override_count>before and m["first_override_frame"] is None:m["first_override_frame"]=m["frames"];m["first_override_prefix"]=s.digest[i].hex()
            s.prev[i]=(float(me.percent),float(op.percent),int(me.stock),int(op.stock));m["frames"]+=1
        self.impl=Impl(seats,False);self.impl.policies={};self.impl.prev={};self.impl.metrics={};self.impl.digest={};self.impl.prefixes={}
    def act(self,frame):return self.impl.act(frame)
    @property
    def seats(self):return self.impl.seats
    def report(self):return list(self.impl.metrics.values()),self.impl.prefixes


def run_policy(weights,spec,roots,seed,parent_prefixes=None):
    import melee,melee_sim as msl
    from farm.common import Frame
    import farm.faynt as fm
    from melee_llm.sim.state import SIM_STAGE
    ports=np.asarray([r[2] for r in roots]);n=len(roots);data=os.environ["MSL_DATA_DIR"]
    env=msl.EnvBatch(batch_size=n,length=256,action_format="raw",data_dir=data)
    cfg=[msl.MatchConfig(stage=SIM_STAGE[melee.Stage[stage]],seed=s,max_frame=28800,players=tuple(msl.PlayerConfig(melee.Character.FOX.value,controller_port=i) for i in (0,1))) for s,stage,_ in roots]
    env.configure_matches(cfg,env_ids=np.arange(n));env.reset_all();cand=CandidateBrain([(i,int(ports[i])) for i in range(n)],weights,spec)
    faynt=fm.FayntBrain("faynt:10M-Base,temperature=1",[(i,3-int(ports[i])) for i in range(n)],seed=seed,check=False,graph=False)
    active=np.ones(n,bool);fresh=np.ones(n,bool);has=np.zeros(n,bool);inputs=np.zeros(n,dtype=env.raw_action_view.dtype);games=[]
    try:
     while active.any():
      if env.t>=env.length:env.reset_cursor()
      obs=env.current_frame;frame=Frame(obs,inputs,has,fresh,active,None);raw=env.raw_action_view[env.t]
      for seats,rows in ((cand.seats,cand.act(frame)),(faynt.seats,faynt.act(frame))):
       for (lane,port),row in zip(seats,rows):
        if active[lane]:raw[lane]["players"][port-1]=row
      t=env.t;env.step(active.astype(np.uint8));np.copyto(inputs,raw,where=active);has|=active;fresh[:]=False;done=active&env.terminal_view[t]["done"].astype(bool)
      if done.any():
       obs=env.current_frame
       for lane in np.flatnonzero(done):
        slots={int(x["source_player"]):x for x in obs[lane]["slots"] if x["source_player"]<2};mine=int(ports[lane])-1;other=1-mine
        a,b=int(slots[mine]["stocks"]),int(slots[other]["stocks"]);pa,pb=float(slots[mine]["percent"]),float(slots[other]["percent"]);lead=(a-b) or (pb-pa);timeout=bool(env.terminal_view[t][lane]["max_frame_reached"])
        games.append({"lane":int(lane),"seed":roots[lane][0],"stage":roots[lane][1],"port":int(ports[lane]),"stocks_candidate":a,"stocks_opponent":b,"percent_candidate":pa,"percent_opponent":pb,"score":.5 if lead==0 else float(lead>0),"stock_margin":a-b,"timeout":timeout,"frames":int(obs[lane]["frame_id"])+123});active[lane]=False
    finally:env.close()
    metrics,prefixes=cand.report()
    if parent_prefixes is not None:
     for m in metrics:
      f=m["first_override_frame"];m["prefix_match"]=(f is None or parent_prefixes[m["lane"]].get(f)==m["first_override_prefix"])
    summary={"games":n,"wins":sum(g["score"]==1 for g in games),"draws":sum(g["score"]==.5 for g in games),"terminal_stock_margin":sum(g["stock_margin"] for g in games),"timeouts":sum(g["timeout"] for g in games),"stocks_taken":sum(m["stocks_taken"] for m in metrics),"stocks_lost":sum(m["stocks_lost"] for m in metrics),"damage_dealt":sum(m["damage_dealt"] for m in metrics),"damage_taken":sum(m["damage_taken"] for m in metrics),"last2_margin":sum(m["last2_dealt"]-m["last2_taken"] for m in metrics),"overrides":sum(1 for m in metrics if m["first_override_frame"] is not None),"prefix_matches":sum(m.get("prefix_match",True) for m in metrics)}
    summary["key"]=[summary["wins"],summary["terminal_stock_margin"],summary["last2_margin"],summary["damage_dealt"]-.25*summary["damage_taken"]]
    return {"spec":spec,"summary":summary,"games":games,"metrics":metrics},prefixes


def main():
    p=argparse.ArgumentParser();p.add_argument("--parent",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--dev",type=int,default=8);p.add_argument("--holdout",type=int,default=12);p.add_argument("--seed-base",type=int,default=902000);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    weights=np.load(a.parent,allow_pickle=False)["weights"];specs=[{"mode":"parent","stocks":4,"percent":0,"gap":0,"frames":0}]
    specs += [{"mode":mode,"stocks":2,"percent":pct,"gap":32,"split":split,"frames":frames,"delay":delay}
              for mode,pct,split,frames,delay in (("miss_retreat",45,18,6,20),("miss_retreat",70,18,8,30),("miss_retreat",70,18,8,40),("miss_shield",70,22,8,30),("miss_mixed",45,18,8,25),("miss_mixed",70,20,8,35))]
    dev=[(a.seed_base+i,"BATTLEFIELD",1+i%2) for i in range(a.dev)];started=time.time();runs=[]
    parent,parent_prefix=run_policy(weights,specs[0],dev,910001);runs.append(parent)
    for spec in specs[1:]:runs.append(run_policy(weights,spec,dev,910001,parent_prefix)[0])
    best=max(range(len(runs)),key=lambda i:tuple(runs[i]["summary"]["key"]));accepted=tuple(runs[best]["summary"]["key"])>tuple(runs[0]["summary"]["key"])
    chosen=specs[best] if accepted else specs[0];hold=[(a.seed_base+1000+i,"BATTLEFIELD",1+i%2) for i in range(a.holdout)]
    hp,hprefix=run_policy(weights,specs[0],hold,920001);hc=run_policy(weights,chosen,hold,920001,hprefix)[0]
    out={"schema":"fox_contact_learned_ledge_refinement.v1","parent_sha256":hashlib.sha256(a.parent.read_bytes()).hexdigest(),"design":{"opponent":"Faynt-10M-Base real native model","full_games":True,"dev_roots":dev,"holdout_roots":hold,"candidate_runs_sequential_with_same_faynt_seed":True},"dev":runs,"selected_index":best,"accepted_dev":accepted,"selected_spec":chosen,"holdout":{"parent":hp,"candidate":hc},"wall_seconds":time.time()-started}
    (a.out/"result.json").write_text(json.dumps(out,indent=2,sort_keys=True,allow_nan=False)+"\n");(a.out/"policy.json").write_text(json.dumps({"schema":"fox_contact_learned_ledge_residual.v1","parent_sha256":out["parent_sha256"],"spec":chosen},indent=2,sort_keys=True)+"\n")
    print(json.dumps({"best":best,"accepted_dev":accepted,"spec":chosen,"dev_parent":runs[0]["summary"],"dev_best":runs[best]["summary"],"holdout_parent":hp["summary"],"holdout_candidate":hc["summary"],"seconds":out["wall_seconds"]},sort_keys=True))
if __name__=="__main__":main()
