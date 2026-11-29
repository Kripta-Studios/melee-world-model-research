#!/usr/bin/env python3
"""Short native-simulator PPO pilot initialized exactly from our macro selector."""
from __future__ import annotations
import argparse,copy,hashlib,json,sys,time
from pathlib import Path
import numpy as np,torch
from torch import nn
import torch.nn.functional as F

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from research.fox_contact.macro_curriculum.policy import ContextMacroPolicy,TACTICS,prior_weights
from research.fox_contact.duelist.policy import _xy
from melee_llm.state import SHIELDING,actionable,attack_phase,edge_x,in_hitstun

STAGES=("BATTLEFIELD","FINAL_DESTINATION")
def sha_bytes(b):return hashlib.sha256(b).hexdigest()
def state_sha(net):return sha_bytes(b"".join(x.detach().cpu().numpy().tobytes() for _,x in sorted(net.state_dict().items())))

class ActorCritic(nn.Module):
 def __init__(self,selector_weights):
  super().__init__();self.actor=nn.Linear(10,len(TACTICS),bias=False);self.critic=nn.Sequential(nn.Linear(10,32),nn.Tanh(),nn.Linear(32,1))
  with torch.no_grad():self.actor.weight.copy_(torch.as_tensor(selector_weights,dtype=torch.float32))
 def forward(self,x):return self.actor(x),self.critic(x)[...,0]

def features(gs,port,opport):
 me,opp=gs.players[port],gs.players[opport];mx,my=_xy(me);ox,oy=_xy(opp);dx,dy=ox-mx,oy-my;gap=abs(dx);edge=float(edge_x(gs.stage));phase=attack_phase(opp)
 f=np.asarray([1.,min(gap/45,1.5),min(float(opp.percent)/120,1.5),float(phase=="ACTIVE"),float(phase=="startup"),
  float(in_hitstun(opp) or phase=="endlag"),float(opp.action in SHIELDING),float(abs(mx)<edge-15),np.clip(dy/20,-1,1),float((dx>=0)==bool(me.facing))],np.float32)
 valid=np.ones(len(TACTICS),bool);valid[2]=me.on_ground and abs(mx)<edge-12 and gap<34;valid[3]=me.on_ground and opp.on_ground and gap<22 and abs(dy)<11
 valid[4]=me.on_ground and gap<15 and abs(dy)<10;valid[5]=me.on_ground and bool(f[-1]) and gap>24;valid[6]=me.on_ground and float(me.shield_strength)>16;valid[7]=me.on_ground and abs(mx)<edge-10
 return f,valid

def action_of(tactic):
 return ({"duelist":None,"approach":{"action":"approach","frames":8},"nair":{"action":"nair","jump":"short","dir":"toward","fastfall":True},
  "usmash":{"action":"usmash","dir":"toward"},"grab":{"action":"grab","throw":"u","dir":"toward"},"laser":{"action":"laser","jump":"none","count":1},
  "shield":{"action":"shield","frames":12},"dash_dance":{"action":"dash_dance","frames":10}})[tactic]

class PPOPolicy(ContextMacroPolicy):
 def __init__(self,port,opport,net,callback,deterministic=False,temperature=1.):
  super().__init__(port,opport,np.zeros((len(TACTICS),10)));self.net=net;self.callback=callback;self.deterministic=deterministic;self.temperature=temperature
 def decide(self,gs):
  me=gs.players[self.port]
  if me.off_stage or not actionable(me):return super().decide(gs)
  f,valid=features(gs,self.port,self.opponent_port);x=torch.as_tensor(f);logits,value=self.net(x);logits=logits.masked_fill(~torch.as_tensor(valid),-1e9)
  dist=torch.distributions.Categorical(logits=logits/self.temperature);a=torch.argmax(logits) if self.deterministic else dist.sample()
  if self.executor is None or self.executor.idle or self.executor.interruptible:self.callback(f,valid,int(a),float(dist.log_prob(a).detach()),float(value.detach()))
  tactic=TACTICS[int(a)];return super().decide(gs) if tactic=="duelist" else action_of(tactic)

class LearnerBrain:
 def __init__(self,seats,net,deterministic=False,temperature=1.):
  from farm.common import Brain
  outer=self
  class Impl(Brain):
   def reader(s,port):return lambda gs:gs
   def decide(s,states,frame):
    for i,(lane,port) in enumerate(s.seats):
     if lane not in states:continue
     if frame.fresh[lane] or i not in s.policies:
      s.transitions[lane]=[];s.prev[i]=None;s.metrics[lane]={"damage_dealt":0.,"damage_taken":0.,"stocks_taken":0,"stocks_lost":0,"frames":0}
      def cb(f,valid,a,lp,v,lane=lane):s.transitions[lane].append({"feature":f.tolist(),"valid":valid.tolist(),"action":a,"old_logp":lp,"old_value":v,"reward":0.})
      p=PPOPolicy(port,3-port,net,cb,deterministic,temperature);p.setup(s.controllers[i]);s.policies[i]=p
     gs=states[lane];me,op=gs.players[port],gs.players[3-port];old=s.prev[i];m=s.metrics[lane]
     if old is not None:
      dd=max(float(op.percent)-old[1],0.);dt=max(float(me.percent)-old[0],0.);st=max(old[3]-int(op.stock),0);sl=max(old[2]-int(me.stock),0)
      m["damage_dealt"]+=dd;m["damage_taken"]+=dt;m["stocks_taken"]+=st;m["stocks_lost"]+=sl
      if s.transitions[lane]:s.transitions[lane][-1]["reward"]+=st-sl+.01*(dd-dt)
     s.prev[i]=(float(me.percent),float(op.percent),int(me.stock),int(op.stock));m["frames"]+=1;s.policies[i].step(gs)
  self.impl=Impl(seats,False);self.impl.policies={};self.impl.prev={};self.impl.metrics={};self.impl.transitions={}
 def act(self,frame):return self.impl.act(frame)
 @property
 def seats(self):return self.impl.seats
 def report(self):return self.impl.metrics,self.impl.transitions

def roots(base,n):return [(base+i,STAGES[i%2],1+i%2) for i in range(n)]
def play(net,opponent,roots0,seed,repo,deterministic=False,max_frame=1800,temperature=1.):
 import melee,melee_sim as msl
 from farm.common import Frame
 from farm.faynt import FayntBrain
 from farm.run import DATA,RING
 from melee_llm.sim.state import SIM_STAGE
 from research.fox_contact.macro_curriculum.train import CandidateBrain
 n=len(roots0);ports=np.asarray([x[2] for x in roots0]);env=msl.EnvBatch(batch_size=n,length=RING,action_format="raw",data_dir=str(DATA));cfg=[]
 for root_seed,stage_name,_ in roots0:cfg.append(msl.MatchConfig(stage=SIM_STAGE[melee.Stage[stage_name]],seed=root_seed,max_frame=max_frame,players=tuple(msl.PlayerConfig(melee.Character.FOX.value,controller_port=i) for i in (0,1))))
 env.configure_matches(cfg,env_ids=np.arange(n));env.reset_all();learner=LearnerBrain([(i,int(ports[i])) for i in range(n)],net,deterministic,temperature)
 if isinstance(opponent,str):rival=FayntBrain(f"faynt:{opponent},temperature=1",[(i,3-int(ports[i])) for i in range(n)],seed=seed,check=False,graph=False)
 else:rival=CandidateBrain([(i,3-int(ports[i])) for i in range(n)],np.zeros(n,int),[opponent])
 active=np.ones(n,bool);fresh=np.ones(n,bool);has=np.zeros(n,bool);inputs=np.zeros(n,dtype=env.raw_action_view.dtype)
 try:
  while active.any():
   if env.t>=env.length:env.reset_cursor()
   frame=Frame(env.current_frame,inputs,has,fresh,active,None);raw=env.raw_action_view[env.t]
   for seats,rows in ((learner.seats,learner.act(frame)),(rival.seats,rival.act(frame))):
    for (lane,port),row in zip(seats,rows):
     if active[lane]:raw[lane]["players"][port-1]=row
   t=env.t;env.step(active.astype(np.uint8));np.copyto(inputs,raw,where=active);has|=active;fresh[:]=False;done=active&env.terminal_view[t]["done"].astype(bool);active[done]=False
 finally:env.close()
 metrics,trans=learner.report();games=[]
 for i in range(n):games.append({"seed":roots0[i][0],"stage":roots0[i][1],"port":roots0[i][2],**metrics[i]})
 return games,trans

def ppo_update(net,opt,vopt,trans,temperature=1.):
 feats=[];acts=[];oldlp=[];adv=[];rets=[]
 for lane,q in trans.items():
  if not q:continue
  nxt=0.
  for x in reversed(q):nxt=x["reward"]+.99*nxt;rets.append(nxt);adv.append(nxt-x["old_value"]);feats.append(x["feature"]);acts.append(x["action"]);oldlp.append(x["old_logp"])
 x=torch.tensor(feats);a=torch.tensor(acts);o=torch.tensor(oldlp);A=torch.tensor(adv);R=torch.tensor(rets);A=(A-A.mean())/A.std().clamp_min(1e-6)
 stats={}
 for _ in range(4):
  logits,v=net(x);dist=torch.distributions.Categorical(logits=logits/temperature);lp=dist.log_prob(a);ratio=(lp-o).exp();pg=-torch.min(ratio*A,ratio.clamp(.8,1.2)*A).mean();vf=F.mse_loss(v,R);ent=dist.entropy().mean();loss=pg+.5*vf-.01*ent
  opt.zero_grad();vopt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step();vopt.step();stats={"policy_loss":float(pg.detach()),"value_loss":float(vf.detach()),"entropy":float(ent.detach()),"transitions":len(feats)}
 return stats

def aggregate(g):return {"games":len(g),"stocks_taken":sum(x["stocks_taken"] for x in g),"stocks_lost":sum(x["stocks_lost"] for x in g),"damage_dealt":sum(x["damage_dealt"] for x in g),"damage_taken":sum(x["damage_taken"] for x in g)}
def main():
 p=argparse.ArgumentParser();p.add_argument("--repo",type=Path,required=True);p.add_argument("--source",type=Path,required=True);p.add_argument("--brute",type=Path,required=True);p.add_argument("--selector",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--threads",type=int,default=4);a=p.parse_args()
 for q in (a.repo,a.source/"train",a.brute):sys.path.insert(0,str(q))
 torch.set_num_threads(a.threads);torch.manual_seed(95270000);np.random.seed(95270000);sel=json.loads(a.selector.read_text());init=np.asarray(sel["weights"],np.float32);net=ActorCritic(init);frozen=copy.deepcopy(net).eval();opt=torch.optim.Adam(net.actor.parameters(),lr=3e-4);vopt=torch.optim.Adam(net.critic.parameters(),lr=1e-3)
 frontier=np.asarray(sel["weights"],float);pool=[("own_prior",prior_weights()),("own_tactical",frontier),("10M-Base","10M-Base")]*2;trace=[];t0=time.monotonic()
 for it,(name,opp) in enumerate(pool):
  games,tr=play(net,opp,roots(95270100+it*10,4),95270900+it,a.repo,False,1800);st=ppo_update(net,opt,vopt,tr);trace.append({"iteration":it,"opponent":name,"delay":0,"rollout":aggregate(games),"ppo":st});print(json.dumps(trace[-1]),flush=True)
 evals={}
 for variant,base in (("10M-Base",95271100),("10M-Arena",95271200)):
  rr=roots(base,8);before,_=play(frozen,variant,rr,95271900,a.repo,True,3600);after,_=play(net,variant,rr,95271900,a.repo,True,3600);evals[variant]={"control":aggregate(before),"ppo":aggregate(after),"control_games":before,"ppo_games":after}
 out={"schema":"fox_contact_ppo_macro_pilot.v1","initialization":"actor weights exactly equal frozen own frontier selector; critic random small MLP32","delay":0,
  "pool":{"schedule":[x[0] for x in pool],"base_fraction":2/6,"arena_in_pool":False},"trace":trace,"evaluation":evals,"seconds":time.monotonic()-t0,
  "initial_actor_sha256":sha_bytes(init.tobytes()),"final_state_sha256":state_sha(net),"weights":{"actor":net.actor.weight.detach().tolist(),"critic":{k:v.detach().tolist() for k,v in net.critic.state_dict().items()}},
  "no_opponent_actions_as_labels":True}
 a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(out,indent=2,sort_keys=True)+"\n");print(json.dumps({k:{x:evals[k][x] for x in ('control','ppo')} for k in evals},sort_keys=True))
if __name__=="__main__":main()
