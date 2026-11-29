#!/usr/bin/env python3
"""KL-targeted PPO pilot that must change measured macro decisions."""
import argparse,copy,json,sys,time
from pathlib import Path
import numpy as np,torch

def flatten(trans):return [x for q in trans.values() for x in q]
def behavior(ref,net,panel):
 x=torch.tensor([z["feature"] for z in panel]);valid=torch.tensor([z["valid"] for z in panel],dtype=torch.bool)
 with torch.no_grad():
  a,_=ref(x);b,_=net(x);a=a.masked_fill(~valid,-1e9);b=b.masked_fill(~valid,-1e9)
  pa=torch.log_softmax(a,-1);pb=torch.log_softmax(b,-1);kl=(pa.exp()*(pa-pb)).sum(-1)
  top=torch.topk(a,2,dim=-1).values;changed=(a.argmax(-1)!=b.argmax(-1))
  gen=torch.Generator().manual_seed(96272991);u=torch.rand(a.shape,generator=gen).clamp(1e-6,1-1e-6);g=-torch.log(-torch.log(u))
  sampled_changed=((a/1.5+g).argmax(-1)!=(b/1.5+g).argmax(-1))
 return {"states":len(panel),"initial_gap_mean":float((top[:,0]-top[:,1]).mean()),"initial_gap_median":float((top[:,0]-top[:,1]).median()),
  "kl_mean":float(kl.mean()),"kl_max":float(kl.max()),"argmax_changed":int(changed.sum()),"argmax_changed_fraction":float(changed.float().mean()),
  "coupled_sample_changed":int(sampled_changed.sum()),"coupled_sample_changed_fraction":float(sampled_changed.float().mean())}
def main():
 p=argparse.ArgumentParser();p.add_argument("--repo",type=Path,required=True);p.add_argument("--source",type=Path,required=True);p.add_argument("--brute",type=Path,required=True);p.add_argument("--selector",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--threads",type=int,default=4);a=p.parse_args()
 for q in (a.repo,a.source/"train",a.brute):sys.path.insert(0,str(q))
 from research.fox_contact.ppo_macro_pilot.train import ActorCritic,play,ppo_update,roots,aggregate,state_sha,prior_weights
 torch.set_num_threads(a.threads);torch.manual_seed(96272000);np.random.seed(96272000);sel=json.loads(a.selector.read_text());prior_scale=.05;w=np.asarray(sel["weights"],np.float32)*prior_scale
 net=ActorCritic(w);ref=copy.deepcopy(net).eval();_,dev_trans=play(ref,prior_weights(),roots(96272100,6),96272900,a.repo,True,1800);panel=flatten(dev_trans)
 init_behavior=behavior(ref,net,panel);opt=torch.optim.Adam(net.actor.parameters(),lr=1e-3);vopt=torch.optim.Adam(net.critic.parameters(),lr=1e-3)
 schedule=[("own_prior",prior_weights()),("own_parent",w),("10M-Base","10M-Base")]*8;trace=[];target=.02;t0=time.monotonic()
 for it,(name,opp) in enumerate(schedule):
  torch.manual_seed(96273000+it);games,tr=play(net,opp,roots(96273100+it*10,4),96273900+it,a.repo,False,1800,1.5)
  saved=copy.deepcopy(net.state_dict());saved_opt=copy.deepcopy(opt.state_dict());st=ppo_update(net,opt,vopt,tr,1.5);b=behavior(ref,net,panel);rollback=b["kl_mean"]>target*1.5
  if rollback:
   net.load_state_dict(saved);opt.load_state_dict(saved_opt)
   for g in opt.param_groups:g["lr"]*=.5
   b=behavior(ref,net,panel)
  trace.append({"iteration":it,"opponent":name,"temperature":1.5,"rollout":aggregate(games),"ppo":st,"behavior":b,"rollback":rollback,"actor_lr":opt.param_groups[0]["lr"]});print(json.dumps(trace[-1]),flush=True)
  if not rollback and b["kl_mean"]>=target*.5 and (b["argmax_changed_fraction"]>=.05 or b["coupled_sample_changed_fraction"]>=.05):break
 evals={}
 opponents=(("own_parent",w,96274100),("10M-Base","10M-Base",96274200),("10M-Arena","10M-Arena",96274300))
 for name,opp,base in opponents:
  rr=roots(base,4);evals[name]={}
  for mode,det,temp in (("argmax",True,1.),("sampled",False,1.)):
   torch.manual_seed(base+900);c,_=play(ref,opp,rr,base+800,a.repo,det,3600,temp)
   torch.manual_seed(base+900);q,_=play(net,opp,rr,base+800,a.repo,det,3600,temp)
   evals[name][mode]={"control":aggregate(c),"ppo":aggregate(q),"control_games":c,"ppo_games":q,"max_frame":3600,"delay":0}
 out={"schema":"fox_contact_ppo_behavior_pilot.v1","delay":0,"prior_scale":prior_scale,"initial_argmax_preserved_by_positive_scaling":True,"training_temperature":1.5,"kl_target":target,"initial_behavior":init_behavior,
  "final_behavior":behavior(ref,net,panel),"trace":trace,"evaluation":evals,"seconds":time.monotonic()-t0,"final_state_sha256":state_sha(net),
  "weights":{"actor":net.actor.weight.detach().tolist(),"critic":{k:v.detach().tolist() for k,v in net.critic.state_dict().items()}},"no_opponent_actions_as_labels":True}
 a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(out,indent=2,sort_keys=True)+"\n");print(json.dumps({"behavior":out["final_behavior"],"eval":{k:{m:{x:v[m][x] for x in ('control','ppo')} for m in v} for k,v in evals.items()}},sort_keys=True))
if __name__=="__main__":main()
