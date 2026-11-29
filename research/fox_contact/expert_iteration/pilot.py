#!/usr/bin/env python3
"""Two-cycle depth-limited macro Expert Iteration in native melee-sim."""
from __future__ import annotations
import argparse, hashlib, json, math, os, platform, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

MACROS=("neutral","approach","jab","smash","laser","shield","retreat")
BUTTON_A=0x0100; BUTTON_B=0x0200

class Net(nn.Module):
    def __init__(self):
        super().__init__(); self.body=nn.Sequential(nn.Linear(10,64),nn.Tanh(),nn.Linear(64,64),nn.Tanh())
        self.policy=nn.Linear(64,len(MACROS)); self.value=nn.Linear(64,1)
    def forward(self,x):
        h=self.body(x); return self.policy(h),torch.tanh(self.value(h)).squeeze(-1)

def features(slots,side):
    me,op=slots[side],slots[1-side]
    return np.asarray([float(me["pos_x"])/80,float(me["pos_y"])/40,float(op["pos_x"])/80,float(op["pos_y"])/40,
      float(me["percent"])/100,float(op["percent"])/100,float(me["stocks"])/4,float(op["stocks"])/4,
      (float(op["pos_x"])-float(me["pos_x"]))/80,(float(op["pos_y"])-float(me["pos_y"]))/40],np.float32)

def priors_value(net,x,uniform=False):
    with torch.inference_mode(): l,v=net(torch.as_tensor(x)[None])
    p=np.ones(len(MACROS))/len(MACROS) if uniform else l.softmax(-1)[0].numpy()
    return p,float(v[0])

def action(dtype,macro,me,op,frame):
    r=np.zeros((),dtype); toward=80 if float(op["pos_x"])>=float(me["pos_x"]) else -80
    if macro=="approach": r["main_x"]=toward
    elif macro=="retreat": r["main_x"]=-toward
    elif macro=="jab" and frame<2: r["buttons"]=BUTTON_A
    elif macro=="smash" and frame<2: r["c_x"]=toward
    elif macro=="laser" and frame==0: r["buttons"]=BUTTON_B
    elif macro=="shield": r["l"]=140
    return r

def reward(root,end,side):
    me,op=side,1-side
    stocks=(int(root[op]["stocks"])-int(end[op]["stocks"]))-(int(root[me]["stocks"])-int(end[me]["stocks"]))
    dmg=(max(float(end[op]["percent"])-float(root[op]["percent"]),0)-
         max(float(end[me]["percent"])-float(root[me]["percent"]),0))
    return stocks+.01*dmg

def native_step(env,pair):
    if env.t>=env.length: env.reset_cursor()
    env.raw_action_view[env.t]["players"][0,:2]=pair; return env.step(pair[None] if False else None)

class Search:
    def __init__(self,env,sims=16,chunk=4,depth=2,c=1.4):
        self.env,self.sims,self.chunk,self.depth,self.c=env,sims,chunk,depth,c; self.raw=env.env; self.workspace=self.raw.checkpoint(0)
    def restore(self):
        self.raw.rollback(0,self.workspace)
        if self.raw.t>=self.raw.length:self.raw.reset_cursor()
        self.raw.observe()
    def run(self,net0,net1,uniform=False):
        self.raw.checkpoint(0,out=self.workspace); root=self.raw.current_frame[0]["slots"][:2].copy()
        p0,_=priors_value(net0,features(root,0),uniform); p1,_=priors_value(net1,features(root,1),uniform)
        n=np.zeros((len(MACROS),len(MACROS)),np.int32); w=np.zeros_like(n,dtype=float)
        dtype=self.raw.raw_action_view.dtype["players"].base; pair=np.zeros(2,dtype=dtype)
        for _ in range(self.sims):
            total=max(int(n.sum()),1); nr=n.sum(1); nc=n.sum(0)
            qr=np.divide(w.sum(1),np.maximum(nr,1)); qc=np.divide(w.sum(0),np.maximum(nc,1))
            a=int(np.argmax(qr+self.c*p0*math.sqrt(total)/(1+nr)))
            b=int(np.argmin(qc-self.c*p1*math.sqrt(total)/(1+nc)))
            self.restore()
            for d in range(self.depth):
                slots=self.raw.current_frame[0]["slots"][:2]
                aa,bb=(a,b) if d==0 else (int(np.argmax(priors_value(net0,features(slots,0),uniform)[0])),
                                           int(np.argmax(priors_value(net1,features(slots,1),uniform)[0])))
                for f in range(self.chunk):
                    now=self.raw.current_frame[0]["slots"][:2]
                    pair[0]=action(dtype,MACROS[aa],now[0],now[1],f); pair[1]=action(dtype,MACROS[bb],now[1],now[0],f)
                    if self.raw.t>=self.raw.length:self.raw.reset_cursor()
                    self.raw.raw_action_view[self.raw.t]["players"][0,:2]=pair; self.raw.step()
            end=self.raw.current_frame[0]["slots"][:2]; _,leaf=priors_value(net0,features(end,0),uniform)
            z=reward(root,end,0)+.5*leaf; n[a,b]+=1; w[a,b]+=z
        self.restore(); return n.sum(1),n.sum(0),{"expansions":self.sims,"native_steps":self.sims*self.chunk*self.depth}

def fixed_env(seed,stage,max_frame,source):
    sys.path.insert(0,str(source)); from meleebot.rl.env import SelfPlay
    from meleebot.schema import CHARACTERS
    fox=CHARACTERS.index("FOX"); return SelfPlay(1,lambda rng,i:(stage,fox,fox),seed=seed,max_frame=max_frame,ring=256)

def actual_step(env,a,b,chunk):
    dtype=env.env.raw_action_view.dtype["players"].base; pair=np.zeros((1,2),dtype=dtype); done=False
    for f in range(chunk):
        slots=env.env.current_frame[0]["slots"][:2]
        pair[0,0]=action(dtype,MACROS[a],slots[0],slots[1],f); pair[0,1]=action(dtype,MACROS[b],slots[1],slots[0],f)
        _,d,_=env.step(pair); done=bool(d[0])
        if done:break
    return done

def episode(net0,net1,seed,stage,source,mode="guided",sims=16,max_frame=900,collect=False):
    env=fixed_env(seed,stage,max_frame,source); search=Search(env,sims=sims); records=[]; initial=None; terminal="horizon"; budget={"expansions":0,"native_steps":0}
    rng=np.random.default_rng(seed+777)
    try:
        while env.frame_id[0]<0: actual_step(env,0,0,search.chunk)
        for _ in range(max_frame//search.chunk):
            slots=env.env.current_frame[0]["slots"][:2].copy()
            if initial is None: initial=slots.copy()
            if mode=="policy":
                va=priors_value(net0,features(slots,0))[0]; vb=priors_value(net1,features(slots,1))[0]
            else:
                va,vb,b=search.run(net0,net1,uniform=mode=="uniform"); budget={k:budget[k]+b[k] for k in budget}
            if collect: records += [(features(slots,0),va/va.sum(),1),(features(slots,1),vb/vb.sum(),-1)]
            done=actual_step(env,int(rng.choice(len(MACROS),p=va/va.sum())),
                             int(rng.choice(len(MACROS),p=vb/vb.sum())),search.chunk)
            end=env.env.current_frame[0]["slots"][:2]
            if int(end[0]["stocks"])<int(initial[0]["stocks"]) or int(end[1]["stocks"])<int(initial[1]["stocks"]): terminal="stock"; break
            if done: terminal="game"; break
        end=env.env.current_frame[0]["slots"][:2].copy(); z=float(np.tanh(2*reward(initial,end,0)))
        rows=[(x,p,z*sign) for x,p,sign in records]
        return rows,{"seed":seed,"stage":stage,"mode":mode,"terminal":terminal,"value":z,
          "stocks":[int(end[0]["stocks"]),int(end[1]["stocks"])],"percents":[float(end[0]["percent"]),float(end[1]["percent"])],**budget}
    finally:env.close()

def train(net,rows,reference,epochs=60):
    x=torch.as_tensor(np.stack([r[0] for r in rows])); pi=torch.as_tensor(np.stack([r[1] for r in rows]),dtype=torch.float32); z=torch.tensor([r[2] for r in rows])
    opt=torch.optim.Adam(net.parameters(),lr=2e-3)
    for _ in range(epochs):
        logits,v=net(x); ce=-(pi*logits.log_softmax(-1)).sum(-1).mean(); val=F.mse_loss(v,z); ent=-(logits.softmax(-1)*logits.log_softmax(-1)).sum(-1).mean()
        with torch.no_grad(): ref=reference(x)[0].softmax(-1)
        kl=(logits.softmax(-1)*(logits.log_softmax(-1)-ref.clamp_min(1e-8).log())).sum(-1).mean()
        loss=ce+val-.01*ent+.02*kl; opt.zero_grad(); loss.backward(); opt.step()
    return {"examples":len(rows),"policy_ce":float(ce),"value_mse":float(val),"entropy":float(ent),"kl_reference":float(kl)}

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--source",type=Path,required=True); ap.add_argument("--out",type=Path,required=True); ap.add_argument("--sims",type=int,default=16)
    a=ap.parse_args(); a.out.mkdir(parents=True,exist_ok=False); torch.manual_seed(91001); np.random.seed(91001)
    net=Net(); net.policy.bias.data[MACROS.index("approach")]=1.; snapshots=[]; cycles=[]; dev=(91100,91101,91102,91103)
    initial=Net(); initial.load_state_dict(net.state_dict()); initial.eval()
    for cycle in range(2):
        before=Net(); before.load_state_dict(net.state_dict()); before.eval(); snapshots.append(before)
        rows=[]; games=[]
        for i,seed in enumerate(dev):
            r,g=episode(before,before,seed,(31,32)[i%2],a.source,"guided",a.sims,collect=True); rows+=r; games.append(g)
        stats=train(net,rows,before); net.eval(); path=a.out/f"snapshot_cycle{cycle+1}.pt"; torch.save(net.state_dict(),path)
        evaluations=[]; diagnostic_seeds=(92100+cycle*100,92101+cycle*100)
        for seed in diagnostic_seeds:
            for side in (0,1):
                for mode in ("policy","uniform","guided"):
                    cand,opp=(net,before) if side==0 else (before,net)
                    _,g=episode(cand,opp,seed,31 if seed%2==0 else 32,a.source,mode,a.sims)
                    g["candidate_side"]=side; g["candidate_value"]=g["value"] if side==0 else -g["value"]; evaluations.append(g)
        cycles.append({"cycle":cycle+1,"development":games,"train":stats,"diagnostic_seeds":list(diagnostic_seeds),
                       "evaluation":evaluations,"snapshot_sha256":sha(path)})
    final=[]; final_seeds=(93100,93101)
    for seed in final_seeds:
        for side in (0,1):
            for mode in ("policy","uniform","guided"):
                cand,opp=(net,initial) if side==0 else (initial,net)
                _,g=episode(cand,opp,seed,31 if seed%2==0 else 32,a.source,mode,a.sims)
                g["candidate_side"]=side; g["candidate_value"]=g["value"] if side==0 else -g["value"]; final.append(g)
    result={"schema":"fox_contact_expert_iteration_pilot.v1","method":"depth-2 root PUCT over simultaneous macro pairs; learned truncated leaf value",
      "macros":list(MACROS),"seeds":{"development":list(dev),"cycle_diagnostics":[c["diagnostic_seeds"] for c in cycles],
      "untouched_final":list(final_seeds)},"budget":{"sims":a.sims,"depth":2,"chunk":4,"native_steps_per_search":a.sims*8},
      "cycles":cycles,"final_evaluation":final,"runtime":{"platform":platform.platform(),"torch":torch.__version__},
      "limits":["first-stock or 900-frame truncated episodes, not full-game AlphaZero","policy-only has no search; uniform and guided searches are compute matched","no human or rival actions used as targets"]}
    (a.out/"result.json").write_text(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+"\n")
    print(json.dumps({"cycles":[{"train":c["train"],"eval_n":len(c["evaluation"])} for c in cycles]},sort_keys=True))
if __name__=="__main__":main()
