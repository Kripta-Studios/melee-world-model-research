#!/usr/bin/env python3
"""E1: contrastive dynamics representations for natural continuation ranking."""
from __future__ import annotations
import argparse,copy,hashlib,json,math,platform,time,sys
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE=Path(__file__).resolve(); EI=HERE.parents[1]/"expert_iteration";sys.path.insert(0,str(EI))
from pilot_v3 import NetV3,N_ACTIONS,bare_macro,pv
from pilot_v4 import open_root,specs,draw
from v3_repertoire import features_v3
from pilot import reward


class Ranker(nn.Module):
    def __init__(self):
        super().__init__();self.encoder=nn.Sequential(nn.Linear(22,96),nn.Tanh(),nn.Linear(96,64))
        self.action=nn.Embedding(N_ACTIONS,24);self.predict=nn.Sequential(nn.Linear(88,96),nn.ReLU(),nn.Linear(96,64))
        self.head=nn.Sequential(nn.Linear(88,96),nn.ReLU(),nn.Linear(96,2))
    def latent(self,x):return F.normalize(self.encoder(x),dim=-1)
    def joined(self,x,a):return torch.cat((self.latent(x),self.action(a)),dim=-1)
    def forward(self,x,a):return self.head(self.joined(x,a))


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def branch(raw,workspace,root,candidate,opponent,side,stage,first,u,decisions=10):
    raw.rollback(0,workspace)
    if raw.t>=raw.length:raw.reset_cursor()
    raw.observe();next_x=None;censored=False
    for d in range(decisions):
        slots=raw.current_frame[0]["slots"][:2]
        own=first if d==0 else int(np.argmax(pv(candidate,features_v3(slots,side,stage))[0]))
        op,_=pv(opponent,features_v3(slots,1-side,stage));other=draw(op,u[d]);a,b=(own,other) if side==0 else (other,own)
        bare_macro(raw,a,b,stage)
        if d==2:next_x=features_v3(raw.current_frame[0]["slots"][:2],side,stage).copy()
        end=raw.current_frame[0]["slots"][:2]
        if int(end[0]["stocks"])<int(root[0]["stocks"]) or int(end[1]["stocks"])<int(root[1]["stocks"]):
            if d<2:censored=True
            break
    end=raw.current_frame[0]["slots"][:2]
    if next_x is None:next_x=features_v3(end,side,stage).copy()
    took=int(end[1-side]["stocks"])<int(root[1-side]["stocks"]);lost=int(end[side]["stocks"])<int(root[side]["stocks"])
    return float(reward(root,end,side)),float(took and not lost),next_x,censored


def root_record(initial,opponent,spec,source,branches,seed):
    env=open_root(initial,opponent,spec,source);raw=env.env
    try:
        root=raw.current_frame[0]["slots"][:2].copy();workspace=raw.checkpoint(0);x=features_v3(root,spec["side"],spec["stage"])
        rng=np.random.default_rng(seed);u=rng.random((branches,10));rewards=[];kos=[];nexts=[];censored=[]
        for action in range(N_ACTIONS):
            rr=[];kk=[];nn=[]
            for b in range(branches):
                r,k,n,c=branch(raw,workspace,root,initial,opponent,spec["side"],spec["stage"],action,u[b]);rr.append(r);kk.append(k);nn.append(n)
                if b==0:censored.append(bool(c))
            rewards.append(float(np.mean(rr)));kos.append(float(np.mean(kk)));nexts.append(nn[0].tolist())
        return {**spec,"x":x.tolist(),"reward":rewards,"ko":kos,"next":nexts,"next_censored":censored,
                "support":float(max(rewards)-min(rewards)),"root_gap":abs(float(root[1]["pos_x"])-float(root[0]["pos_x"]))}
    finally:env.close()


def dataset(initial,opponent,start,n,source,branches):
    return [root_record(initial,opponent,s,source,branches,s["seed"]+55000) for s in specs(start,n)]


def tensors(rows):
    x=[];a=[];nxt=[];r=[];k=[]
    for row in rows:
        for action in range(N_ACTIONS):
            x.append(row["x"]);a.append(action);nxt.append(row["next"][action]);r.append(row["reward"][action]);k.append(row["ko"][action])
    return (torch.tensor(np.asarray(x),dtype=torch.float32),torch.tensor(a),torch.tensor(np.asarray(nxt),dtype=torch.float32),
            torch.tensor(r,dtype=torch.float32),torch.tensor(k,dtype=torch.float32))


def pretrain(model,rows,steps=300,batch=256):
    x,a,nxt,_,_=tensors(rows);opt=torch.optim.Adam(model.parameters(),lr=2e-3);rng=np.random.default_rng(7);loss=0.
    for _ in range(steps):
        ix=torch.tensor(rng.integers(0,len(x),size=min(batch,len(x))))
        pred=F.normalize(model.predict(model.joined(x[ix],a[ix])),dim=-1)
        target=model.latent(nxt[ix]).detach();logits=pred@target.T/.12;labels=torch.arange(len(ix))
        loss=F.cross_entropy(logits,labels);opt.zero_grad();loss.backward();opt.step()
    return float(loss.detach())


def supervise(model,rows,steps=400):
    x,a,_,r,k=tensors(rows);opt=torch.optim.Adam(model.parameters(),lr=1.5e-3);loss=0.
    for _ in range(steps):
        out=model(x,a);loss=F.mse_loss(out[:,0],r)+.4*F.binary_cross_entropy_with_logits(out[:,1],k)
        opt.zero_grad();loss.backward();opt.step()
    return float(loss.detach())


def ranks(v):
    """Average ranks for exact ties (ascending, zero based)."""
    v=np.asarray(v);order=np.argsort(v,kind="stable");out=np.empty(len(v),float);i=0
    while i<len(v):
        j=i+1
        while j<len(v) and np.isclose(v[order[j]],v[order[i]],rtol=0,atol=1e-12):j+=1
        out[order[i:j]]=(i+j-1)/2;i=j
    return out


def evaluate(model,rows,initial):
    metrics=[]
    for row in rows:
        x=torch.tensor(row["x"],dtype=torch.float32).repeat(N_ACTIONS,1);a=torch.arange(N_ACTIONS)
        with torch.inference_mode():o=model(x,a);score=(o[:,0]+.25*o[:,1].sigmoid()).numpy()
        true=np.asarray(row["reward"])+.25*np.asarray(row["ko"]);choice=int(np.argmax(score));oracle=int(np.argmax(true))
        rx,ry=ranks(score),ranks(true);corr=float(np.corrcoef(rx,ry)[0,1]) if np.std(ry)>0 else 0.
        optimal=np.flatnonzero(np.isclose(true,true.max(),rtol=0,atol=1e-12))
        metrics.append({"seed":row["seed"],"choice":choice,"oracle_representative":oracle,"optimal_actions":optimal.tolist(),
                        "regret":float(true.max()-true[choice]),"top1":bool(choice in optimal),"rank_corr":corr,
                        "choice_reward":row["reward"][choice],"choice_stock_loss":row["ko"][choice]})
    return metrics


def evaluate_initial(rows,initial):
    out=[]
    for row in rows:
        p,_=pv(initial,np.asarray(row["x"],np.float32));true=np.asarray(row["reward"])+.25*np.asarray(row["ko"]);c=int(np.argmax(p));o=int(np.argmax(true))
        corr=float(np.corrcoef(ranks(p),ranks(true))[0,1]) if np.std(true)>0 else 0.
        optimal=np.flatnonzero(np.isclose(true,true.max(),rtol=0,atol=1e-12))
        out.append({"seed":row["seed"],"choice":c,"oracle_representative":o,"optimal_actions":optimal.tolist(),
                    "regret":float(true.max()-true[c]),"top1":bool(c in optimal),"rank_corr":corr,
                    "choice_reward":row["reward"][c],"choice_stock_loss":row["ko"][c]})
    return out


def full_game(initial,opponent,spec,source,choices,seed,max_decisions=300):
    env=open_root(initial,opponent,spec,source);raw=env.env
    try:
        root=raw.current_frame[0]["slots"][:2].copy();workspace=raw.checkpoint(0);u=np.random.default_rng(seed).random(max_decisions);rows={}
        for name,first in choices.items():
            raw.rollback(0,workspace)
            if raw.t>=raw.length:raw.reset_cursor()
            raw.observe();terminal="timeout"
            for d in range(max_decisions):
                slots=raw.current_frame[0]["slots"][:2];own=first if d==0 else int(np.argmax(pv(initial,features_v3(slots,spec["side"],spec["stage"]))[0]))
                op,_=pv(opponent,features_v3(slots,1-spec["side"],spec["stage"]));other=draw(op,u[d]);a,b=(own,other) if spec["side"]==0 else (other,own)
                bare_macro(raw,a,b,spec["stage"]);end=raw.current_frame[0]["slots"][:2]
                if int(end[0]["stocks"])==0 or int(end[1]["stocks"])==0:terminal="game";break
            end=raw.current_frame[0]["slots"][:2];me,op=spec["side"],1-spec["side"]
            win=int(end[op]["stocks"])==0 and int(end[me]["stocks"])>0
            rows[name]={"terminal":terminal,"win":bool(win),"stocks":[int(end[0]["stocks"]),int(end[1]["stocks"])],
                        "value":float(reward(root,end,spec["side"]))}
        return {**spec,"arms":rows}
    finally:env.close()


def summarize(rows):
    return {"n":len(rows),"top1":sum(r["top1"] for r in rows),"mean_regret":float(np.mean([r["regret"] for r in rows])),
            "mean_rank_corr":float(np.mean([r["rank_corr"] for r in rows])),"mean_reward":float(np.mean([r["choice_reward"] for r in rows])),
            "mean_stock_loss":float(np.mean([r["choice_stock_loss"] for r in rows]))}


def main():
    p=argparse.ArgumentParser();p.add_argument("--source",type=Path,required=True);p.add_argument("--initial",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--pretrain-n",type=int,default=64);p.add_argument("--train-n",type=int,default=64);p.add_argument("--natural-n",type=int,default=32);p.add_argument("--support-pool",type=int,default=64);p.add_argument("--branches",type=int,default=4);p.add_argument("--full-n",type=int,default=16);a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False);started=time.perf_counter();torch.manual_seed(103001);np.random.seed(103001)
    initial=NetV3();initial.load_state_dict(torch.load(a.initial,weights_only=True));initial.eval();opponent=copy.deepcopy(initial).eval()
    pre=dataset(initial,opponent,101000,a.pretrain_n,a.source,2);train_rows=dataset(initial,opponent,101500,a.train_n,a.source,a.branches)
    natural=dataset(initial,opponent,102000,a.natural_n,a.source,8);support_pool=dataset(initial,opponent,102200,a.support_pool,a.source,8)
    support=[r for r in support_pool if r["support"]>=.05]
    template=Ranker();dyn=copy.deepcopy(template);nodyn=copy.deepcopy(template)
    pre_loss=pretrain(dyn,pre);dyn_loss=supervise(dyn,train_rows);nodyn_loss=supervise(nodyn,train_rows)
    evaluations={}
    for split,rows in (("natural",natural),("support",support)):
        evaluations[split]={"dynamics":evaluate(dyn,rows,initial),"no_dynamics":evaluate(nodyn,rows,initial),"initial_policy":evaluate_initial(rows,initial)}
        evaluations[split]["summary"]={k:summarize(v) for k,v in evaluations[split].items() if k!="summary"}
    games=[]
    for i,row in enumerate(natural[:a.full_n]):
        choices={name:evaluations["natural"][name][i]["choice"] for name in ("dynamics","no_dynamics","initial_policy")}
        spec={k:row[k] for k in ("seed","stage","side","step")};games.append(full_game(initial,opponent,spec,a.source,choices,row["seed"]+88000))
    torch.save(dyn.state_dict(),a.out/"dynamics.pt");torch.save(nodyn.state_dict(),a.out/"no_dynamics.pt")
    result={"schema":"fox_contact_e1_representation.v1","method":"contrastive 36f dynamics pretraining; supervised 120f reward/KO ranking",
      "seeds":{"pretrain":list(range(101000,101000+a.pretrain_n)),"train":list(range(101500,101500+a.train_n)),
               "natural":list(range(102000,102000+a.natural_n)),"support_pool":list(range(102200,102200+a.support_pool))},
      "counts":{"pretrain":len(pre),"train":len(train_rows),"natural":len(natural),"support_pool":len(support_pool),"support_eligible":len(support),"full_games":len(games)},
      "branches":{"pretrain":2,"train":a.branches,"test":8},"losses":{"pretrain":pre_loss,"dynamics_supervised":dyn_loss,"no_dynamics_supervised":nodyn_loss},
      "evaluations":evaluations,"full_games":games,"runtime":{"platform":platform.platform(),"torch":torch.__version__,"wall_seconds":time.perf_counter()-started},
      "limits":["120f proxy uses shared opponent quantiles","support test conditioned only on oracle reward range>=.05","full game changes first macro only; continuation is frozen initial policy"]}
    (a.out/"result.json").write_text(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+"\n")
    print(json.dumps({"wall":result["runtime"]["wall_seconds"],"support":len(support),"summaries":{s:evaluations[s]["summary"] for s in evaluations}},sort_keys=True))
if __name__=="__main__":main()
