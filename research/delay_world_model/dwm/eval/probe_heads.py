"""Independent frozen-representation readouts with paired, game-level uncertainty."""
from collections import defaultdict
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class IndependentAffine(nn.Module):
    """Vectorize a set of separate heads that share only their initialization."""
    def __init__(self, tasks, n_in, n_out):
        super().__init__()
        init = nn.Linear(n_in, n_out)
        self.w = nn.Parameter(init.weight.detach().T.unsqueeze(0).repeat(tasks,1,1))
        self.b = nn.Parameter(init.bias.detach().reshape(1,1,-1).repeat(tasks,1,1))

    def forward(self, x):
        return torch.baddbmm(self.b, x, self.w)


def standardized(train, valid):
    center = train.mean(0)
    scale = train.std(0,correction=0).clamp_min(1e-6)
    return (train-center)/scale, (valid-center)/scale


def fit_predict(train, valid, labels, classes, head, cfg):
    """Each target is fitted on train. No validation labels enter this function."""
    if head not in ("mlp","linear") or classes < 0:
        raise ValueError("unsupported probe")
    train,valid = (torch.as_tensor(x,dtype=torch.float32).detach() for x in (train,valid))
    if (train.ndim!=2 or valid.ndim!=2 or len(train)<1 or len(valid)<1 or
            train.shape[1]!=valid.shape[1] or labels.ndim!=2 or labels.shape[1]!=len(train)):
        raise ValueError("invalid probe data")
    tasks, width = len(labels),train.shape[1]
    if not torch.isfinite(train).all() or not torch.isfinite(valid).all() or not np.isfinite(labels).all():
        raise ValueError("nonfinite probe data")
    train,valid=standardized(train,valid)
    seed=cfg["seed"]
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(seed)
        if head=="linear":
            model=IndependentAffine(tasks,width,classes or 1)
        else:
            model=nn.Sequential(IndependentAffine(tasks,width,cfg["hidden"]),nn.GELU(),
                                IndependentAffine(tasks,cfg["hidden"],classes or 1))
    device=torch.device(cfg["device"])
    model=model.to(device)
    train,valid=train.to(device),valid.to(device)
    labels=torch.as_tensor(labels,device=device)
    if classes:
        if not (labels==labels.long()).all() or labels.min()<0 or labels.max()>=classes:
            raise ValueError("invalid categorical target")
        labels=labels.long()
    else:
        labels=labels.float()
        center=labels.mean(1,keepdim=True)
        scale=labels.std(1,correction=0,keepdim=True).clamp_min(1e-6)
        labels=(labels-center)/scale
    optimizer=torch.optim.AdamW(model.parameters(),lr=cfg["lr"],weight_decay=cfg["weight_decay"])
    rng=np.random.default_rng(seed)
    order=torch.as_tensor(rng.integers(len(train),size=(cfg["steps"],cfg["batch"])),device=device)
    model.train()
    for idx in order:
        x=train.index_select(0,idx).unsqueeze(0).expand(tasks,-1,-1)
        y=labels.index_select(1,idx)
        out=model(x)
        if classes:
            loss=F.cross_entropy(out.flatten(0,1),y.reshape(-1),reduction="sum")/idx.numel()
        else:
            loss=(out[:,:,0]-y).square().mean(1).sum()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    if not torch.isfinite(loss):
        raise FloatingPointError("nonfinite final training loss")
    model.eval()
    with torch.no_grad():
        raw=torch.cat([model(x[None].expand(tasks,-1,-1)) for x in valid.split(512)],1)
        predictions=raw.softmax(-1) if classes else raw[...,0]*scale+center
        if not torch.isfinite(predictions).all():
            raise FloatingPointError("nonfinite predictions")
        return predictions.float().cpu().numpy()


def bootstrap_weights(n_games, cfg):
    """One draw of a game resamples all of its anchors, roles, fields and models."""
    if n_games<2 or cfg["unit"]!="game":
        raise ValueError("need independent games")
    count=cfg["replicates"]
    sampled=np.random.default_rng(cfg["seed"]).integers(n_games,size=(count,n_games))
    key=sampled+n_games*np.arange(count)[:,None]
    return np.bincount(key.ravel(),minlength=count*n_games).reshape(count,n_games).astype(np.float64)


def grouped(y_train, y, pred, game, classes=0, other=False):
    """Additive per-game statistics, in the unstandardized target's units."""
    game=np.asarray(game)
    if (y.ndim!=1 or y.shape!=game.shape or len(pred)!=len(y) or
            not np.array_equal(np.unique(game),np.arange(game.max()+1))):
        raise ValueError("invalid game aggregation")
    one=np.ones(len(y))
    unseen=~np.isin(y,np.unique(y_train)) if classes else np.zeros(len(y),bool)
    cols={"n":one}
    if classes:
        if (pred.shape!=(len(y),classes) or (y<0).any() or (y>=classes).any()
                or not np.allclose(pred.sum(1),1,atol=2e-6)):
            raise ValueError("invalid class probabilities")
        labels=y.astype(np.int64)
        truth=np.eye(classes)[labels]
        marginal=np.bincount(y_train.astype(np.int64),minlength=classes)/len(y_train)
        extra=(labels==classes-1) if other else np.zeros(len(y),bool)
        correct=pred.argmax(1)==labels
        cols.update(correct=correct, known=~extra, correct_known=correct & ~extra,
                    other=extra, unseen=unseen, loss=((pred-truth)**2).sum(1),
                    base_loss=((marginal-truth)**2).sum(1))
    else:
        y=y.astype(np.float64)
        error=pred.astype(np.float64)-y
        cols.update(abs_error=np.abs(error),loss=error**2,base_loss=(y-y_train.mean(dtype=np.float64))**2,
                    y=y,y2=y**2)
    return {k:np.bincount(game,weights=v).astype(np.float64) for k,v in cols.items()}


def ratio(num,den):
    return np.divide(num,den,out=np.full_like(num,np.nan,dtype=float),where=den>0)


def metrics(sums):
    n=sums["n"]
    res={"skill":1-ratio(sums["loss"],sums["base_loss"])}
    if "correct" in sums:
        res.update(accuracy=ratio(sums["correct"],n),
                   accuracy_known=ratio(sums["correct_known"],sums["known"]),
                   brier=ratio(sums["loss"],n), other_rate=ratio(sums["other"],n),
                   unseen_rate=ratio(sums["unseen"],n))
    else:
        var=sums["y2"]-sums["y"]**2/n
        res.update(r2=1-ratio(sums["loss"],var),mae=ratio(sums["abs_error"],n),
                   rmse=np.sqrt(ratio(sums["loss"],n)))
    return res


def interval(value, samples, confidence=.95):
    ok=np.isfinite(samples)
    a=(1-confidence)/2
    bounds=(np.quantile(samples[ok],[a,1-a]).tolist() if np.isfinite(value) and ok.any() else None)
    return dict(value=float(value) if np.isfinite(value) else None, ci95=bounds,
                valid=int(ok.sum()), undefined=int((~ok).sum()))


def summarize(group, weights):
    keys=list(group)
    values=np.stack([group[k] for k in keys],axis=1)
    if values.shape[0]!=weights.shape[1] or not np.isfinite(values).all():
        raise ValueError("group or bootstrap length mismatch")
    stats=metrics(dict(zip(keys,values.sum(0))))
    repl=metrics(dict(zip(keys,(weights@values).T)))
    return {k:interval(v,repl[k]) for k,v in stats.items()}


def paired_difference(first,second,weights,metric):
    def calc(group):
        keys=list(group)
        values=np.stack([group[k] for k in keys],axis=1)
        point=metrics(dict(zip(keys,values.sum(0))))[metric]
        samples=metrics(dict(zip(keys,(weights@values).T)))[metric]
        return point,samples
    p,x=calc(first)
    q,y=calc(second)
    return interval(p-q,x-y)


def evaluate_readouts(train,valid,y_train,y_valid,game,classes,head,cfg,weights):
    """Targets are keyed by (field, role). No weights are shared across targets."""
    by_width=defaultdict(list)
    for field,role in y_train:
        by_width[classes[field]].append((field,role))
    for k,jobs in by_width.items():
        limit=cfg["max_tasks_per_group"]
        for first in range(0,len(jobs),limit):
            local=jobs[first:first+limit]
            truths=np.stack([y_train[key] for key in local])
            predictions=fit_predict(train,valid,truths,k,head,cfg)
            for key,output in zip(local,predictions):
                stats=grouped(y_train[key],y_valid[key],output,game,k,key[0]=="action")
                values=summarize(stats,weights)
                count=int((y_train[key]==k-1).sum()) if key[0]=="action" else None
                yield key,values,stats,count
