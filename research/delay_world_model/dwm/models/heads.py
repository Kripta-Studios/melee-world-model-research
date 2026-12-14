"""State supervision on actual transitions. The extra event has its own readout."""
import torch
from torch import nn
from torch.nn import functional as F
from dwm.data.leak import e1_module


def first_contact(rows):
    """Winner of first hitstun onset in (F,F+L]. Simultaneous first onsets excluded."""
    flag=rows[...,32]>.5
    starts=flag[:,1:] & ~flag[:,:-1]
    time=torch.arange(1,flag.shape[1],device=rows.device)[None,:,None]
    when=torch.where(starts,time,flag.shape[1]).amin(1)
    both=(when[:,0]==when[:,1]) & (when[:,0]<flag.shape[1])
    return (when.flip(1)<when).float(),~both


def fields_loss(parts,head,prev,nxt,scale,vocab,disc,change_weight,dead_max):
    """E1 targets and TwoHot, averaging the discrete loss over fields and players."""
    y=vocab.act(nxt[...,12])
    change=(prev[...,12]!=nxt[...,12]).float()
    ce=F.cross_entropy(parts[0].float().flatten(0,1),y.flatten(),reduction="none")
    action=(ce*(1+change_weight*change.flatten())).mean()
    cat=[]
    for (_,column,n,offset),logits in zip(disc,parts[1:-2],strict=True):
        labels=(nxt[...,column].long()+offset).clamp(0,n-1)
        cat.append(F.cross_entropy(logits.float().reshape(-1,n),labels.reshape(-1)))
    deltas=(nxt[...,:12]-prev[...,:12])/scale
    cont=head.twohot.loss(parts[-2],deltas)
    valid=torch.ones_like(cont)
    valid[...,:7]=(nxt[...,12]>dead_max).float()[...,None]
    continuous=(cont*valid).sum()/valid.sum().clamp_min(1)
    return action+torch.stack(cat).mean()+continuous


class Fields(nn.Module):
    def __init__(self,width,n_act,config,stats):
        super().__init__()
        md=e1_module("models")
        self.disc=md.MODEL_DISC
        self.events=e1_module("data").event_labels
        c=config["heads"]
        self.dead_max=config["mask"]["dead_max_action"]
        self.change=c["change_weight"]
        self.state=md.StateHeads(width,n_act,cont_head="twohot",n_bins=c["bins"])
        if self.state.twohot.n!=41 or self.state.twohot.bins[-1].item()!=c["symlog_limit"]:
            raise ValueError("unexpected symlog grid")
        self.register_buffer("dsd",torch.tensor(stats["dsd"],dtype=torch.float32))
        self.contact=nn.Linear(width,2)

    def forward(self,x,prev,nxt,vocab):
        parts=self.state(x)
        state=fields_loss(parts,self.state,prev,nxt,self.dsd,vocab,self.disc,self.change,self.dead_max)
        binary=F.binary_cross_entropy_with_logits(parts[-1].float(),self.events(prev,nxt),reduction="none")
        truth,valid=first_contact(torch.stack([prev,nxt],dim=1))
        extra=F.binary_cross_entropy_with_logits(self.contact(x).float(),truth,reduction="none")
        event=(binary.sum()+(extra*valid[:,None]).sum())/(binary.numel()+2*valid.sum())
        target=vocab.act(nxt[...,12])
        acc=(parts[0].argmax(-1)==target).float().mean()
        repeat=(prev[...,12]==nxt[...,12]).float().mean()
        return state,event,dict(action_acc=acc,persistence=repeat,
                                simultaneous=(~valid).sum(),other_rate=(target==vocab.n_act-1).float().mean())


class Reconstruction(nn.Module):
    """Predict current fields from z_F with no identity bypass or detached path."""
    def __init__(self,width,n_act,config,stats):
        super().__init__()
        md=e1_module("models")
        self.disc=md.MODEL_DISC
        self.fields=md.StateHeads(width,n_act,cont_head="twohot",n_bins=config["heads"]["bins"])
        self.register_buffer("mu",torch.tensor(stats["mu"],dtype=torch.float32))
        self.register_buffer("sd",torch.tensor(stats["sd"],dtype=torch.float32))
        self.dead_max=config["mask"]["dead_max_action"]

    def forward(self,z,now,vocab):
        prior=torch.zeros_like(now)
        prior[...,:12]=self.mu
        return fields_loss(self.fields(z),self.fields,prior,now,self.sd,vocab,self.disc,0,self.dead_max)
