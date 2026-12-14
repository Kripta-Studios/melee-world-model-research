"""Training-only one-frame inverse dynamics, with the original E1 controller codec."""
import torch
from torch import nn
from dwm.data.leak import e1_module


class InverseHead(nn.Module):
    def __init__(self,width,hidden,vocab):
        super().__init__()
        md=e1_module("models")
        self.hidden=md.mlp(2*width,hidden,hidden,depth=1)
        self.heads=nn.ModuleList(md.CtrlHeads(hidden,vocab.n_st,vocab.n_cs,1) for _ in range(2))
        self.q_targets=e1_module("data").q_targets

    def forward(self,source,following):
        features=self.hidden(torch.cat([source,following],-1))
        return tuple(head(features) for head in self.heads)

    def loss(self, source, following, labels, vocab, shift=0):
        """Pass original bits and stick cells only as labels. No analog-trigger loss."""
        if shift and (len(labels)<2 or not 1<=shift<len(labels)):
            raise ValueError("the control requires a fixed-point-free permutation")
        labels=labels.detach().roll(shift,dims=0) if shift else labels.detach()
        outputs=self(source,following)
        return torch.stack([head.loss(out,0,*self.q_targets(labels,vocab,p))
                            for p,(head,out) in enumerate(zip(self.heads,outputs))]).mean()
