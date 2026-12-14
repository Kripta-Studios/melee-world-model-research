"""Regularization and target semantics are orthogonal choices."""
from copy import deepcopy
import torch
from torch import nn
from dwm.data.leak import e1_module


def vicreg(z, *, variance, covariance, eps, std_floor):
    if z.ndim!=2 or len(z)<2:
        raise ValueError("VICReg requires at least two codes")
    x=z.float()
    centered=x-x.mean(0)
    cov=centered.T@centered/(len(x)-1)
    diag=cov.diagonal()
    penalty=torch.relu(std_floor-(diag+eps).sqrt()).mean()
    cross=cov.masked_fill(torch.eye(len(diag),device=z.device,dtype=torch.bool),0).square().sum()/len(diag)
    return variance*penalty+covariance*cross


class Prior(nn.Module):
    def __init__(self,cfg):
        super().__init__()
        self.kind=cfg["kind"]
        self.kw={k:cfg[k] for k in ("variance","covariance","eps","std_floor")}
        if self.kind=="sigreg":
            self.sig=e1_module("models").LW.SIGReg(knots=cfg["knots"],num_proj=cfg["projections"])
        elif self.kind not in ("vicreg","none"):
            raise ValueError("unknown regularizer")

    def forward(self,z):
        with torch.autocast(device_type=z.device.type,enabled=False):
            if self.kind=="vicreg":
                return vicreg(z,**self.kw)
            if self.kind=="sigreg":
                return self.sig(z.float().unsqueeze(0))
            return z.sum()*0.


class Target(nn.Module):
    """The inverse always uses live codes. Only the JEPA target can be detached."""
    def __init__(self,source,gradients):
        super().__init__()
        self.stop_gradient=gradients["stop_gradient"]
        self.tau=gradients["ema_tau"]
        self.ema=deepcopy(source).requires_grad_(False).eval() if gradients["ema"] else None
        if not 0<self.tau<1:
            raise ValueError("invalid EMA factor")

    def train(self,mode=True):
        super().train(mode)
        if self.ema is not None:
            self.ema.eval()
        return self

    def forward(self,live,rows,history_mask,stage):
        if self.ema is not None:
            with torch.no_grad():
                return self.ema.encode_last(rows,history_mask,stage)
        return live.detach() if self.stop_gradient else live

    @torch.no_grad()
    def update(self,model):
        if self.ema is not None:
            for target,current in zip(self.ema.parameters(),model.parameters(),strict=True):
                target.lerp_(current,1-self.tau)
            for target,current in zip(self.ema.buffers(),model.buffers(),strict=True):
                target.copy_(current)
