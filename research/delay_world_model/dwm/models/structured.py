"""The same causal input and structured representation for REP-S and CQ-full."""
from __future__ import annotations
from dataclasses import dataclass
import torch
from torch import nn
from torch.nn import functional as F
from dwm.data.leak import e1_module
from dwm.data.windows import model_inputs

FIELDS = ("win61","history_mask","stage","own_queue","queue_mask","D")
CONTROL_SCHEMA = "ctrl15_raw_visible"


def _expect(expr,reason):
    if not bool(expr):
        raise ValueError(reason)


def validate_queue(queue,mask,delay,*,schema):
    if schema!=CONTROL_SCHEMA:
        raise ValueError("the policy accepts raw controls only")
    if (queue.shape[:-1]!=mask.shape or queue.shape[-1]!=15 or mask.shape[:-1]!=delay.shape
            or queue.dtype!=torch.float32 or mask.dtype!=torch.bool or delay.dtype!=torch.long
            or mask.size(-1)>18 or len({v.device for v in (queue,mask,delay)})!=1):
        raise ValueError("invalid causal queue layout")
    _expect(((delay>=0)&(delay<=mask.shape[-1])).all(),"out of range delay")
    step = torch.arange(mask.shape[-1],device=mask.device)
    _expect((mask==(step<delay[...,None])).all(),"own controls must cover exactly the authorized delay")
    _expect((queue[...,14]==mask).all(),"inconsistent control visibility")
    raw = torch.where(mask[...,None],queue[...,:14],0.)
    _expect((raw==raw.round()).all() & torch.isfinite(raw).all(),"control must be on the input lattice")
    _expect(((raw[...,:8]>=0)&(raw[...,:8]<=1)).all() &
            (raw[...,8:12].abs()<=80).all() &
            ((raw[...,12:14]>=0)&(raw[...,12:14]<=140)).all(),"control outside raw lattice")


@dataclass(frozen=True)
class ModelBatch:
    win61:torch.Tensor
    history_mask:torch.Tensor
    stage:torch.Tensor
    own_queue:torch.Tensor
    queue_mask:torch.Tensor
    D:torch.Tensor
    opp_seq:torch.Tensor|None=None
    schema:str=CONTROL_SCHEMA

    @classmethod
    def from_inputs(cls,inputs,*,schema=CONTROL_SCHEMA):
        if set(inputs)!=set(FIELDS):
            raise ValueError("only the six causal fields may cross this boundary")
        return cls(**model_inputs(inputs),schema=schema)

    def inputs(self):
        return {k:getattr(self,k) for k in FIELDS}

    def checked(self):
        if self.opp_seq is not None:
            raise ValueError("opponent sequences are not an observation")
        m,x,s,d = self.history_mask,self.win61,self.stage,self.D
        if (d.ndim not in (1,2) or x.shape!=(*d.shape,16,2,61) or s.shape!=d.shape
                or m.shape!=(*d.shape,16) or s.dtype!=torch.long or m.dtype!=torch.bool
                or x.dtype!=torch.float32 or any(t.device!=d.device for t in (s,x,m))):
            raise ValueError("invalid structured window layout")
        _expect(m[...,-1].all() & ((s>=0)&(s<6)).all(),"missing F or unknown stage")
        validate_queue(self.own_queue,self.queue_mask,d,schema=self.schema)
        return self


def normalize_controls(queue,mask,delay,*,schema):
    validate_queue(queue,mask,delay,schema=schema)
    return normalized(queue,mask)


def normalized(queue,mask):
    """Call only after schema and lattice validation."""
    raw = torch.where(mask[...,None],queue,0.)
    return torch.cat((raw[...,:8],raw[...,8:12]/80.,raw[...,12:14]/140.,raw[...,14:]),-1)


class Categories(nn.Module):
    """Explicit categories. This projection belongs to the consumer and is trainable."""
    def __init__(self,n,dim):
        super().__init__()
        self.projection = nn.Linear(n,dim,bias=False)

    def forward(self,ids):
        return self.projection(F.one_hot(ids,self.projection.in_features).float())


class StructuredFields(nn.Module):
    """Current fields and a masked summary of the sixteen recorded states."""
    latent_dim = 0

    def __init__(self,info,width=128):
        super().__init__()
        v = e1_module("data").Vocab(info["vocab"])
        md = e1_module("models")
        stats = info["stats"]
        self.feat = md.Feat(v.n_act,v.a_lut,stats["mu"],stats["sd"],emb=32)
        self.feat.emb = Categories(v.n_act,32)
        self.n_act = v.n_act
        self.register_buffer("item_scale",torch.tensor([1.,1.,256.,100.,100.,20.,20.]))
        # Quantities are in E1 order. Applied controller fields are not state features.
        n = self.feat.dim*2+4*7+6
        self.frame = nn.Sequential(nn.Linear(n,width),nn.LayerNorm(width),nn.GELU())
        self.history = nn.GRUCell(width,width)
        self.rep_dim = width*2
        self.width = width

    def encode_last(self,win61,history_mask,stage):
        if win61.shape[-3:]!=(16,2,61):
            raise ValueError("sixteen structured states required")
        prefix = stage.shape
        mask = history_mask.reshape(-1,16)
        raw = win61.reshape(-1,16,2,61)
        x = torch.where(mask[...,None,None],raw,0.)
        players = self.feat(x[...,:33]).flatten(-2)
        items = x[:,:,0,33:].reshape(-1,16,4,7)
        items = torch.where(items[...,:1]>.5,items/self.item_scale,0.).flatten(-2)
        level = F.one_hot(stage.reshape(-1),6).float()[:,None,:].expand(-1,16,-1)
        features = self.frame(torch.cat([players,items,level],dim=-1))
        state = torch.zeros_like(features[:,0])
        for i in range(16):
            state = torch.where(mask[:,i,None],self.history(features[:,i],state),state)
        return torch.cat((features[:,-1],state),dim=-1).reshape(*prefix,self.rep_dim)


@dataclass(frozen=True)
class StructuredState:
    representation:torch.Tensor
    controls:torch.Tensor
    mask:torch.Tensor
    delay:torch.Tensor


class StructuredInput(nn.Module):
    """Real REP-S input path, also consumed by the CQ-full side network."""
    fields = FIELDS

    def __init__(self,info,width=128):
        super().__init__()
        self.state = StructuredFields(info,width)

    def forward(self,batch:ModelBatch):
        data = batch.checked()
        state = self.state.encode_last(data.win61,data.history_mask,data.stage)
        return StructuredState(state,normalized(data.own_queue,data.queue_mask),data.queue_mask,data.D)
