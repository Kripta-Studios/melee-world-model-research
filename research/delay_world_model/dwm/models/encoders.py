"""Causal one-frame latent encoders. F1 supervision is discarded at deployment."""
import torch
from torch import nn
from torch.nn import functional as F
from dwm.data.leak import e1_module
from dwm.models.heads import Fields, Reconstruction
from dwm.models.inverse import InverseHead
from dwm.models.regularizers import Prior, Target


class FrameEncoder(nn.Module):
    def __init__(self,cfg,vocab,stats):
        super().__init__()
        md=e1_module("models")
        c=cfg["encoder"]
        if (c["nc"]!=61 or c["hist"]!=16 or c["projector"]!="LayerNorm"
                or cfg["mask"]["controller_exclusion"]!=[18,32] or not cfg["mask"]["history"]):
            raise ValueError("invalid causal encoder configuration")
        self.hist=c["hist"]
        self.latent_dim=self.rep_dim=c["latent_dim"]
        feat=md.Feat(vocab.n_act,vocab.a_lut.cpu(),stats["mu"],stats["sd"],emb=c["act_emb"])
        self.base=md.Prereg16Encoder(feat,hist=self.hist,d=c["d"],D=self.rep_dim,
                                     depth=c["depth"],proj_hidden=c["projector_hidden"])
        self.base.projector=md.LW.MLP(c["d"],c["projector_hidden"],self.rep_dim,norm_fn=nn.LayerNorm)
        self.base.feat.emb.requires_grad_(c["train_embedding"])
        keep=torch.ones(61,dtype=torch.bool)
        keep[18:32]=False
        self.register_buffer("keep",keep,persistent=False)
        if not c["train"]:
            self.requires_grad_(False)
            self.eval()

    def encode_endpoint(self,win61,stage,*,history_mask=None):
        if (win61.ndim!=4 or win61.shape[1:]!=(16,2,61) or stage.shape!=(len(win61),)):
            raise ValueError("expected [batch,16,2,61] and one stage per window")
        mask=self.keep
        if history_mask is not None:
            if history_mask.dtype!=torch.bool or history_mask.shape!=win61.shape[:2]:
                raise ValueError("invalid history mask")
            mask=mask & history_mask[:,:,None,None]
        # Replace even nonfinite excluded columns. No controller enters Feat or the item path.
        clean=torch.where(mask,win61,0.)
        h=self.base.encode_frames(clean,stage)[:,-1]
        return h,self.base.projector(h)

    def encode_last(self,win61,history_mask,stage):
        return self.encode_endpoint(win61,stage,history_mask=history_mask)[1]

    def encode_targets(self,rows,history_mask,stage,steps):
        if not steps or min(steps)<1 or rows.shape[1]<self.hist+max(steps):
            raise ValueError("incomplete target support")
        return {i:self.encode_last(rows[:,i:i+self.hist],history_mask[:,i:i+self.hist],stage)
                for i in steps}

    def forward(self,win61,history_mask,stage):
        return self.encode_last(win61,history_mask,stage)


class EncoderObjective(nn.Module):
    """Common initialization order for all paired ablations and independent heads."""
    def __init__(self,cfg,normalization,device="cpu"):
        super().__init__()
        self.cfg=cfg
        self.vocab=e1_module("data").Vocab(normalization["vocab"],device=device)
        stats=normalization["stats"]
        self.encoder=FrameEncoder(cfg,self.vocab,stats)
        self.frozen=not cfg["encoder"]["train"]
        self.k=cfg["horizon"]["latent"]
        if self.k not in (1,4) or cfg["horizon"]["inverse"]!=1:
            raise ValueError("incorrect horizon")
        self.prior=Prior(cfg["regularizer"])
        if self.frozen:
            self.eval()
            return
        if not cfg["gradients"]["both_inverse"] or cfg["gradients"]["detach_reconstruction"]:
            raise ValueError("F1 requires a live reconstruction and two live inverse branches")
        c=cfg["heads"]
        d=self.encoder.rep_dim
        self.readout=Fields(d,self.vocab.n_act,cfg,stats)
        self.target=Target(self.encoder,cfg["gradients"])
        if cfg["weights"]["latent"]:
            md=e1_module("models")
            self.predictor=md.LW.ARPredictor(num_frames=1,depth=c["ar_depth"],heads=c["ar_heads"],
                            mlp_dim=c["ar_width"],input_dim=d,hidden_dim=d,output_dim=d,
                            dim_head=d//c["ar_heads"])
        if cfg["inverse"]["enabled"]:
            self.inverse=InverseHead(d,c["hidden"],self.vocab)
        if cfg["reconstruct"]:
            self.reconstruction=Reconstruction(d,self.vocab.n_act,cfg,stats)

    def loss_terms(self,rows,history_mask,stage,*,shift=0):
        """rows covers F-15..F+4. Future labels are never added to source features."""
        if self.frozen:
            raise ValueError("a random control has no optimizer")
        if rows.ndim!=4 or rows.shape[1:]!=(20,2,61) or history_mask.shape!=rows.shape[:2]:
            raise ValueError("expected aligned training windows")
        if bool(shift)!=bool(self.cfg["inverse"]["permuted"]):
            raise ValueError("wrong inverse permutation regime")
        steps=[0]
        if hasattr(self,"inverse"):
            steps.append(1)
        if hasattr(self,"predictor") and self.k not in steps:
            steps.append(self.k)
        windows=torch.cat([rows[:,i:i+16] for i in steps])
        masks=torch.cat([history_mask[:,i:i+16] for i in steps])
        zs=self.encoder.encode_last(windows,masks,stage.repeat(len(steps)))
        z=dict(zip(steps,zs.chunk(len(steps),0),strict=True))
        now,following=rows[:,15].detach(),rows[:,16].detach()
        state,events,metrics=self.readout(z[0],now,following,self.vocab)
        terms={"state":state,"events":events}
        if hasattr(self,"predictor"):
            a=z[0][:,None]
            predicted=self.predictor(a,torch.zeros_like(a))[:,0]
            target=self.target(z[self.k],rows[:,self.k:self.k+16],
                               history_mask[:,self.k:self.k+16],stage)
            terms["latent"]=F.mse_loss(F.layer_norm(predicted.float(),(self.encoder.rep_dim,)),
                                       F.layer_norm(target.float(),(self.encoder.rep_dim,)))
        if self.prior.kind!="none":
            terms["regularizer"]=self.prior(z[0])
        if hasattr(self,"inverse"):
            terms["inverse"]=self.inverse.loss(z[0],z[1],following,self.vocab,shift)
        if hasattr(self,"reconstruction"):
            terms["reconstruction"]=self.reconstruction(z[0],now,self.vocab)
        if set(terms)!={k for k,v in self.cfg["weights"].items() if v>0}:
            raise RuntimeError("active loss terms differ from the frozen recipe")
        return terms,metrics

    def forward(self,rows,history_mask,stage,*,shift=0):
        terms,metrics=self.loss_terms(rows,history_mask,stage,shift=shift)
        weighted={key:v*self.cfg["weights"][key] for key,v in terms.items()}
        return sum(weighted.values()),weighted,metrics


def count_modules(model):
    """No double counting. Report the first-contact head separately."""
    counts={}
    for name,p in model.named_parameters():
        key=name.split(".")[0]
        if name.startswith("readout.contact."):
            key="first_contact"
        elif name.startswith("readout.state."):
            key="state_heads"
        elif name.startswith("encoder.base.feat.emb."):
            key="animation_embedding"
        rec=counts.setdefault(key,dict(trainable=0,frozen=0))
        rec["trainable" if p.requires_grad else "frozen"]+=p.numel()
    totals={k:sum(v[k] for v in counts.values()) for k in ("trainable","frozen")}
    return dict(modules=counts,total=totals,latent_dim=model.encoder.latent_dim,
                rep_dim=model.encoder.rep_dim)
