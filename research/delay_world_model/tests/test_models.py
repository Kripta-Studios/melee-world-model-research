"""F1 loss contracts and independent gradient paths."""
import json
import os
from pathlib import Path
import pytest


def test_regularizers_and_targets():
    import torch
    from encoder_cases import setup,recipe
    from dwm.models.regularizers import Target,Prior
    from dwm.data.leak import authority
    model,(rows,mask,stage),_=setup()
    # The A3 reference fixes x and directions by drawing them consecutively.
    path=Path(authority().REPO)/"evidence/A3/checks/sigreg_checks_result.json"
    reference=json.loads(path.read_bytes())["C2_equivalence"]["lewm"]
    assert abs(reference-1.09178)<1.e-5
    cfg=recipe("sig")
    prior=Prior(cfg["regularizer"])
    torch.manual_seed(0)
    x=torch.randn(256,192,requires_grad=True)
    score=prior(x)
    assert score.item()==pytest.approx(reference,abs=1.e-5,rel=0)
    score.backward()
    assert x.grad.abs().sum()>0
    sample=torch.arange(40,dtype=torch.float32).reshape(10,4)/22.
    cov=torch.cov(sample.T)
    expected=(1-(cov.diag()+1e-4).sqrt()).relu().mean()+.04*(
             cov.square().sum()-cov.diag().square().sum())/4
    params=recipe("inv")["regularizer"]
    assert (params["variance"],params["covariance"])==(1.,.04)
    torch.testing.assert_close(Prior(params)(sample),expected)
    only_var=Prior(dict(params,variance=2.,covariance=0.))(sample)
    torch.testing.assert_close(only_var,2*(1-(cov.diag()+1e-4).sqrt()).relu().mean())
    assert Prior(dict(params,kind="none"))(sample)==0
    for use_ema in (False,True):
        for stop in (False,True):
            g=dict(cfg["gradients"],ema=use_ema,stop_gradient=stop)
            target=Target(model.encoder,g)
            target.train()
            win,history=rows[:,1:17],mask[:,1:17]
            live=model.encoder.encode_last(win,history,stage)
            pred=target(live,win,history,stage)
            assert pred.requires_grad==(not use_ema and not stop)
            anchor=model.encoder.encode_last(rows[:,:16],mask[:,:16],stage)
            (anchor-pred).square().mean().backward()
            if use_ema:
                assert not target.ema.training
                assert all(p.grad is None and not p.requires_grad for p in target.ema.parameters())
                dst=next(target.ema.parameters())
                prev=dst.clone()
                with torch.no_grad():
                    next(model.encoder.parameters()).add_(1.)
                target.update(model.encoder)
                expected=g["ema_tau"]*prev+(1-g["ema_tau"])*next(model.encoder.parameters())
                torch.testing.assert_close(dst,expected)
                assert not torch.equal(prev,dst)
            else:
                assert target.ema is None


def test_encoder_treatment_and_losses():
    import torch
    from encoder_cases import setup,VARIANTS
    from dwm.models.encoders import count_modules
    from dwm.eval.probes import weight_digest
    common={}
    for name in VARIANTS:
        model,batch,shift=setup(name)
        info=count_modules(model)
        assert info["latent_dim"]==(64 if name.endswith("64") else 128)
        key=info["latent_dim"]
        digest=weight_digest(model.encoder)
        assert common.setdefault(key,digest)==digest
        if name.startswith("rnd"):
            assert info["total"]["trainable"]==0 and info["total"]["frozen"]>0
            with pytest.raises(ValueError):
                model(*batch)
            continue
        assert info["modules"]["first_contact"]["trainable"]==2*(1+key)
        assert bool(shift)==(name=="invperm")
        loss,parts,stats=model(*batch,shift=shift)
        active={"state","events"}
        if name!="sup64":
            active.update(["regularizer","latent"])
            if name!="noinv":
                active.add("inverse")
            if name=="rec":
                active.add("reconstruction")
        assert set(parts)==active
        assert torch.isfinite(loss) and all(torch.isfinite(v) for v in stats.values())
        if name=="rec":
            g,=torch.autograd.grad(parts["reconstruction"],model.encoder.base.feat.emb.weight,retain_graph=True)
            assert g.abs().sum()>0
        loss.backward()
        assert model.encoder.base.feat.emb.weight.grad.abs().sum()>0
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


def test_encoder_k4_only_changes_jepa_target():
    import torch
    from encoder_cases import setup
    m1,b1,_=setup("inv")
    m4,b4,_=setup("inv_k4")
    assert all(torch.equal(x,y) for x,y in zip(b1,b4))
    assert m1.state_dict().keys()==m4.state_dict().keys()
    assert all(torch.equal(v,m4.state_dict()[k]) for k,v in m1.state_dict().items())
    def evaluate(model,batch):
        return model(*batch)[1]
    with torch.no_grad():
        a,b=evaluate(m1,b1),evaluate(m4,b4)
        torch.testing.assert_close({k:a[k] for k in a if k!="latent"},
                                   {k:b[k] for k in b if k!="latent"})
        extra=b4[0].clone()
        extra[:,19,:,:12]+=4.
        perturbed=evaluate(m4,(extra,*b4[1:]))
        assert not torch.equal(b["latent"],perturbed["latent"])
        for k in b:
            if k!="latent":
                assert torch.equal(b[k],perturbed[k])
        for k,v in evaluate(m1,(extra,*b1[1:])).items():
            assert torch.equal(v,a[k])


def test_encoder_first_contact_mask():
    import torch
    from dwm.models.heads import first_contact
    x=torch.zeros((5,4,2,61))
    x[0,1,1,32]=1
    x[0,2,0,32]=1
    x[1,2,0,32]=1
    x[2,1,:,32]=1
    x[4,:3,1,32]=1
    labels,valid=first_contact(x)
    assert labels.tolist()==[[1,0],[0,1],[0,0],[0,0],[0,0]]
    assert valid.tolist()==[True,True,False,True,True]
