"""Shared numerical checks for DWM and the farm. No replay or checkpoint on import."""
from __future__ import annotations
import importlib
import os
from pathlib import Path
import sys
import types
import numpy as np
import torch

from dwm.models.students import Student,VARIANTS,arena_path,verify_opponent,load_student,new_arena
from dwm.models.students import extras_for_spec
from dwm.models.structured import FIELDS
from dwm.data.windows import ArrayBlock,Selection,sample_windows,model_inputs
from dwm.data.faynt_inputs import to_tensors


def tiny_policy(*,residual_mode="full_attnres"):
    """New random policy from the actual native source. No weight file or hub call."""
    package = "dwm_tiny_native"
    if package not in sys.modules:
        module = types.ModuleType(package)
        module.__path__ = [str(arena_path())]
        sys.modules[package] = module
    api = importlib.import_module(package+".modeling_faynt")
    cfg = api.FayntConfig(model_config=dict(encoder_hidden_size=16,d_model=32,n_layers=2,
                   n_heads=2,n_kv_heads=1,head_dim=16,d_ff=64,controller_residual_size=32,
                   context_length=16,compute_dtype="float32",cache_dtype="float32",
                   residual_mode=residual_mode))
    return api.FayntModel(cfg).eval()


def independent(source):
    """Fresh HF config and policy, with an exact copy of the reference parameters."""
    replica = tiny_policy()
    replica.load_state_dict(source.state_dict(), strict=True)
    for (name,x),(other,y) in zip(source.named_parameters(),replica.named_parameters(),strict=True):
        assert name==other and torch.equal(x,y) and x.data_ptr()!=y.data_ptr()
    return replica


def fixture_info():
    return dict(train_index_sha="synthetic",stats=dict(mu=[0.]*12,sd=[1.]*12,dsd=[1.]*12),
                vocab=dict(actions=list(range(11,190)),sticks=[12960,13121],csticks=[12960]))


def aligned(n=6,t=3,device="cpu"):
    rng = np.random.default_rng(42)
    a = rng.normal(size=(90,2,61)).astype(np.float32)
    a[...,12] = rng.integers(11,50,(90,2))
    a[...,13] = rng.choice([-1,1],(90,2))
    a[...,14] = rng.integers(2,size=(90,2))
    a[...,15:18] = rng.integers(3,size=(90,2,3))
    a[...,18:26] = rng.integers(2,size=(90,2,8))
    a[...,26:30] = rng.integers(-80,81,size=(90,2,4))
    a[...,30:32] = rng.integers(0,141,size=(90,2,2))
    a[...,32] = rng.integers(2,size=(90,2))
    a[...,33:] = 0.
    a[...,33:40] = np.array([1.,0.,4.,14.,2.,3.,1.])
    d = np.resize([0,1,2,4,6,12],n)
    frames = np.arange(n)[:,None]*3+np.arange(t)+1
    sel = Selection(np.zeros(n*t,dtype=np.int64),frames.ravel(),np.repeat(np.arange(n)%2,t),np.repeat(d,t))
    b = sample_windows(ArrayBlock(a),None,n*t,selection=sel)
    extra = {k:v.reshape(n,t,*v.shape[1:]) for k,v in model_inputs(b).items()}
    assert set(extra)==set(FIELDS)
    return to_tensors(extra,device)


def uncertainties(d):
    return dict(D=d,anim_entropy=torch.full((*d.shape,2),.6,device=d.device),
                p_event=torch.full((*d.shape,2,4),.15,device=d.device))


def identical(a,b):
    assert set(a.logits)==set(b.logits)=={"buttons","main_stick"}
    for k in a.logits:
        assert torch.equal(a.logits[k],b.logits[k]),k
    assert torch.equal(a.hidden_states,b.hidden_states)


def legal_options(name):
    if name=="P":
        return {"unc":"1","arm":"M"}
    if name=="CM" or name.startswith("CQ"):
        out = {"dcode":"1","own":"1"}
        if name.startswith("CQ"):
            out["queue"] = "pad" if name.endswith("pad") else "full"
        return out
    return {}


@torch.no_grad()
def verify_initial(reference,create,info,device,*,folder=None,cached=False):
    """Use actual native inference paths, including cache update and teacher forcing."""
    torch.set_num_threads(1)
    reference = reference.eval()
    b,t = 6,3
    x = aligned(b,t,device)
    game = reference.example_inputs(b,t,device=device)["game_state_t"]
    game.p1.x.add_(torch.arange(t,device=device))
    game.p1.action[:,1] = 15
    verify_opponent(reference,game,game.p0.controller)
    state = reference.example_inputs(b,None,device=device)["game_state_t"]
    valid = torch.ones(b,t,device=device,dtype=torch.bool)
    expected = reference(game,game.p0.controller,controller_t_plus_1=game.p0.controller,
                         padding_mask=valid,valid_position_mask=valid,return_dict=True)
    for name in VARIANTS:
        extra = uncertainties(x["D"]) if name=="P" else x
        policy = Student(create(),name,info).to(device).eval()
        assert policy.parameters_by_module()["frozen"]>0
        for active in (False,True):
            result = policy(game,extra,target=game.p0.controller,valid=valid,enabled=active)
            identical(expected,result)
            assert torch.equal(expected.loss,result.loss)
        if folder is not None:
            out = folder/name
            policy.save(out)
            policy = load_student(out,device=device,expected=name)
            plain = new_arena(device,out)
            assert extras_for_spec(plain,out,{}) is None
            original = plain(game,game.p0.controller,controller_t_plus_1=game.p0.controller,
                             padding_mask=valid,valid_position_mask=valid,return_dict=True)
            identical(expected,original)
            loaded = extras_for_spec(plain,out,legal_options(name))
            assert (loaded is None)==(name in ("C0","CD2","CD6","CD12"))
            if loaded is not None:
                assert loaded.variant==name
                policy = loaded
            identical(expected,policy(game,extra,target=game.p0.controller,valid=valid))
        if cached:
            truth = reference.init_cache(b,device=device)
            cache = policy.native.init_cache(b,device=device)
            memory = None
            for i in range(t):
                reset = torch.arange(b,device=device)%3==i
                one = {k:v[:,i] for k,v in extra.items()}
                orig = reference.step(state,state.p0.controller,cache=truth,reset_mask=reset,sample=False)
                result,memory = policy.step(state,one,cache,reset,previous=memory,sample=False)
                identical(orig,result)
                assert torch.equal(orig.labels.buttons,result.labels.buttons)
                assert torch.equal(orig.labels.main_stick,result.labels.main_stick)
                assert torch.equal(truth.valid_length,cache.valid_length)
    return len(VARIANTS)


def real_identity(*,folder=None,cached=False):
    from dwm.registry.runtime import preflight
    preflight()
    from dwm.eval.probes import read_stats
    from dwm.data.leak import Catalog
    info = read_stats("train",Catalog().selection("train"))
    assert len(info["vocab"]["actions"])==179
    return verify_initial(new_arena("cuda"),lambda:new_arena("cuda"),info,"cuda",folder=folder,cached=cached)
