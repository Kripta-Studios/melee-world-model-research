"""F4-01, structural controls with random policies, then separate Arena integration."""
import os
from pathlib import Path
import pytest


@pytest.mark.weights
def test_student_load_preserves_arena_contract(tmp_path):
    from student_cases import real_identity
    assert real_identity(folder=tmp_path)==9


def test_cq_full_and_wm_same_causal_fields():
    import torch
    from student_cases import aligned,fixture_info
    from dwm.models.students import SideNetwork
    from dwm.models.structured import FIELDS,ModelBatch,StructuredInput
    torch.manual_seed(0)
    torch.set_num_threads(1)
    raw = aligned()
    assert set(raw)=={"win61","history_mask","stage","own_queue","queue_mask","D"}
    assert tuple(FIELDS)==("win61","history_mask","stage","own_queue","queue_mask","D")
    b = ModelBatch.from_inputs(raw)
    assert b.win61.shape==(6,3,16,2,61)
    assert b.own_queue.shape==(6,3,12,15)
    assert b.history_mask.dtype==b.queue_mask.dtype==torch.bool
    assert not b.history_mask.all() and b.history_mask[...,-1].all()
    assert torch.equal(b.queue_mask.sum(-1),b.D)
    obs,results = {},{}
    def capture(name):
        def read(mod,args,value):
            assert name not in obs
            obs[name] = {k:v.clone() for k,v in args[0].inputs().items()}
            results[name] = value
        return read
    path = StructuredInput(fixture_info())
    side = SideNetwork(fixture_info(),32,128,False)
    side.inputs.load_state_dict(path.state_dict())
    assert path.fields==side.fields==side.inputs.fields==FIELDS
    h1 = path.register_forward_hook(capture("wm"))
    h2 = side.inputs.register_forward_hook(capture("cq"))
    out = path(b)
    value,_ = side(ModelBatch.from_inputs({k:v.clone() for k,v in raw.items()}))
    h1.remove()
    h2.remove()
    assert set(obs)=={"wm","cq"} and set(obs["wm"])==set(obs["cq"])==set(FIELDS)
    for k in FIELDS:
        assert torch.equal(obs["wm"][k],obs["cq"][k]) and torch.equal(raw[k],obs["wm"][k])
    assert torch.equal(results["wm"].controls,results["cq"].controls)
    assert torch.equal(results["wm"].representation,results["cq"].representation)
    assert out.representation.var()>0 and torch.equal(value,torch.zeros_like(value))
    assert path.state.n_act==180 and path.state.latent_dim==0
    assert not any(isinstance(m,torch.nn.Embedding) for m in path.modules())
    assert torch.equal(out.controls[...,8:12],b.own_queue[...,8:12]/80)
    assert torch.equal(out.controls[...,12:14],b.own_queue[...,12:14]/140)
    poison = b.win61.clone()
    poison[~b.history_mask] = torch.nan
    altered = path(ModelBatch.from_inputs(dict(raw,win61=poison)))
    assert torch.equal(out.representation,altered.representation)
    for illegal in ("targets","u_star","game_id","lane","opp_seq_true","seed"):
        with pytest.raises(ValueError):
            ModelBatch.from_inputs(dict(raw,**{illegal:torch.zeros(1)}))
    with pytest.raises(ValueError):
        path(ModelBatch.from_inputs(raw,schema="ctrl15_normalized"))
    with pytest.raises(ValueError):
        path(ModelBatch.from_inputs(dict(raw,own_queue=out.controls)))
    with pytest.raises(ValueError):
        path(ModelBatch.from_inputs(dict(raw,queue_mask=~b.queue_mask)))
    with torch.no_grad():
        side.project[-1].weight.normal_()
        a = side(b)[0]
        for k in FIELDS[:-1]:
            replacement = {name:v.clone() for name,v in raw.items()}
            if k=="win61":
                replacement[k][...,-1,1,7]+=5
            elif k=="stage":
                replacement[k][:] = 0
            elif k=="history_mask":
                replacement[k][...,:-1] = False
            elif k=="own_queue":
                replacement[k][...,0] = 1-replacement[k][...,0]
            elif k=="queue_mask":
                replacement[k].zero_()
                replacement["own_queue"][...,14].zero_()
                with pytest.raises(ValueError):
                    side(ModelBatch.from_inputs(replacement))
                assert not torch.equal(side.queue(out.controls,out.mask),
                                       side.queue(out.controls,replacement[k]))
                replacement["D"].zero_()
            assert not torch.equal(a,side(ModelBatch.from_inputs(replacement))[0]),k


def test_student_native_architecture_on_synthetic():
    import torch
    from student_cases import tiny_policy,verify_initial,fixture_info,independent
    torch.set_num_threads(1)
    torch.manual_seed(0)
    model = tiny_policy()
    assert verify_initial(model,lambda:independent(model),fixture_info(),"cpu",cached=True)==9


def test_student_adapters_are_live_and_only_film_the_opponent():
    import torch
    from student_cases import tiny_policy,aligned,fixture_info,uncertainties
    from dwm.models.students import Student,verify_opponent,filter_inputs,VARIANTS
    torch.manual_seed(1)
    torch.set_num_threads(1)
    x = aligned()
    for name in VARIANTS:
        policy = Student(tiny_policy(residual_mode="standard"),name,fixture_info()).eval()
        game = policy.native.example_inputs(6,3,device="cpu")["game_state_t"]
        aux = uncertainties(x["D"]) if name=="P" else x
        original = policy(game,aux,enabled=False).logits
        if name in ("C0","CD2","CD6","CD12"):
            assert not list(policy.extra.parameters())
            continue
        if name=="P":
            interval = verify_opponent(policy.native,game,game.p0.controller)
            with torch.no_grad():
                policy.extra.film[-1].bias.fill_(.5)
            raw = policy.native.policy.encoder(game,game.p0.controller)
            effects,_ = policy.extra.effects(aux,None,None)
            modified = policy.extra.apply_film(raw,effects["film"])
            assert torch.equal(raw[...,:interval.start],modified[...,:interval.start])
            assert torch.equal(raw[...,interval.stop:],modified[...,interval.stop:])
            assert not torch.equal(raw[1:,...,interval],modified[1:,...,interval])
            assert torch.equal(raw[0],modified[0])
            d0 = {k:v[:1].clone() for k,v in aux.items()}
            d0["anim_entropy"].fill_(torch.nan)
            seen = []
            h = policy.extra.film.register_forward_hook(lambda *_:seen.append(True))
            assert policy.extra.effects(d0,None,None)==({},None)
            assert not seen
            h.remove()
        else:
            layer = (policy.extra.side.project[-1] if name.startswith("CQ-full") else
                     policy.extra.pad_proj if name=="CQ-pad" else policy.extra.delay[-1])
            with torch.no_grad():
                layer.bias.uniform_(-.5,.5)
        changed = policy(game,aux)
        assert any(not torch.equal(val,changed.logits[k]) for k,val in original.items()),name
        if name=="P":
            assert all(torch.equal(val[0],changed.logits[k][0]) for k,val in original.items())
        assert not policy._active
        with pytest.raises(ValueError):
            filter_inputs(policy.extra,dict(aux,seed=1))
        assert not any(m._forward_hooks for m in policy.native.modules())


def test_student_joint_kl_and_tunable_parameters():
    import copy
    import torch
    from student_cases import tiny_policy,aligned,fixture_info,independent
    from dwm.models.students import Student
    from dwm.train.train_student import supervised,categorical_kl
    import dataclasses
    torch.manual_seed(2)
    torch.set_num_threads(1)
    arena = tiny_policy().eval().requires_grad_(False)
    policy = Student(independent(arena),"CQ-full",fixture_info()).train()
    game = dataclasses.asdict(arena.example_inputs(6,3,device="cpu")["game_state_t"])
    target = copy.deepcopy(game["p0"]["controller"])
    target["buttons"]["A"] = torch.ones_like(target["buttons"]["A"])
    batch = dict(game=game,extra=aligned(),valid=torch.ones(6,3,dtype=torch.bool),target=target)
    gen = torch.Generator().manual_seed(1)
    choices = []
    # Spy on both conditional passes. The teacher and student must use the
    # identical sampled category, not two draws or two respective argmaxes.
    from dwm.train import train_student as train
    original = train.conditional
    def spy(*args):
        choices.append(args[-1].clone())
        return original(*args)
    from unittest.mock import patch
    with patch.object(train,"conditional",side_effect=spy):
        loss,stats = supervised(policy,arena,batch,gen,.1)
    assert len(choices)==2 and torch.equal(*choices)
    assert stats["nll"]>0 and stats["kl_init"].abs()<1e-6
    loss.backward()
    assert all(p.grad is None for p in arena.parameters())
    assert all(p.grad is None for p in policy.native.policy.encoder.parameters())
    assert all(p.grad is None for p in policy.native.policy.backbone.layers[0].parameters())
    assert policy.extra.side.project[-1].weight.grad.abs().sum()>0
    assert policy.extra.delay[-1].weight.grad.abs().sum()>0
    assert all(torch.isfinite(p.grad).all() for p in policy.parameters() if p.grad is not None)
    a = torch.tensor([[.8,.2]],dtype=torch.float64)
    b = torch.tensor([[.3,.7]],dtype=torch.float64)
    assert categorical_kl(a.log(),b.log()).item()==pytest.approx((a*(a/b).log()).sum().item())


def test_student_config_and_preconditions():
    from dwm.train.train_student import VARIANTS,configuration,freeze_updates,shared_keys
    from dwm.models.students import spec_variant
    base = None
    for name in VARIANTS:
        cfg = configuration(Path(os.environ["DWM"])/"configs"/f"student_{name}.json")
        if name!="P":
            if base is None:
                base = shared_keys(cfg)
            else:
                assert shared_keys(cfg)==base
        h = dict(updates=200,positions_s=1000.,peak_vram_bytes=1024,peak_rss_bytes=1024)
        frozen = freeze_updates(cfg,h)
        assert frozen["steps"]%5==0 and 0<frozen["positions"]<=cfg["positions"]
        assert frozen["target_h"]<=.75*.7
        with pytest.raises(ValueError):
            freeze_updates(cfg,dict(h,updates=199))
    assert spec_variant({}) is None
    assert spec_variant({"queue":"full","dcode":"1","own":"1"})=="CQ-full"
    for opts in ({"queue":"full"},{"dcode":"1"},{"unc":"1","arm":"A"}):
        with pytest.raises(ValueError):
            spec_variant(opts)


def test_student_physical_control_decode_and_history_distinction():
    import numpy as np
    from farm.faynt import NEUTRAL,press
    from melee_llm.sim.controller import SimController
    from melee_llm.sim.state import controller_state_from_raw
    from dwm.data.raw_control import PhysicalCodec,decode_raw
    impulses = [0x100,0x200,0x400,0x800,0x10,0x40,0x20,0x8]
    row = dict(buttons=0,main_x=80,main_y=-80,c_x=22,c_y=-23,l=0,r=0)
    for k,bit in enumerate(impulses):
        got = decode_raw(dict(row,buttons=bit))
        np.testing.assert_array_equal(got[:8],np.eye(8)[k])
        np.testing.assert_array_equal(got[8:],[56,-56,0,-23,0,0])
    for v in (0,42,43,139,140,141,255):
        r = dict(row,main_x=-22,main_y=23,c_x=0,c_y=80,l=v,r=255-v)
        np.testing.assert_array_equal(decode_raw(r)[8:], [0,23,0,80,min(140,v),min(140,255-v)])
    for field,v in (("l",-1),("r",256),("main_x",81),("c_y",-81),("buttons",1.3)):
        with pytest.raises(ValueError):
            decode_raw({**row,field:v})
    z = dict(row,buttons=0x10,l=3,r=0)
    logical = controller_state_from_raw(z)
    assert logical.l_shoulder==logical.r_shoulder==np.float32(.35)
    assert controller_state_from_raw(dict(z,buttons=0x50)).l_shoulder==1.
    np.testing.assert_array_equal(decode_raw(z)[12:],[3,0])
    rng = np.random.default_rng(42)
    codec = PhysicalCodec(1)
    live = SimController(1)
    clipped = 0
    for c in [NEUTRAL,*rng.random((140,13),dtype=np.float32),NEUTRAL]:
        saved = c.copy()
        press(live,c)
        actual = {}
        live.raw_input(actual)
        live.flush()
        clipped += sum(int(actual[x]>140) for x in ("l","r"))
        assert codec.raw(c)==actual
        np.testing.assert_array_equal(saved,c)
    assert codec.clipped_triggers==clipped
    np.testing.assert_array_equal(codec(NEUTRAL),np.zeros(14))


def test_student_causal_runtime_resets_queue_and_recurrent_memory():
    import numpy as np
    import torch
    from types import SimpleNamespace
    from farm.faynt import NEUTRAL
    from student_cases import tiny_policy,fixture_info
    from dwm.data.raw_control import PhysicalCodec
    from dwm.models.students import Student
    from dwm.models.student_runtime import DirectRuntime
    from dwm.models.structured import FIELDS
    class Adapter:
        STAGE_NAME_BY_EXTERNAL = {2:"FoD",3:"PS",8:"YS",28:"DL",31:"BF",32:"FD"}
        @staticmethod
        def gamestate_items(gs,ports):
            return [SimpleNamespace(owner=i%2,type=10+i,x=gs.x,y=45,vx=0,vy=0,spawn_id=i)
                    for i in [3,0,9,7,5]]
        @staticmethod
        def gamestate_to_row(gs,ports):
            x = np.zeros((2,33),dtype=np.float32)
            x[:,0] = [gs.x,-gs.x]
            x[:,12] = [12,16]
            x[:,13] = [-1,1]
            return x if ports[0]==1 else x[::-1]
    torch.manual_seed(0)
    torch.set_num_threads(1)
    policy = Student(tiny_policy(),"CQ-full-rec",fixture_info()).eval()
    gs = SimpleNamespace(x=1,stage=SimpleNamespace(name="BF"))
    states = {0:gs,1:gs}
    seats = ((0,1),(1,2))
    ctrl = np.tile(NEUTRAL,(2,1))
    ctrl[0,0],ctrl[1,8] = .8,1.
    raw = np.stack([PhysicalCodec(i+1)(c) for i,c in enumerate(ctrl)])
    empty = np.zeros(2,dtype=bool)
    fresh = ~empty
    one = np.array([True,False])
    runtime = DirectRuntime(policy,seats,2,adapter=Adapter())
    t0 = runtime.observation(states,fresh)
    assert set(t0)==set(FIELDS)
    np.testing.assert_array_equal(t0["history_mask"].sum(1),[1,1])
    np.testing.assert_array_equal(t0["stage"],[4,4])
    np.testing.assert_array_equal(t0["win61"][:,-1,0,0],[1,-1])
    np.testing.assert_array_equal(t0["win61"][0,-1,0,35::7],[10,13,15,17])
    assert not t0["own_queue"][...,:14].any() and t0["own_queue"][...,14].all()
    cache = policy.native.init_cache(2,device="cpu")
    game = policy.native.example_inputs(2,None,device="cpu")["game_state_t"]
    def step(games,reset):
        return policy.native.step(games,games.p0.controller,cache=cache,
                                  reset_mask=torch.from_numpy(reset),sample=False)
    runtime.apply(step,game,fresh,t0)
    first_memory = runtime.memory.clone()
    runtime.insert(states,ctrl)
    gs.x = 2
    t1 = runtime.observation(states,empty)
    np.testing.assert_array_equal(t1["own_queue"][:,1,:14],raw)
    assert not t1["own_queue"][:,0,:14].any()
    runtime.apply(step,game,empty,t1)
    assert not torch.equal(runtime.memory,first_memory)
    runtime.insert(states,ctrl)
    gs.x = 1
    t2 = runtime.observation(states,one)
    np.testing.assert_array_equal(t2["history_mask"].sum(1),[1,3])
    np.testing.assert_array_equal(t2["win61"][1,-3:,0,0],[-1,-2,-1])
    assert not t2["own_queue"][0,:,:14].any()
    np.testing.assert_array_equal(t2["own_queue"][1,:,:14],np.tile(raw[1],(2,1)))
    runtime.apply(step,game,one,t2)
    assert torch.equal(runtime.memory[0],first_memory[0])
    assert not torch.equal(runtime.memory[1],first_memory[1])
    assert not t0["own_queue"][...,:14].any()
    d0 = DirectRuntime(policy,seats,0,adapter=Adapter())
    obs = d0.observation(states,fresh)
    assert obs["own_queue"].shape==(2,0,15) and obs["queue_mask"].shape==(2,0)
    d0.apply(step,game,fresh,obs)
    d0.insert(states,ctrl)
    assert d0.clipped_triggers==0


def test_student_projection_full_engine_lattice():
    import numpy as np
    from dwm.data.raw_control import decode_raw
    # Compute the clamp independently in float32 over all 25,921 axis pairs.
    axis = np.arange(-80,81,dtype=np.int32)
    pairs = np.stack(np.meshgrid(axis,axis,indexing="ij"),axis=-1).reshape(-1,2)
    distance = np.sqrt((pairs**2).sum(-1,dtype=np.int32).astype(np.float32))
    expected = pairs.copy()
    large = distance>80.
    expected[large] = np.trunc((pairs[large]*80).astype(np.float32)/distance[large,None])
    expected[np.abs(expected)<=22] = 0
    base = dict(buttons=0,main_x=0,main_y=0,c_x=0,c_y=0,l=0,r=0)
    actual = np.stack([decode_raw(dict(base,main_x=a,main_y=b,c_x=b,c_y=a)) for a,b in pairs])
    np.testing.assert_array_equal(actual[:,8:10],expected)
    np.testing.assert_array_equal(actual[:,10:12],expected[:,::-1])
    for bits in (0,0x10,0x20,0x40,0x30,0x50,0x70):
        for v in range(256):
            controls = decode_raw(dict(base,buttons=bits,l=v,r=255-v))
            assert tuple(controls[12:])==(min(140,v),min(140,255-v))
            assert tuple(controls[4:7])==tuple(bool(bits&mask) for mask in (16,64,32))
            assert controls[0]==0


