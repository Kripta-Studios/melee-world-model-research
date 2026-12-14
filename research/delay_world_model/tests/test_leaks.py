"""Causal data-path checks. All physical replay reads use the guarded block."""
import numpy as np
import pytest

from dwm.data import windows as w
from dwm.data import leak
from dwm.registry import access


def scenario():
    d = np.array([0,1,2,4,6,12])
    rows = np.broadcast_to(np.arange(512,dtype=np.float32)[:,None,None], (512,2,33)).copy()
    rows[:,1,18:32] += 20000
    blk = w.ArrayBlock([rows.copy() for _ in d])
    return blk, w.Selection(np.arange(len(d)), np.full_like(d,200), np.arange(len(d))%2, d)


def equal(x, y):
    if isinstance(x,dict):
        assert x.keys() == y.keys()
        for key in x:
            equal(x[key],y[key])
    elif isinstance(x,str):
        assert x == y
    else:
        assert np.isfinite(y).all()
        np.testing.assert_array_equal(x,y)


def test_poison_only_unauthorized_future(fx_toy):
    blk, sel = scenario()
    args = dict(blk=blk,rng=None,batch=len(sel.delay),selection=sel,oracle=False)
    first = w.sample_windows(**args)
    assert "opp_seq_true" not in first
    fixed = w.freeze_labels(first)
    for i, port in enumerate(sel.port):
        future = blk.rows[i][sel.anchor[i]+1:]
        future[:,:,:18] = np.nan
        future[:,:,32:] = np.nan
        future[:,1-port,18:32] = np.nan
        assert np.isfinite(future[:,port,18:32]).all()
    # With supervision detached, the causal path cannot even index a future row.
    original = blk.gather
    def guard(game, local):
        assert np.all(local<=sel.anchor[game,None])
        return original(game,local)
    blk.gather = guard
    after = w.sample_windows(**args,frozen=fixed)
    equal(first,after)
    for i, target in after["targets"].items():
        np.testing.assert_array_equal(after["target_mask"][i], i<=sel.delay)
        assert not target[i>sel.delay].any()
    for predictor in fx_toy:
        def predict(data):
            return predictor.predict(data["win61"][:,-1,0,:],data["own_queue14"])
        equal(predict(first),predict(after))
    with pytest.raises(ValueError):
        w.sample_windows(**dict(args,oracle=True),frozen=fixed)


def test_future_labels_do_not_change_inputs():
    blk, sel = scenario()
    before = w.sample_windows(blk,None,len(sel.delay),selection=sel)
    inputs = {k:v.copy() for k,v in w.model_inputs(before).items()}
    assert set(inputs) == {"win61","stage","D","history_mask","own_queue","queue_mask"}
    # Recalculate with different future state and opponent, preserving the own proxy.
    for i, port in enumerate(sel.port):
        x = blk.rows[i][sel.anchor[i]+1:]
        x[:,:,:18] += 77
        x[:,:,32:] += 88
        x[:,1-port,18:32] -= 50
        x[sel.delay[i],port,18:32] = 900
    after = w.sample_windows(blk,None,len(sel.delay),selection=sel)
    assert not np.array_equal(before["targets"][1],after["targets"][1])
    assert not np.array_equal(before["u_star"],after["u_star"])
    equal(inputs,w.model_inputs(after))
    for label in after["targets"].values():
        label[:] = np.nan
    after["u_star"][:] = np.nan
    equal(inputs,w.model_inputs(after))


@pytest.mark.data
def test_stats_and_vocab_from_train_only(tmp_path):
    import torch
    from dwm.data import statistics
    with w.load_cache("rpar_train",limit=16,packed=False) as t:
        saved = statistics.fit(t)
        path = tmp_path/"diagnostic.pt"
        torch.save(saved,path)
        ckpt = torch.load(path,weights_only=True,map_location="cpu")
        leak.compare_train_key(ckpt,t.games)
        assert ckpt["train_index_sha"] == leak.cohort_key(t.games)
        with pytest.raises(ValueError):
            leak.compare_train_key(ckpt,t.games[:-1])
        fields = [t.raw(i,0,g["n"]) for i,g in enumerate(t.games)]
        arrays = {k:np.concatenate([v[k] for v in fields]) for k in fields[0] if k!="projectiles"}
        rows = leak.authority().raw_rows(arrays)
        expected = rows[:,:,:12].reshape(-1,12).astype(float)
        np.testing.assert_allclose(ckpt["stats"]["mu"],expected.mean(0),atol=1.e-6,rtol=1.e-6)
        np.testing.assert_allclose(ckpt["stats"]["sd"],expected.std(0,ddof=1).clip(min=.001),rtol=1.e-6)
        differences = np.concatenate([np.diff(leak.authority().raw_rows(v)[...,:12],axis=0) for v in fields])
        np.testing.assert_allclose(ckpt["stats"]["dsd"],
            differences.astype(float).reshape(-1,12).std(0,ddof=1).clip(min=.001),rtol=1.e-6)
        import floors
        games = [dict(g,start=int(start)) for g,start in zip(t.games,t.starts)]
        from dwm.registry.records import canonical
        expected_vocab = floors.build_vocab(arrays,games)
        assert ckpt["vocab"] == expected_vocab
        assert canonical(ckpt["vocab"]) == canonical(expected_vocab)
    with w.load_cache("val_a",limit=1,packed=False) as forbidden:
        with pytest.raises(access.AccessDenied):
            statistics.fit(forbidden)
        with pytest.raises(access.AccessDenied):
            leak.train_only([*games,*forbidden.games])


@pytest.mark.parametrize("variant",["inv","noinv","invperm","sig","rec","rnd128","inv64","rnd64","sup64","inv_k4"])
def test_encoder_ignores_controller_columns(variant):
    import torch
    from encoder_cases import setup
    model,(x,m,s),_=setup(variant)
    encoder=model.encoder
    assert not any(isinstance(v,torch.nn.modules.batchnorm._BatchNorm) for v in encoder.modules())
    assert any(isinstance(v,torch.nn.LayerNorm) for v in encoder.base.projector.modules())
    assert encoder.base.feat.emb.weight.requires_grad==(not variant.startswith("rnd"))
    with torch.no_grad():
        before=encoder.encode_last(x[:,:16],m[:,:16],s)
        changed=x.clone()
        changed[:,:,:,18:32]=float("nan")
        observed=encoder.encode_last(changed[:,:16],m[:,:16],s)
        assert torch.equal(before,observed) and torch.isfinite(observed).all()
        changed[:,16:]=float("nan")
        assert torch.equal(before,encoder.encode_last(changed[:,:16],m[:,:16],s))
        short=m[:,:16].clone()
        short[:,:10]=False
        expected=encoder.encode_last(x[:,:16],short,s)
        changed[:,:10]=float("nan")
        assert torch.equal(expected,encoder.encode_last(changed[:,:16],short,s))
        assert torch.isfinite(expected).all()
        fixed=encoder.encode_targets(x,m,s,(1,4))
        changed=x.clone()
        changed[:,17:]=float("nan")
        assert torch.equal(fixed[1],encoder.encode_targets(changed,m,s,(1,))[1])
        assert torch.equal(fixed[4],encoder.encode_last(x[:,4:20],m[:,4:20],s))


def test_inverse_head_has_no_direct_controller_path():
    import torch
    from scipy.stats import binom
    from encoder_cases import setup
    model,(x,m,s),_=setup()
    x.requires_grad_()
    z0=model.encoder.encode_last(x[:,:16],m[:,:16],s)
    z1=model.encoder.encode_last(x[:,1:17],m[:,1:17],s)
    out=model.inverse(z0,z1)
    loss=sum(i.square().sum() for p in out for i in p)
    gradient,g0,g1=torch.autograd.grad(loss,(x,z0,z1))
    assert gradient[...,18:32].count_nonzero().item()==0
    assert gradient[...,:12].abs().sum()>0 and g0.abs().sum()>0 and g1.abs().sum()>0
    assert not gradient[:,17:].count_nonzero()
    # Learn from independent binary controls, then score independently drawn, held-out
    # targets. All eight physical button bits and both roles have known p=0.5.
    from dwm.train.encoder_data import Training
    from encoder_cases import synthetic
    blk,_=synthetic()
    stream=Training(blk,model.cfg,123)
    optimizer=torch.optim.AdamW(model.parameters(),lr=1.e-3)
    gen=torch.Generator().manual_seed(778)
    for _ in range(20):
        (rows,mask,st),_=stream.next("cpu")
        rows[:,:,:,18:26]=torch.randint(2,rows[:,:,:,18:26].shape,generator=gen)
        src=model.encoder.encode_last(rows[:,:16],mask[:,:16],st)
        dst=model.encoder.encode_last(rows[:,1:17],mask[:,1:17],st)
        value=model.inverse.loss(src,dst,rows[:,16],model.vocab)
        optimizer.zero_grad(set_to_none=True)
        value.backward()
        optimizer.step()
    correct,total=0,0
    with torch.no_grad():
        for _ in range(32):
            (rows,mask,st),_=stream.next("cpu")
            target=torch.randint(2,(len(rows),2,8),generator=gen)
            rows[:,16,:,18:26]=target
            z0=model.encoder.encode_last(rows[:,:16],mask[:,:16],st)
            z1=model.encoder.encode_last(rows[:,1:17],mask[:,1:17],st)
            guess=torch.stack([r[0][:,0]>0 for r in model.inverse(z0,z1)],1)
            correct+=int((guess==target).sum())
            total+=target.numel()
    lo,hi=binom.interval(.99,total,.5)
    assert total==4096 and lo<=correct<=hi,(lo,correct,hi)


def test_source_norm_independent_of_future_targets():
    import torch
    from encoder_cases import setup, VARIANTS
    for alias in VARIANTS:
        model,(x,mask,stage),_=setup(alias)
        model.train()
        src=x[:,:16]
        def joint(target):
            return model.encoder.encode_last(torch.cat((src,target)),
                        mask[:,:16].repeat(2,1),stage.repeat(2))[:len(src)]
        with torch.no_grad():
            first=joint(x[:,1:17])
            second=joint(x[:,4:20].roll(3,0)*7)
            assert torch.equal(first,second),alias
            assert torch.isfinite(second).all()


def test_present_game_whitelist():
    """T-LEAK-01. Distinguish stale game, decoded row, hypothesis and chosen pad."""
    from dataclasses import replace
    from causal_cases import synthetic
    from dwm.data.history import policy_fields
    from farm.faynt import NEUTRAL, controller_of
    from farm.present_adapter import present_game

    ctx, _ = synthetic()
    e = leak.authority()
    original, = ctx.game_F
    stale = original._replace(
        p0=original.p0._replace(character=np.uint8(2), controller=controller_of(NEUTRAL),
                                nana=original.p0.nana._replace(x=np.float32(15))),
        p1=original.p1._replace(character=np.uint8(3), nana=original.p1.nana._replace(y=np.float32(28))),
        randall=original.randall._replace(x=np.float32(55)),
        fod_platforms=original.fod_platforms._replace(left=np.float32(7)),
        items=original.items._replace(item_0=original.items.item_0._replace(exists=True, x=np.float32(52))))
    ctx = replace(ctx, game_F=[stale])
    row = ctx.hist_rows[0, -1].copy()
    for field, values in dict(pos_x=[9, -15], pos_y=[25, -9], percent=[41.9, 69.25],
                              shield=[33, 43]).items():
        row[:, e.CONT.index(field)] = values
    row[:, e.I_FAC], row[:, e.I_ACT] = [-1, 1], [41, 52]
    row[:, e.I_JMP], row[:, e.I_AIR], row[:, e.I_HRT] = [1, 0], [1, 0], [0, 1]
    row[:, e.CTRL0] = 1  # neither controller should use the embedded A button
    opp = np.zeros(14, np.float32)
    opp[[1, 8, 9, 12]] = [1, 40, -40, 70]
    rival = NEUTRAL.copy()
    rival[[0, 1, 4, 6]] = [.75, .25, .5, 1.]
    for mask in ((False, False), (True, False), (False, True)):
        delivered = present_game(ctx, 0, row, opp_ctrl14=opp, action_is_other=mask)
        p0 = stale.p0._replace(x=9., y=25., percent=41, facing=False, jumps_left=1,
                               action=stale.p0.action if mask[0] else 41, shield_strength=33.,
                               on_ground=False, invulnerable=False, controller=controller_of(ctx.last_chosen13[0]))
        p1 = stale.p1._replace(x=-15., y=-9., percent=69, facing=True, jumps_left=0,
                               action=stale.p1.action if mask[1] else 52, shield_strength=43.,
                               on_ground=True, invulnerable=True, controller=controller_of(rival))
        # Stage, FoD platforms and off-Yoshi Randall survive, as do character
        # and Nana. Empty causal item slots override the stale item in game_F.
        assert delivered == stale._replace(p0=p0, p1=p1, items=original.items)
    alternate = present_game(ctx, 0, row, opp_ctrl14=np.zeros_like(opp))
    assert alternate.p1.controller == controller_of(NEUTRAL) != controller_of(rival)

    class PredictorSpy:
        def predict(self, *, win61, history_mask, stage, own_queue, queue_mask, D):
            return (win61, history_mask, stage, own_queue, queue_mask, D)

    def numerical(batch):
        return PredictorSpy().predict(**policy_fields(batch))

    expected = numerical(ctx)
    np.testing.assert_array_equal(expected[0], w.to_nc61(ctx.hist_rows, ctx.hist_items))
    np.testing.assert_array_equal(expected[3][..., :14], ctx.own_queue14)
    np.testing.assert_array_equal(expected[3][..., 14], ctx.queue_mask)
    np.testing.assert_array_equal(expected[1], ctx.history_mask)
    np.testing.assert_array_equal(expected[2], ctx.stage)
    np.testing.assert_array_equal(expected[4], ctx.queue_mask)
    np.testing.assert_array_equal(expected[5], ctx.D)
    routed = replace(ctx, seats=(replace(ctx.seats[0], lane=794, port=2, generation=31,
                                         logical_frame=400, physical_frame=406),),
                     frame_id_F=np.array([277]))
    # A transport wrapper may have more metadata than the public dataclass.
    from types import SimpleNamespace
    wrapped = SimpleNamespace(**vars(routed), simulator_seed=20015, game_id="not-a-feature")
    for a, b in zip(expected, numerical(wrapped)):
        np.testing.assert_array_equal(a, b)


def test_telemetry_rate_does_not_change_decisions_or_weights(fx_toy, fx_tape):
    """T-LEAK-08 at the Observer boundary. The physical recorder joins in T-F0-13."""
    from causal_cases import synthetic, telemetry_run

    ctx, truth = synthetic()
    baseline, none = telemetry_run(ctx, truth, fx_toy, fx_tape, 0)
    sparse, sampled = telemetry_run(ctx, truth, fx_toy, fx_tape, 16)
    dense, all_frames = telemetry_run(ctx, truth, fx_toy, fx_tape, 1)
    assert not none and len(all_frames) == 20 and len(sampled) == 2
    assert sampled == all_frames[::16]
    assert [row[0] for row in all_frames] == list(range(20))
    assert len(baseline) == 20 and baseline == sparse == dense
    assert len({weights for _, _, weights in baseline}) == 20
    assert len({command for command, _, _ in baseline}) > 1


def test_telemetry_rate_with_real_simlog_does_not_change_decisions_or_weights(
        fx_toy, fx_tape, tmp_path, monkeypatch):
    """T-LEAK-08 repeated in T-F0-13 with the two-stage physical recorder."""
    from telemetry_cases import compare_observers

    compare_observers(fx_toy, fx_tape, tmp_path, monkeypatch)


def test_telemetry_rate_is_per_game_and_keeps_only_detached_diagnostics():
    from telemetry_cases import sampling_and_metrics

    sampling_and_metrics()


def test_telemetry_rate_follows_game_seed_under_permutation_and_inactivity():
    from telemetry_cases import mixed_sample

    mixed_sample()

