"""T-PROBE-01. Exact synthetic labels and independently reconstructed game splits."""
import json
import os
from pathlib import Path
import numpy as np
import pytest


def config():
    from dwm.registry.records import sha
    raw=json.loads((Path(os.environ["DWM"])/"configs/probes_F1.json").read_bytes())
    assert raw.pop("_origen") and all(not isinstance(k,dict) for k in raw.values())
    cfg={k:v for k,v in raw.items() if "." not in k}
    for section in ("bootstrap","loss"):
        cfg[section]={k.split(".",1)[1]:v for k,v in raw.items() if k.startswith(section+".")}
    assert sha(cfg)=="bb12c34e6b6577cc0cc8a3a45a330acf34cb150cd3fb5f3082d598dec4c29bf4"
    return cfg


def test_probe_evaluator_on_synthetic():
    import torch
    from dwm.eval import probe_heads as p
    torch.set_num_threads(1)
    cfg=config()
    # A perfect one-hot code and a target independent of that code. Every
    # prediction for a given input must be correct on exactly 1 of 4 rows.
    labels=np.tile(np.arange(4),128)
    independent=np.tile(np.repeat(np.arange(4),4),32)
    train=np.eye(4,dtype=np.float32)[labels]
    game=np.repeat(np.arange(16),32)
    weights=p.bootstrap_weights(16,cfg["bootstrap"])
    assert weights.shape==(10000,16)
    np.testing.assert_array_equal(weights.sum(1),16)
    np.testing.assert_array_equal(weights,p.bootstrap_weights(16,cfg["bootstrap"]))
    tar={("category","own"):labels,("category","opponent"):independent}
    for head in ("linear","mlp"):
        results=list(p.evaluate_readouts(train,train,tar,tar,game,{"category":4},head,cfg,weights))
        for (field,role),stats,sums,_ in results:
            truth=1 if role=="own" else .25
            assert stats["accuracy"]["value"]==truth
            assert stats["accuracy"]["ci95"]==[truth,truth]
            assert stats["accuracy"]["valid"]==10000
            np.testing.assert_array_equal(sums["n"],32)
        contrast=p.paired_difference(results[0][2],results[1][2],weights,"accuracy")
        assert contrast["value"]==.75 and contrast["ci95"]==[.75,.75]
        for x in (train, np.zeros_like(train)):
            # An exactly affine target evaluated with the same regression implementation.
            tgt={("continuous","own"):np.array([-2.,3.,1.,-2.])[labels]}
            [(_,score,_,_)]=p.evaluate_readouts(x,x,tgt,tgt,game,{"continuous":0},head,cfg,weights)
            assert score["r2"]["value"] is not None
            if x.any():
                assert score["r2"]["value"]>.995
            else:
                assert -.02 < score["r2"]["value"]<=1.e-10
    constant=p.grouped(np.ones(512),np.ones(512),np.ones(512),game)
    assert p.summarize(constant,weights)["r2"]["value"] is None
    assert p.summarize(constant,weights)["skill"]["valid"]==0


def test_probe_evaluator_game_bootstrap_and_other():
    from dwm.eval import probe_heads as p
    games=np.repeat([0,1,2],2)
    y=np.array([0,0,1,1,2,2])
    s=p.grouped(np.array([0,1,0,1]),y,np.eye(3)[[0,0,1,1,0,0]],games,3,True)
    result=p.summarize(s,p.bootstrap_weights(3,config()["bootstrap"]))
    assert result["accuracy"]["value"]==2/3
    assert result["accuracy_known"]["value"]==1.
    assert result["other_rate"]["value"]==result["unseen_rate"]["value"]==1/3
    assert result["accuracy"]["ci95"]==[0.,1.]
    y=np.array([0.,1.,-1.,0.,1.,2.])
    grouped=p.grouped(np.arange(10.),y,y+.25,games)
    computed=p.metrics({k:v.sum() for k,v in grouped.items()})
    assert computed["mae"]==.25
    assert computed["r2"]==pytest.approx(1.-6*.25**2/((y-y.mean())**2).sum())


def test_probe_evaluator_split_metadata():
    import hashlib
    from dwm.data import leak, windows
    c=leak.Catalog()
    sha=[g["sha1"] for g in c.selection("val_a",128)]
    val=[g for g in json.loads((c.base/"index.json").read_bytes())["games"] if g["split"]=="val"]
    def key(s):
        return int(hashlib.sha256(("A6-split-v1|"+s).encode()).hexdigest()[:8],16)/2**32
    rng=np.random.default_rng(20261212)
    rng.shuffle(val)
    expected=sorted(g["sha1"] for g in val if .606<=key(g["sha1"])<.6515)
    vb={g["sha1"] for g in val if .6515<=key(g["sha1"])<.697}
    assert sha==expected[:128] and len(sha)==128 and len(vb)==170 and not set(sha)&vb
    with windows.load_cache("val_a",limit=128,packed=False,catalog=c) as panel, \
            windows.load_cache("rpar_val_a",packed=False,catalog=c) as subset:
        assert len(subset.games)==60
        assert [g["sha1"] for g in subset.games]==sha[:60]
        a=windows.eval_anchors(panel,0)
        np.testing.assert_array_equal(a,windows.eval_anchors(panel,0))
        np.testing.assert_array_equal(a[:960],windows.eval_anchors(subset,0))
        assert a.shape==(2048,2) and panel._raw is None and subset._raw is None


def test_probe_evaluator_selection_guard(monkeypatch, isolated):
    from dwm.eval import probes
    from dwm.registry import access
    def forbidden(*args,**kwargs):
        pytest.fail("unapproved selection reached a loader")
    monkeypatch.setattr(probes.leak,"Catalog",forbidden)
    monkeypatch.setattr(probes.torch,"load",forbidden)
    monkeypatch.setattr(probes.mirror,"load",forbidden)
    for name in ("rpar_val","val_b","test","independent"):
        with pytest.raises(access.AccessDenied):
            probes.run(Path("never.pt"),name,None,["action"],Path("never.json"))
    with pytest.raises(ValueError):
        probes.panel_size("val_a",127,probes.design())
    with pytest.raises(ValueError):
        probes.panel_size("rpar_val_a",128,probes.design())
    assert probes.panel_size("val_a",128,probes.design())==128


def test_probe_evaluator_endpoint_ignores_earlier_blocks():
    import torch
    from dwm.eval.probes import Encoder
    class Spy(torch.nn.Module):
        k=4
        def forward(self, blocks,stage):
            assert blocks.shape==(4,1,4,2,33)
            assert not blocks.isnan().any()
            return blocks[:,:,-1,0,:],blocks[:,:,-1,1,:]
    module=Encoder("spy",Spy(),"spy",{"kind":"prereg"}).freeze()
    win=torch.zeros(4,16,2,61)
    win[:,:12]=float("nan")
    win[...,33:]=float("nan")
    win[:,-1,0,:33]=42.
    win[:,-1,1,:33]=88.
    h,z=module.encode(win,torch.zeros(4,dtype=torch.long))
    assert (h==42).all() and (z==88).all()
    module.module.train()
    with pytest.raises(ValueError):
        module.encode(win,torch.zeros(4,dtype=torch.long))


def test_perm_obs_reproducible():
    """T-PERM-01. No boundary pairs, known autocorrelations and gap sign."""
    from dwm.eval import perm_obs as perm
    from dwm.eval.perm_statistics import rankcorr
    from dwm.eval.persistence import Persistence, LAGS
    assert LAGS == (1, 2, 4, 8, 16)

    def simulate():
        p = Persistence({"slow": 0, "fast": 0, "alternating": 2, "independent": 2})
        # Identical local slopes, alternating signs and iid binary tables.
        # Enumerating 32 independent bit strings of a Walsh code gives
        # independence between every distinct pair of its 31 columns.
        i = np.arange(1, 32)
        for g in range(32):
            a = np.array([int(g & int(t)).bit_count() % 2 for t in i])
            p.add(dict(slow=i, fast=(-1.)**i, alternating=i % 2, independent=a))
        w = perm.draws(32, config()["bootstrap"], train=True)
        s = p.evaluate(w)
        np.testing.assert_array_equal(p.pairs, np.tile(31-np.array(LAGS), (32, 1)))
        np.testing.assert_allclose(s[..., 0], 1., atol=1e-14)
        np.testing.assert_allclose(s[..., 1], np.tile((-1.)**np.array(LAGS), (len(w), 1)), atol=1e-14)
        np.testing.assert_allclose(s[..., 2], 1., atol=1e-14)
        np.testing.assert_allclose(s[0, :, 3], 0., atol=1e-14)
        gap = perm.gap(np.array([.50, .75]), np.array([.75, .25]))
        np.testing.assert_array_equal(gap, [-.25, .50])
        assert rankcorr(s[0, 0, :2], gap) == -1.
        assert np.isnan(rankcorr(s[0, 1, :2], gap))
        return s, gap, w
    first, second = simulate(), simulate()
    for a, b in zip(first, second):
        np.testing.assert_array_equal(a, b)
    cfg = config()["bootstrap"]
    np.testing.assert_array_equal(perm.draws(32, cfg, False)[1:], perm.probe_heads.bootstrap_weights(32, cfg))
    assert not np.array_equal(first[2], perm.draws(32, cfg, False))


def test_perm_design_rejects_disallowed_panels_first(monkeypatch, isolated):
    from dwm.eval import perm_obs as perm
    from dwm.registry import access
    def forbidden(*args, **kwargs):
        pytest.fail("unapproved design reached a loader")
    monkeypatch.setattr(perm.panels, "checked", forbidden)
    monkeypatch.setattr(perm.mirror, "load", forbidden)
    for name in ("val_b", "rpar_val", "test", "independent", "test_retired"):
        for t, v in ((name, "val_a"), ("train", name)):
            with pytest.raises(access.AccessDenied):
                perm.run(t, v, 128, perm.LAGS, Path("never"), perm.PAIR, Path("never"))
    for t, v in (("val_a", "val_a"), ("train", "train")):
        with pytest.raises(ValueError):
            perm.study_design(t, v, 128, perm.LAGS, perm.PAIR)
    for n, lags, pair in ((127, perm.LAGS, perm.PAIR), (128, (1, 4), perm.PAIR),
                          (128, perm.LAGS, perm.PAIR[::-1])):
        with pytest.raises(ValueError):
            perm.study_design("train", "val_a", n, lags, pair)


def test_perm_horizon_match():
    from dwm.eval.perm_obs import paired_budget
    cfg = {"inv": {"alias": "inv", "pilot.train_seeds": [0, 1, 2], "horizon.latent": 1, "lr": 1e-4},
           "inv_k4": {"alias": "inv_k4", "pilot.train_seeds": [0], "horizon.latent": 4, "lr": 1e-4}}
    run = dict(seed=0, updates=5000, positions=640000, parameters={"total": {"trainable": 1487270}},
               initial_encoder_sha256="e", first_draw=[1, 2, 3], inputs="a", train_index_sha="idx",
               code_rev="c", budget_sha256="b", iterations=5000, environment="env")
    assert paired_budget(cfg, (run, run))["updates"] == 5000
    for field in run:
        with pytest.raises(ValueError):
            paired_budget(cfg, (run, {**run, field: None}))
    cfg["inv_k4"]["lr"] *= 2
    with pytest.raises(ValueError):
        paired_budget(cfg, (run, run))


def test_perm_paired_losses():
    from dwm.eval.perm_obs import FIELDS, skills, gap
    view = "h_pre/mlp/own"
    data = {}
    weights = np.array([[1., 1.], [2., 0.], [0., 2.]])
    for name in ("random", "model"):
        for field in FIELDS:
            pre = f"{name}/{view}/{field}/"
            data[pre+"n"] = np.full((2, 2), 16)
            data[pre+"loss"] = np.array([[3., 1.], [4., 0.]]) if name == "random" else np.array([[3., 2.], [0., 1.]])
            data[pre+"base_loss"] = np.array([[8., 0.], [12., 4.]])
    scores = skills(data, ("random", "model"), view, weights)
    np.testing.assert_allclose(gap(scores["random"], scores["model"])[:, 0], [-2/24, 1/8, -3/16])
    data["model/"+view+"/shield/base_loss"][1, 0] += 1
    with pytest.raises(ValueError):
        skills(data, ("random", "model"), view, weights)


@pytest.fixture(scope="module")
def gym_report():
    """Run the real five-axis evaluator on a small synthetic CPU panel."""
    from copy import deepcopy
    from test_gym_axes import synthetic_report

    z = synthetic_report()
    h = deepcopy(z)
    h["smoothness"]["native"] = h["plausibility"]["constraints"]["native"] = None
    entry = dict(encoder_sha256="a"*64, checkpoint_sha256="b"*64,
                 representations=dict(h_pre=h, z_post=z))
    replays = dict(status="done", train=dict(games=4, observations=64),
                   validation=dict(games=2, observations=32),
                   measurements={"inv_k4_s0": {"final": entry}})
    doc = dict(schema="dwm-gym/1", phase="F1", distributions=dict(
        replays=replays, simtraj=dict(status="pending"), bank=dict(status="pending")))
    return json.loads(json.dumps(doc, allow_nan=False))


def test_gym_reports_abs_and_rel_and_no_aggregate(gym_report):
    """T-GYM-01. The gate file, when specified, never gets fixture exemptions."""
    from dwm.eval.gym_schema import validate

    validate(gym_report, fixture=True)
    sections = gym_report["distributions"]
    assert {name: v["status"] for name, v in sections.items()} == {
        "replays": "done", "simtraj": "pending", "bank": "pending"}
    entry = sections["replays"]["measurements"]["inv_k4_s0"]["final"]
    for axes in entry["representations"].values():
        assert set(axes) == {"information", "intensity", "smoothness", "alignment", "plausibility"}
        changes = axes["intensity"]["sensitivity"]
        assert set(changes) == {"action_frame/own", "action_frame/opponent", "facing/own", "facing/opponent"}
        for result in changes.values():
            assert result["absolute"] >= 0 and result["scale"] > 0
            assert result["relative"] == pytest.approx(result["absolute"] / result["scale"])
    for key in ("score", "aggregate_score", "overallScore", "composite"):
        with pytest.raises(ValueError, match="aggregate"):
            validate(dict(gym_report, context={key: 0.4}), fixture=True)
    with pytest.raises(ValueError, match="pending"):
        validate(gym_report, fixture=True, complete=True)
    complete = dict(gym_report, phase="F2", distributions=dict.fromkeys(sections, sections["replays"]))
    validate(complete, fixture=True, complete=True)
    with pytest.raises(ValueError):
        validate(complete, complete=True)

    if "DWM_GYM_JSON" in os.environ:
        def distinct(pairs):
            obj = dict(pairs)
            if len(obj) != len(pairs):
                raise ValueError("duplicate key in gym report")
            return obj

        report = json.loads(Path(os.environ["DWM_GYM_JSON"]).read_bytes(), object_pairs_hook=distinct)
        validate(report, complete=True)


@pytest.mark.parametrize("path,value", [
    (("encoder_sha256",), "bad"),
    (("representations", "z_post", "intensity", "sensitivity", "facing/own", "relative"), None),
    (("representations", "h_pre", "intensity", "sensitivity", "action_frame/opponent", "absolute"), -1.),
    (("representations", "z_post", "information", "linear", "action/own", "accuracy"), 1.1),
    (("representations", "h_pre", "information", "mlp", "shield/opponent", "rmse"), float("nan")),
    (("representations", "z_post", "alignment", "physical"), float("inf")),
    (("representations", "z_post", "smoothness", "ridge", "12"), {}),
    (("representations", "z_post", "smoothness", "native", "horizon"), 1),
    (("representations", "h_pre", "plausibility", "nearest", "fraction_outside"), 0.99),
    (("representations", "z_post", "plausibility", "constraints", "truth", "6", "action/own", "n"), 1),
])
def test_gym_schema_rejects_invalid_measurement(gym_report, path, value):
    from copy import deepcopy
    from dwm.eval.gym_schema import validate

    doc = deepcopy(gym_report)
    target = doc["distributions"]["replays"]["measurements"]["inv_k4_s0"]["final"]
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    with pytest.raises(ValueError):
        validate(doc, fixture=True)

