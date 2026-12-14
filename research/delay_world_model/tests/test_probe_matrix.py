from types import SimpleNamespace
import numpy as np
import pytest
import torch

from dwm.eval import field_scores, probes, matrix_probes as mp, probe_heads
from dwm.registry.records import sha


def test_probe_matrix_recovers_original_design():
    cfg=mp.protocol()
    assert cfg["execution"]["design_sha256"]==sha(probes.design())
    assert cfg["execution"]["max_models_per_group"]==4
    assert (cfg["training_games"],cfg["validation_games"],cfg["anchors_per_game"])==(512,128,16)
    assert cfg["steps"]==1500 and cfg["batch"]==256
    assert cfg["representations"]==["h_pre","z_post"] and len(cfg["fields"])==14
    assert tuple(cfg["fields"])==field_scores.FIELDS
    assert len(field_scores.FAMILIES)==9 and field_scores.EXTRA_FIELDS==("recovery",)


def test_probe_matrix_recovery_is_a_visible_proxy():
    cfg=mp.protocol()["execution"]
    e=probes.leak.authority()
    x=np.zeros((8,33),dtype=np.float32)
    x[:,e.I_ACT]=15
    x[:,e.I_STK]=3
    x[:,e.I_AIR]=1
    x[:,e.CONT.index("pos_x")]=[0,64,-64,64,90,90,90,0]
    x[0,e.CONT.index("pos_y")]=-6.001
    x[-1,e.CONT.index("pos_y")]=-6
    x[4,e.I_AIR]=0
    x[5,e.I_STK]=0
    x[6,e.I_ACT]=10
    stage=np.array([0,0,0,1,1,1,1,2])
    np.testing.assert_array_equal(probes.recovery_labels(x,stage,cfg),[1,1,1,0,0,0,0,0])
    with pytest.raises(ValueError):
        probes.recovery_labels(x,stage-3,cfg)


def test_probe_matrix_contrasts_cover_seeds_and_do_not_average_intervals():
    cfg=mp.protocol()
    weights=probe_heads.bootstrap_weights(4,cfg["bootstrap"])
    y=np.tile(np.arange(32),4)
    game=np.repeat(np.arange(4),32)
    perspective=np.arange(len(y))%2
    fixtures=[(n,s) for n in ("inv","noinv","invperm") for s in (0,1,2)]
    fixtures.extend([("inv_k4",0),("rnd128",0)])
    models=[]
    groups={}
    suffix="/z_post/mlp/own/pos_x"
    for j,(alias,seed) in enumerate(fixtures):
        key=alias+"_s"+str(seed)
        models.append(SimpleNamespace(name=key,control="rnd128_s0"))
        pred=y+(game+j)%5
        groups[key+suffix]=field_scores.grouped(y,y,pred,game,perspective=perspective)
    raw,means,comparisons=mp.summarize(models,groups,dict(pos_x=0),cfg,weights)
    assert len(raw)==11 and len(means)==3 and len(comparisons)==9
    actual=comparisons["inv_minus_noinv/avg"+suffix]["skill"]
    rows=[field_scores.resampled(groups[f"{arm}_s{s}"+suffix],weights,"skill")
          for arm in ("inv","noinv") for s in (0,1,2)]
    expected=np.stack([r[1] for r in rows]).reshape(2,3,-1).mean(1)
    np.testing.assert_allclose(actual["ci95"],np.quantile(expected[0]-expected[1],[.025,.975]))
    assert actual["valid"]==10000
    assert raw["inv_s0"+suffix]["random_minus_model"]["skill"]["value"]==pytest.approx(
        raw["rnd128_s0"+suffix]["scores"]["skill"]["value"]-raw["inv_s0"+suffix]["scores"]["skill"]["value"])
    groups["inv_s0"+suffix]["n"][1,0]-=1
    with pytest.raises(ValueError,match="paired perspective"):
        mp.summarize(models,groups,dict(pos_x=0),cfg,weights)


def test_probe_matrix_saved_states_are_exclusive_and_portable(tmp_path):
    path=tmp_path/"probe.pt"
    tensor=torch.arange(10,dtype=torch.float32)
    digest=mp.save_state(path,dict(test=tensor))
    assert len(digest)==64 and torch.equal(torch.load(path,weights_only=True)["test"],tensor)
    with pytest.raises(ValueError):
        mp.save_state(path,dict(test=tensor*2))
    t={(str(i),"h_pre"):torch.zeros(3,128 if i<5 else 64) for i in range(7)}
    chunks=list(mp.blocks(t,4))
    assert list(map(len,chunks))==[4,1,2] and sum(chunks,[])==list(t)


def test_probe_matrix_no_real_split_drift(tmp_path):
    for split in ("val_b","test","test_retired"):
        with pytest.raises(PermissionError):
            mp.run_matrix(tmp_path/"runs.json",split,128,tmp_path/"p.json")
    with pytest.raises(ValueError):
        mp.run_matrix(tmp_path/"runs.json","val_a",127,tmp_path/"p.json")


def test_probe_matrix_orphan_requires_identical_refit(tmp_path):
    from dwm.registry.records import canonical, file_sha
    from dwm.train.matrix_source import sealed

    path=tmp_path/"pending.pt"
    meta=path.with_suffix(".json")
    ctx=dict(key="frozen")
    key=("inv_s0","h_pre","linear")
    state=dict(groups=[{"state_dict":{"weight":torch.arange(42,dtype=torch.float32)}}])
    digest=mp.save_state(path,state)
    with pytest.raises(ValueError,match="differs"):
        mp.finish_state(path,dict(test=torch.ones(5)),ctx,key,2.)
    assert file_sha(path)==digest and not meta.exists()
    mp.finish_state(path,state,ctx,key,2.)
    record=sealed(meta)
    assert record["sha256"]==digest and record["key"]==list(key)
    with pytest.raises(ValueError):
        mp.finish_state(path,state,ctx,key,3.)
    partial=tmp_path/"partial.pt"
    digest=mp.save_state(partial,state)
    receipt=dict(record,sha256=digest,path=str(partial),seconds=.5)
    partial.with_suffix(".json").write_bytes(canonical(receipt))
    with pytest.raises(ValueError):
        mp.finish_state(partial,state,{"key":"changed"},key,4.)
    assert not partial.with_suffix(".json.sha256").exists()
    mp.finish_state(partial,state,ctx,key,5.)
    assert sealed(partial.with_suffix(".json"))==receipt


def test_probe_matrix_hashes_content_shape_type_and_role():
    features={("inv_s0","h_pre"):torch.arange(12,dtype=torch.float32).reshape(4,3)}
    labels={("action","own"):np.arange(4,dtype=np.int64)}
    panel=dict(features=features,truth=labels,classes={"action":179})
    original=mp.array_identity(panel)
    def replace(name,value):
        return mp.array_identity(dict(panel,features={name:value}))
    x=features["inv_s0","h_pre"]
    assert replace(("inv_s0","h_pre"),x.clone())==original
    assert replace(("inv_s0","z_post"),x)!=original
    assert replace(("inv_s0","h_pre"),x.double())!=original
    assert replace(("inv_s0","h_pre"),x.reshape(3,4))!=original
    labels["action","own"][0]+=1
    assert mp.array_identity(panel)!=original
    labels["action","own"][0]-=1
    x[0,2]+=1
    assert mp.array_identity(panel)!=original
    x[0,2]=float("nan")
    with pytest.raises(ValueError):
        mp.array_identity(panel)


@pytest.mark.parametrize("classes,field",[(0,"pos_x"),(3,"facing")])
def test_probe_matrix_independent_audit_detects_changed_interval(classes,field):
    import importlib.util
    from pathlib import Path
    path=Path(__file__).resolve().parents[1]/"tools/audit_matrix.py"
    spec=importlib.util.spec_from_file_location("dwm_audit_matrix",path)
    audit=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(audit)

    cfg=mp.protocol()
    weights=probe_heads.bootstrap_weights(128,cfg["bootstrap"])
    rng=np.random.default_rng(0)
    w=np.ones((10001,128),np.float64)
    for i in range(1,len(w)):
        w[i]=np.bincount(rng.integers(128,size=128),minlength=128)
    np.testing.assert_array_equal(weights,w[1:])
    n=4096
    games=np.repeat(np.arange(128),32)
    y=rng.integers(classes,size=n) if classes else rng.normal(size=n)
    names=(*audit.NAMES,"l0_s1","rnd_l0_s0")
    models=[]
    groups={}
    suffix="/z_post/mlp/own/"+field
    for name in names:
        ctrl=("rnd_l0_s0" if "l0" in name else "rnd64_s0" if "64" in name else "rnd128_s0")
        models.append(SimpleNamespace(name=name,control=ctrl))
        pred=rng.dirichlet(np.ones(classes),n) if classes else rng.normal(size=n)
        groups[name+suffix]=field_scores.grouped(y,y,pred,games,classes,perspective=np.arange(n)%2)
    raw,means,comparisons=mp.summarize(models,groups,{field:classes},cfg,weights)
    doc=dict(table=raw,seed_means=means,contrasts=comparisons,controls={m.name:m.control for m in models})
    z={key+"/"+stat:v for key,group in groups.items() for stat,v in group.items()}
    audit.verify_slice(z,doc,names,suffix,classes,w)
    comparisons["inv_minus_noinv/avg"+suffix]["skill"]["ci95"][0]+=.001
    with pytest.raises(AssertionError):
        audit.verify_slice(z,doc,names,suffix,classes,w)


def test_probe_matrix_reporting_includes_all_models(tmp_path,monkeypatch):
    from dwm.eval import matrix_report as mr
    from dwm.registry.records import canonical

    exp=tmp_path/"F1"
    exp.mkdir()
    monkeypatch.setenv("DWM_EXP",str(tmp_path))
    manifest={"runs":{"rec_s0":{},"rnd128_s0":{}}}
    ci=dict(value=.5,ci95=[.25,.75],valid=10000,undefined=0)
    d=dict(fields=["action"],auxiliary=["recovery"],table={},seed_means={},contrasts={},
           runs_sha256=sha(manifest),by_game={"sha256":"0"*64},readouts={"sha256":"a"*64},
           selection=None)
    for rep in ("h_pre","z_post"):
        for role in ("own","opponent"):
            for head in ("linear","mlp"):
                prefix=f"/{rep}/{head}/{role}/"
                for m in ("rec_s0","rnd128_s0","l0_s1","rnd_l0_s0"):
                    d["table"][m+prefix+"action"]=dict(scores={"accuracy":ci})
                for a in ("inv","noinv","invperm"):
                    d["seed_means"][a+"_avg"+prefix+"action"]={"accuracy":ci}
                for c in ("noinv","invperm"):
                    for f in ("action","recovery"):
                        d["contrasts"]["inv_minus_"+c+"/avg"+prefix+f]={"skill":ci}
    (exp/"runs.json").write_bytes(canonical(manifest))
    (exp/"probes.json").write_bytes(canonical(d))
    mr.report(d,manifest)
    mr.report(d,manifest)
    table=(exp/"SONDAS_MATRIZ.tsv").read_text().splitlines()
    assert len(table)==1+8*(4+3+4)
    assert all(len(line.split("\t"))==12 for line in table)
    md=(exp/"SONDAS_MATRIZ.md").read_text()
    assert "invperm_avg" in md and "rnd128_s0" in md and sha(d) in md
    d["selection"]="rec_s0"
    with pytest.raises(ValueError):
        mr.report(d,manifest)



