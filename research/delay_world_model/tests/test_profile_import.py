"""Independent checks for accepted hardware, data, logs and pilot receipts."""
from __future__ import annotations
import os
from pathlib import Path
import numpy as np
import pytest


def test_profile_checks_every_logged_step_and_sampling(tmp_path):
    from dwm.train import receive_pilot as r, recipes
    from dwm.train.encoder_data import Training
    from dwm.registry.records import append,sha
    from types import SimpleNamespace
    from student_cases import fixture_info
    cfg=recipes.read(Path(os.environ["DWM"])/"configs/enc_inv.json")
    lengths=np.array([1500,1950,3020,4003,789,3201])
    fake=SimpleNamespace(real=True,lengths=lengths,stages=np.arange(6),split="rpar_train",
                         gather=lambda g,idx:np.zeros((*idx.shape,2,61),np.float32))
    src=Training(fake,cfg,0)
    src.next("cpu")
    study={"train":{"lengths":lengths.tolist(),"selection":"unit"},"inputs":{"est":"train"},
           "normalization":fixture_info(),"validation":{"stages":[1,2]}}
    total=200
    o=cfg["optimization"]
    log=tmp_path/"log.jsonl"
    period=total//o["evaluation_count"]
    for i in range(1,total+1):
        if i%period==0 or i%o["log_period"]==0 or i in (1,total):
            v=dict(iteration=i,step=i,positions_s=128.,train={"state":3.})
            if i%period==0 or i==total:
                v["val_a"]={"state":1.1}
            append(log,v)
    report=dict(mode="pilot",alias="inv",seed=0,source_sha256="unit",inputs=study["inputs"],
                train_index_sha="unit",config_sha256=sha(recipes.plain(cfg)),control=False,
                iterations=total,updates=total,profile_steps=total,positions=total*o["batch"],
                parameters=r.counts(cfg,study["normalization"]),budget_sha256=None,
                environment=dict(device="cuda",gpu=r.GPU,deterministic=True,numpy="2.5.5",
                                 platform="Linux",torch="2.9.1+cu128",python="3.12.3"),
                peak_vram_bytes=604000000,peak_rss_bytes=1653000000,profile_seconds=100,
                first_200_positions_s=total*o["batch"]/100,gpu_h=110/3600,elapsed_s=110,
                validation=dict(observations=64,anchors=32,delays={"4":22,"6":22,"12":20}),
                initial_encoder_sha256="a"*64,final_encoder_sha256="b"*64,
                first_draw=src.first_selection,files={})
    def test(value):
        return r.validate(tmp_path,value,cfg,"inv","pilot",study,"unit")
    test(report)
    for k,value in dict(seed=1,updates=199,first_draw="different",first_200_positions_s=2.,
                        peak_rss_bytes=0,inputs={},control=True,gpu_h=float("nan"),
                        environment=dict(report["environment"],gpu="different"),
                        parameters={}).items():
        with pytest.raises(ValueError):
            test(dict(report,**{k:value}))
    append(log,dict(iteration=201))
    with pytest.raises(ValueError,match="log entries"):
        test(report)


def test_profile_import_never_overwrites_or_follows_links(tmp_path):
    from dwm.train.receive_pilot import replicate
    a,b=tmp_path/"staged",tmp_path/"received"
    a.mkdir()
    f=a/"run.json"
    f.write_bytes(b"{}")
    replicate(a,b)
    replicate(a,b)
    assert (b/f.name).read_bytes()==b"{}"
    f.write_bytes(b"changed")
    with pytest.raises(ValueError):
        replicate(a,b)
    assert (b/f.name).read_bytes()==b"{}"
    (a/"invalid").symlink_to(tmp_path/"absent")
    with pytest.raises(ValueError):
        replicate(a,tmp_path/"other")
