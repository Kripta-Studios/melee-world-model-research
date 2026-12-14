"""CPU weight determinism for the production training engine and RNG isolation."""
import numpy as np


def test_training_deterministic_cpu():
    import torch
    from encoder_cases import recipe,synthetic
    from dwm.train.encoder_data import Training,Validation
    from dwm.train.train_encoder import Engine
    from dwm.eval.probes import weight_digest
    cfg=recipe()
    blk,info=synthetic()
    def train(check):
        engine=Engine(cfg,info,0)
        stream=Training(blk,cfg,0)
        val=Validation(blk,cfg)
        initial=weight_digest(engine.model.encoder)
        log=[]
        for i in range(20):
            batch,shift=stream.next(engine.device)
            metrics,_=engine.advance(batch,shift)
            log.append(float(metrics["total"]))
            if i==8 and check:
                engine.evaluate(val)
        assert np.isfinite(log).all()
        assert initial!=weight_digest(engine.model.encoder)
        assert engine.step==20
        return engine.model.state_dict(),log
    a,alog=train(True)
    b,blog=train(False)
    assert alog==blog and a.keys()==b.keys()
    for key in a:
        assert torch.equal(a[key],b[key]),key


def test_deterministic_encoder_sampling_and_matrix():
    import os
    from copy import deepcopy
    from pathlib import Path
    import torch
    import pytest
    from dwm.train.recipes import matrix,plain,unflatten
    from dwm.train.encoder_data import Training
    from encoder_cases import recipe,synthetic
    from dwm.registry import access
    blk,_=synthetic()
    path=Path(os.environ["DWM"])/"configs/matrix_F1.json"
    arms=matrix(path)
    assert len(arms)==10
    assert sum(len(v["seeds"]) for v in arms.values())==16
    expected=None
    for name in arms:
        cfg=recipe(name)
        assert cfg==unflatten(plain(cfg))
        sampler=Training(blk,cfg,0)
        batches=[sampler.next("cpu") for i in range(4)]
        if expected is None:
            expected=batches
        for (x,shift),(y,_) in zip(batches,expected):
            assert all(torch.equal(i,j) for i,j in zip(x,y))
            assert (shift!=0)==(name=="invperm")
    cfg=deepcopy(recipe("inv"))
    if not access.opened("STOP-5"):
        from dwm.contract import D_HELD
        cfg["sampling"]["delays"][0]=D_HELD[-1]
        with pytest.raises(access.AccessDenied):
            Training(blk,cfg,0)


def test_encoder_calibration_is_one_shot_and_paired(tmp_path):
    import pytest
    from dwm.train.pilot import calibrate,sealed
    factors=calibrate({"inv":{"state":1.,"events":1.,"inverse":.001,"latent":.8,"regularizer":1000.},
                       "invperm":{"state":1.,"events":1.,"inverse":.002,"latent":.9,"regularizer":700.}},10.)
    assert factors["inverse"]["correction"]>1 and factors["vicreg"]["correction"]<1
    assert factors["state"]["correction"]==1 and factors["events"]["correction"]==1
    assert all(.1<=value<=10 for f in factors.values() for value in f["relative_after"].values())
    with pytest.raises(ValueError):
        calibrate({"inv":{"state":0.}},10.)
    with pytest.raises(ValueError):
        calibrate({"a":{"state":1.,"events":1.,"inverse":.001},
                   "b":{"state":1.,"events":1.,"inverse":1000.}},10.)
    path=tmp_path/"budget.json"
    assert sealed(path,factors)==sealed(path,factors)
    with pytest.raises(ValueError):
        sealed(path,{"override":True})
