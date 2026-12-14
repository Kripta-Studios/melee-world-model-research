"""Independent reaggregation of the prescribed F1 matrix, including all CIs."""
from collections import Counter
import itertools
import json
import os
from pathlib import Path

import numpy as np

from dwm.registry import access
from dwm.registry.records import file_sha, sha


FIELDS = ("action","action_frame","hitlag_left","hitstun_left","facing","jumps_left","shield",
          "pos_x","pos_y","vel_air_x_self","vel_y_self","vel_x_attack","vel_y_attack",
          "vel_ground_x_self","recovery")
COHORTS = ("inv","noinv","invperm")
SINGLE = ("sig","rec","rnd128","inv64","rnd64","sup64","inv_k4")
NAMES = tuple(f"{a}_s{s}" for a in COHORTS for s in range(3)) + tuple(a+"_s0" for a in SINGLE)
STEPS = ("step_0","step_500","step_1000","step_2000","step_4000","final")


def read(path, digest=None):
    if path.is_symlink() or (digest is not None and file_sha(path)!=digest):
        raise ValueError(f"unverified {path.name}")
    return json.loads(path.read_bytes())


def check_runs(exp, root):
    d=read(exp/"runs.json")
    assert set(d["runs"])==set(NAMES) and d["selection"] is None
    assert d["optimization_steps"]==5000 and d["budget_sha256"]==file_sha(exp/"budget.json")
    assert d["provider_sha256"]==file_sha(exp/"matrix_provider.json")
    assert d["code_rev"]==read(exp/"budget.json")["code_rev"]
    draws, initials, seen, nsteps={},{},set(),[]
    for name in NAMES:
        entry=d["runs"][name]
        base=root/"enc"/name
        alias,s=name.rsplit("_s",1)
        seed=int(s)
        assert base==Path(entry["directory"]) and entry["alias"]==alias and entry["seed"]==seed
        ctrl=alias in ("rnd64","rnd128")
        assert entry["control"] is ctrl and entry["updates"]==(0 if ctrl else 5000)
        record=read(base/"run.json",entry["run_sha256"])
        assert entry["snapshots"]==record["files"] and entry["config_sha256"]==record["config_sha256"]
        assert set(entry["snapshots"])==set(STEPS)
        key=(64 if alias in ("rnd64","sup64","inv64") else 128, seed)
        initial=record["initial_encoder_sha256"]
        assert initials.setdefault(key,initial)==initial
        draw=record["first_draw"]
        if ctrl:
            assert draw is None
        else:
            assert draw and draws.setdefault(seed,draw)==draw
        nsteps.append(entry["updates"])
        for label in STEPS:
            row=entry["snapshots"][label]
            p=base/(label+".pt")
            assert row["file"]==p.name and row["sha256"]==file_sha(p) and not p.is_symlink()
            observed=p.stat()
            # Even controls have six separately addressable physical snapshots.
            identity=(observed.st_dev,observed.st_ino)
            assert identity not in seen
            seen.add(identity)
            expect=0 if ctrl else (5000 if label=="final" else int(label.removeprefix("step_")))
            assert row["step"]==expect
            assert (row["encoder_sha256"]==initial)==(expect==0)
    assert Counter(nsteps)=={5000:14,0:2} and len(seen)==96 and len(draws)==3
    return d


def compare(actual, v):
    finite=np.isfinite(v[1:])
    n=int(finite.sum())
    assert actual["valid"]==n and actual["undefined"]==10000-n
    if not np.isfinite(v[0]):
        assert actual["value"] is None and actual["ci95"] is None
        return
    np.testing.assert_allclose(actual["value"],v[0],rtol=3e-10,atol=2e-10)
    if n==0:
        assert actual["ci95"] is None
    else:
        ci=np.percentile(v[1:][finite],[2.5,97.5])
        np.testing.assert_allclose(actual["ci95"],ci,rtol=3e-10,atol=2e-10)


def independent(s, k):
    n=s["n"]
    with np.errstate(divide="ignore",invalid="ignore"):
        result={"skill":1-s["loss"]/s["base_loss"]}
        if k:
            result.update(accuracy=s["correct"]/n,accuracy_known=s["correct_known"]/s["known"],
                          brier=s["loss"]/n,other_rate=s["other"]/n,unseen_rate=s["unseen"]/n)
        else:
            tss=s["shifted2"]-s["shifted"]**2/n
            tss[tss<=64*np.finfo(np.float64).eps*s["shifted2"]]=np.nan
            result.update(mae=s["abs_error"]/n,rmse=np.sqrt(s["loss"]/n),r2=1-s["loss"]/tss)
    return result


def verify_slice(z,d,names,tail,k,w):
    # Rebuild every sum in the panel. Keep only one field at a time in RAM.
    labels=("n","loss","base_loss")
    if k:
        labels+=("correct","correct_known","known","unseen","other")
    else:
        labels+=("abs_error","shifted","shifted2")
    per_game=[]
    for name in names:
        block=np.stack([z[name+tail+"/"+label] for label in labels],axis=0)
        assert block.shape==(len(labels),128,2) and np.isfinite(block).all()
        assert (block[0]==16).all() and (block[1:3]>=0).all()
        if per_game:
            np.testing.assert_array_equal(block[2].sum(-1),per_game[0][2])
        per_game.append(block.sum(-1))
    # w is built by tabulating a separate draw for every replicate.
    source=np.asarray(per_game)
    sums=(source.reshape(-1,128) @ w.T).reshape(len(names),len(labels),10001)
    scores={name:independent(dict(zip(labels,x,strict=True)),k) for name,x in zip(names,sums,strict=True)}
    def check(key,actual,expected):
        try:
            assert actual.keys()==expected.keys()
            for metric,values in expected.items():
                compare(actual[metric],values)
        except Exception as exc:
            raise AssertionError((key,tail)) from exc

    def diff(a,b):
        return {metric:v-scores[b][metric] for metric,v in scores[a].items()}

    for name in names:
        row=d["table"][name+tail]
        check(name,row["scores"],scores[name])
        ref=d["controls"][name]
        if name!=ref:
            check("gap/"+name,row["random_minus_model"],diff(ref,name))
        else:
            assert "random_minus_model" not in row
    for alias in COHORTS:
        key=alias+"_avg"
        scores[key]={m:sum(scores[f"{alias}_s{s}"][m] for s in range(3))/3
                     for m in scores[alias+"_s0"]}
        check(key,d["seed_means"][key+tail],scores[key])
    for alias in ("noinv","invperm","inv_k4"):
        for suffix in (("s0",) if alias=="inv_k4" else ("s0","s1","s2","avg")):
            key=f"inv_minus_{alias}/{suffix}"
            check(key,d["contrasts"][key+tail],diff("inv_"+suffix,alias+"_"+suffix))


def verify_probes(exp, root, matrix):
    d=read(exp/"probes.json")
    assert d["schema"]=="dwm-matrix-probes/1" and d["selection"] is None
    assert d["runs_sha256"]==sha(matrix) and d["design_sha256"]==sha(d["design"])
    assert d["replicates"]==10000 and d["design"]["bootstrap"]["seed"]==0
    assert d["validation"]["games"]==128 and d["validation"]["observations"]==4096
    assert d["train"]["games"]==512 and d["train"]["observations"]==16384
    orig=read(exp/"probes_l0.json")
    for p in ("train","validation"):
        assert d[p]==orig[p]
    assert set(d["train"]["game_sha1"]).isdisjoint(d["validation"]["game_sha1"])
    names=(*NAMES,"l0_s1","rnd_l0_s0")
    assert tuple(d["fields"]+d["auxiliary"])==FIELDS
    assert set(d["models"])==set(names)
    assert len(d["animation_lookup"])==178 and d["classes"]["action"]==179
    assert d["label_vocab_sha256"]==sha(read(access.registry()/"baselines/rpar_train_stats.json")["vocab"])
    assert (len(d["table"]),len(d["seed_means"]),len(d["contrasts"]))==(2160,360,1080)
    for name in names:
        ref=("rnd_l0_s0" if "l0" in name else
             "rnd64_s0" if name in {"rnd64_s0","sup64_s0","inv64_s0"} else "rnd128_s0")
        assert d["controls"][name]==ref
        if name in NAMES:
            snapshot=matrix["runs"][name]["snapshots"]["final"]
            assert d["models"][name]["encoder_sha256"]==snapshot["encoder_sha256"]
            assert d["models"][name]["checkpoint_sha256"]==snapshot["sha256"]
    heads=read(exp/d["readouts"]["file"],d["readouts"]["sha256"])
    ctx=heads["context"]
    assert ctx["manifest_sha256"]==sha(matrix) and ctx["config_sha256"]==d["design_sha256"]
    assert len(heads["heads"])==72
    for name,rep,head in itertools.product(names,("h_pre","z_post"),("linear","mlp")):
        rec=heads["heads"]["/".join([name,rep,head])]
        path=root/"probes"/sha(ctx)/("_".join([name,rep,head])+".pt")
        assert rec["context"]==ctx and rec["path"]==str(path) and not path.is_symlink()
        assert rec["sha256"]==file_sha(path) and rec==read(path.with_suffix(".json"))
    arrays=exp/d["by_game"]["file"]
    assert file_sha(arrays)==d["by_game"]["sha256"]
    rng=np.random.default_rng(0)
    w=np.ones((10001,128),np.float64)
    for i in range(1,len(w)):
        w[i]=np.bincount(rng.integers(128,size=128),minlength=128)
    with np.load(arrays,allow_pickle=False) as z:
        for rep,head,role in itertools.product(("h_pre","z_post"),("linear","mlp"),("own","opponent")):
            for field in FIELDS:
                tail=f"/{rep}/{head}/{role}/{field}"
                verify_slice(z,d,names,tail,d["classes"][field],w)
            print("verified all fields",rep,head,role,flush=True)
    return d


def main():
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--report",action="store_true")
    args=parser.parse_args()
    access.require("val_a",phase="F1")
    if not __debug__:
        raise RuntimeError("run audit without optimizations")
    exp=Path(os.environ["DWM_EXP"])/"F1"
    root=Path(os.environ["DWM_CKPT"])
    matrix=check_runs(exp,root)
    print("verified 96 separate snapshots",sha(matrix),flush=True)
    d=verify_probes(exp,root,matrix)
    print("verified 72 readouts and paired estimates",sha(d),flush=True)
    if args.report:
        from dwm.eval.matrix_report import report
        report(d,matrix)


if __name__=="__main__":
    main()
