"""One-shot common update budget and gradient calibration for the R3 encoder comparison."""
import argparse
from copy import deepcopy
import json
import math
import os
from pathlib import Path
from statistics import median
import gc
import numpy as np
from dwm.registry import access,gates
from dwm.registry.records import records,publication,canonical,sha,file_sha,utc,code_revision
from dwm.train import recipes,train_encoder
from dwm.models.count import counts


def term_key(alias,term):
    if term=="regularizer":
        return "sigreg" if alias=="sig" else "vicreg"
    return term


def calibrate(measurements,threshold):
    """Apply one common correction for each homogeneous loss across all paired arms."""
    relative={}
    for alias,terms in measurements.items():
        if not terms:
            continue
        if not all(math.isfinite(x) and x>0 for x in terms.values()):
            raise ValueError(f"{alias} zero or nonfinite trunk gradient")
        center=median(terms.values())
        for term,x in terms.items():
            relative.setdefault(term_key(alias,term),{})[alias]=x/center
    factors={}
    for k,raw in relative.items():
        low=max(1/(threshold*x) for x in raw.values())
        high=min(threshold/x for x in raw.values())
        if low>high:
            raise ValueError("no common scale for "+k+" "+str(raw))
        if low<=1<=high:
            factor=1.
        else:
            factor=min(high,max(low,1/median(raw.values())))
        factors[k]=dict(relative_before=raw,correction=factor,lower=low,upper=high,
                        relative_after={name:r*factor for name,r in raw.items()})
    return factors


def freeze(entries,runs):
    if set(entries)!=set(runs):
        raise ValueError("incomplete profiling")
    base=entries["inv"]["cfg"]
    pilot=base["pilot"]
    per_step=0.
    known={}
    first=None
    for name,r in runs.items():
        cfg=entries[name]["cfg"]
        if (r["mode"]!="pilot" or r["iterations"]!=pilot["steps"] or
                r["updates"]!=(0 if r["control"] else pilot["steps"]) or
                r["source_sha256"]!=entries[name]["sha256"] or r["seed"]!=pilot["seed"] or
                r["profile_steps"]!=pilot["steps"] or r["first_200_positions_s"]<=0 or
                r["peak_rss_bytes"]<=0 or r["peak_vram_bytes"]<=0):
            raise ValueError("invalid pilot evidence "+name)
        if set(r["gradient_medians"])!={k for k,v in cfg["weights"].items() if v>0}:
            raise ValueError("missing gradient measurements "+name)
        width=cfg["encoder"]["latent_dim"]
        if known.setdefault(width,r["initial_encoder_sha256"])!=r["initial_encoder_sha256"]:
            raise ValueError("unequal paired initialization")
        if first is None:
            first=r["first_draw"]
        if first!=r["first_draw"]:
            raise ValueError("unequal sampling")
        if not r["control"]:
            per_step+=len(entries[name]["seeds"])*cfg["optimization"]["batch"]/r["first_200_positions_s"]
    factors=calibrate({name:v["gradient_medians"] for name,v in runs.items()},pilot["threshold"])
    hours={str(n):n*per_step/3600 for n in pilot["common_steps"]}
    common=max([int(n) for n,h in hours.items() if h<=pilot["target_gpu_hours"]]
               or [min(pilot["common_steps"])])
    frozen={}
    for alias,entry in entries.items():
        cfg=deepcopy(entry["cfg"])
        if cfg["encoder"]["train"]:
            cfg["optimization"]["updates"]=common
        for term,x in cfg["weights"].items():
            if x:
                cfg["weights"][term]=x*factors[term_key(alias,term)]["correction"]
        frozen[alias]=recipes.plain(cfg)
    return dict(common_steps=common,common_batch=base["optimization"]["batch"],
                estimates_gpu_h=hours,includes_gradient_profiling=True,
                corrections=factors,effective_configs=frozen)


def sealed(folder,payload):
    digest=sha(payload)
    side=folder.with_suffix(folder.suffix+".sha256")
    for path,body in ((folder,canonical(payload)),(side,(digest+"\n").encode())):
        if path.is_symlink():
            raise ValueError("invalid seal location")
        if path.exists():
            if path.read_bytes()!=body:
                raise ValueError("attempt to replace a sealed artifact")
        else:
            publication(path,body)
    return digest


def read_budget(path,matrix):
    doc=recipes.parse(path)
    side=path.with_suffix(".json.sha256")
    if (doc["schema"]!="dwm-f1-budget/1" or side.is_symlink() or
            file_sha(path)!=side.read_text().strip() or doc["matrix_sha256"]!=file_sha(matrix)):
        raise ValueError("F1 budget seal mismatch")
    entries=recipes.matrix(matrix)
    if {a:b["sha256"] for a,b in entries.items()}!=doc["source_configs"]:
        raise ValueError("configuration changed")
    if sha(freeze(entries,doc["runs"]))!=sha(doc["frozen"]):
        raise ValueError("nonreproducible pilot decision")
    for name,value in doc["frozen"]["effective_configs"].items():
        f=path.parent/"configs_F1"/("enc_"+name+".json")
        if (f.is_symlink() or file_sha(f)!=sha(value)
                or f.with_suffix(".json.sha256").read_text().strip()!=sha(value)):
            raise ValueError("effective recipe changed")
    return doc


def prerequisites(entries,rev):
    if not access.done("T-F1-01"):
        raise ValueError("data not approved")
    approved=[r for r in records(gates.gate_log()) if r["gate"]=="G-ENCODER-BASE"
              and r["code_rev"]==rev and r["command"]==gates.commands()["G-ENCODER-BASE"]]
    if not approved or not approved[-1]["passed"]:
        raise ValueError("missing encoder gate")
    evidence={}
    for name,v in entries.items():
        root=Path("/tmp")/("dwm_smoke_enc_"+name)
        attempts=[root/"run.json",*sorted(root.glob("attempt_*/run.json"))]
        for path in attempts:
            if not path.is_file() or path.is_symlink() or path.resolve().parent.parent not in (root,Path("/tmp")):
                continue
            r=recipes.parse(path)
            if (r["code_rev"]==rev and r["source_sha256"]==v["sha256"] and r["mode"]=="smoke"
                    and r["iterations"]==50 and r["updates"]==(0 if r["control"] else 50)
                    and r["alias"]==name and r["seed"]==0 and
                    r["log_sha256"]==file_sha(path.parent/"log.jsonl")):
                evidence[name]=file_sha(path)
        if name not in evidence:
            raise ValueError("missing 50-step smoke "+name)
    return evidence


def next_dir(base):
    if not base.exists():
        return base
    for i in range(1,10000):
        alt=base.with_name(base.name+f"_attempt_{i:04d}")
        if not alt.exists():
            return alt
    raise FileExistsError("attempt storage exhausted")


def existing(base,rev,source_hash,mode,budget_hash=None):
    if not base.parent.is_dir():
        return None
    for folder in (base,*sorted(base.parent.glob(base.name+"_attempt_*"))):
        path=folder/"run.json"
        if not path.exists():
            continue
        r=recipes.parse(path)
        if (r["code_rev"]!=rev or r["source_sha256"]!=source_hash or r["mode"]!=mode
                or r["budget_sha256"]!=budget_hash):
            continue
        if (folder.is_symlink() or file_sha(folder/"log.jsonl")!=r["log_sha256"]
            or file_sha(folder/"config.json")!=r["config_sha256"]
            or (folder/"config.json.sha256").read_text().strip()!=r["config_sha256"]):
            raise ValueError("invalid run metadata")
        for entry in r["files"].values():
            f=folder/entry["file"]
            if f.is_symlink() or f.resolve().parent!=folder.resolve() or file_sha(f)!=entry["sha256"]:
                raise ValueError("snapshot changed")
        if r["gradient_medians"]:
            obj=recipes.parse(folder/"gradient_norms.json")
            norms=np.asarray(obj["per_step"],dtype=np.float32)
            actual=dict(zip(obj["terms"],np.median(norms,axis=0).tolist()))
            if len(norms)!=r["iterations"] or actual!=r["gradient_medians"]:
                raise ValueError("changed gradient measurements")
        return folder,r
    return None


def pilot(matrix,out,steps):
    if out.resolve()!=(Path(os.environ["DWM_EXP"])/"F1/budget.json").resolve() or steps!=200:
        raise ValueError("unapproved pilot scope")
    if out.exists():
        read_budget(out,matrix)
        print("budget already sealed",file_sha(out))
        return
    entries=recipes.matrix(matrix)
    revision=code_revision()
    smoke=prerequisites(entries,revision)
    folder=Path(os.environ["DWM_CKPT"])/"enc_pilot"/revision
    runs,proof={},{}
    with train_encoder.data(entries["inv"]["cfg"]) as samples:
        for name,value in entries.items():
            cfg=value["cfg"]
            base=folder/name
            found=existing(base,revision,value["sha256"],"pilot")
            if found:
                directory,run=found
            else:
                directory=next_dir(base)
                run=train_encoder.run(cfg,cfg["pilot"]["seed"],directory,"pilot",samples,
                                      source_hash=value["sha256"],revision=revision)
                gc.collect()
            if counts(cfg,samples[2])!=run["parameters"]:
                raise ValueError("parameter accounting mismatch")
            runs[name]=run
            proof[name]=dict(run=str(directory/"run.json"),sha256=file_sha(directory/"run.json"))
    frozen=freeze(entries,runs)
    if revision!=code_revision():
        raise ValueError("pilot code changed during execution")
    doc=dict(schema="dwm-f1-budget/1",code_rev=revision,utc=utc(),matrix_sha256=file_sha(matrix),
             profiling_steps=steps,source_configs={k:v["sha256"] for k,v in entries.items()},
             smoke_sha256=smoke,runs=runs,evidence=proof,frozen=frozen)
    for name,value in frozen["effective_configs"].items():
        sealed(out.parent/"configs_F1"/("enc_"+name+".json"),value)
    print("sealed",sealed(out,doc),"steps",frozen["common_steps"],"GPU h",frozen["estimates_gpu_h"])
    read_budget(out,matrix)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--steps",type=int,required=True)
    parser.add_argument("--matrix",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    pilot(args.matrix,args.out,args.steps)


if __name__=="__main__":
    main()
