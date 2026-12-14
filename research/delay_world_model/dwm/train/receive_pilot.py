"""Local verification of F1 measurements. Does not launch any optimizer or simulator."""
from __future__ import annotations
import argparse
import json
import math
import os
from pathlib import Path
import re
import shutil
import numpy as np
from dwm.registry import access
from dwm.registry.records import records,append,canonical,sha,file_sha,publication,utc
from dwm.train import pilot,recipes
from dwm.train.pack_development import local_root
from dwm.train.pack_worker import approved_source,active_tree
from dwm.models.count import counts
from dwm.train.lease import GPU


def measures(root,record,source):
    """Transport digest and per-file digests are independent of any pickle input."""
    receipt=recipes.parse(root/"received.json")
    if sha(receipt)!=record["sha256"] or not record["success"]:
        raise ValueError("unsuccessful transfer")
    paths={}
    for row in receipt:
        p=root/row["name"]
        if (p.is_symlink() or p.resolve().parent!=p.parent or not p.resolve().is_relative_to(root.resolve())
                or p.stat().st_size!=row["size"] or file_sha(p)!=row["sha256"]):
            raise ValueError("changed download")
        paths[row["name"]]=p
    doc=recipes.parse(paths["measurements.json"])
    if (doc["source_revision"]!=source["source_revision"] or doc["worker_sha256"]!=source["worker_sha256"]
            or any(set(doc[k])!=set(recipes.VARIANTS) for k in ("smoke","pilot"))):
        raise ValueError("unapproved worker or missing measurements")
    receipts=records(paths["receipts.jsonl"])
    if len(receipts)!=20:
        raise ValueError("expected ten complete smoke runs and ten profiles")
    for row,(mode,name) in zip(receipts,((k,n) for k in ("smoke","pilot") for n in recipes.VARIANTS),strict=True):
        if (not row["success"] or row["mode"]!=mode or row["alias"]!=name or row["seed"]!=0
                or row["source_revision"]!=source["source_revision"]
                or row["worker_sha256"]!=source["worker_sha256"] or row["backend"]!="runpod"
                or row["device"]!="cuda" or not math.isfinite(row["seconds"]) or row["seconds"]<=0):
            raise ValueError("foreign receipt")
        if file_sha(paths[mode+"/"+name+"/run.json"])!=doc[mode][name]:
            raise ValueError("changed run")
    return doc,receipts


def validate(folder,r,cfg,alias,mode,study,expected_sha):
    total={"smoke":50,"pilot":200}[mode]
    control=not cfg["encoder"]["train"]
    updates=0 if control else total
    device=r["environment"]
    if (r["mode"]!=mode or r["alias"]!=alias or r["seed"]!=0 or r["source_sha256"]!=expected_sha
            or r["inputs"]!=study["inputs"] or r["train_index_sha"]!=study["train"]["selection"]
            or r["config_sha256"]!=sha(recipes.plain(cfg)) or r["control"]!=control
            or r["iterations"]!=total or r["updates"]!=updates or r["profile_steps"]!=total
            or r["positions"]!=total*cfg["optimization"]["batch"]
            or r["parameters"]!=counts(cfg,study["normalization"]) or r["budget_sha256"] is not None
            or (r["initial_encoder_sha256"]==r["final_encoder_sha256"])!=control
            or device["device"]!="cuda" or device["gpu"]!=GPU or not device["deterministic"]
            or device["numpy"]!="2.5.5" or device["platform"]!="Linux"
            or not device["python"].startswith("3.12.") or not device["torch"].startswith("2.9.1")
            or min(r[k] for k in ("peak_vram_bytes","peak_rss_bytes","profile_seconds",
                                  "first_200_positions_s","gpu_h","elapsed_s"))<=0
            or not math.isclose(r["gpu_h"]*3600,r["elapsed_s"],rel_tol=1e-8)
            or not math.isclose(r["positions"]/r["profile_seconds"],r["first_200_positions_s"],rel_tol=1e-8)):
        raise ValueError("incorrect experiment evidence "+alias+" "+mode)
    canonical(r)
    if mode=="smoke":
        if (set(r["files"])!={"step_0","final"} or r["gradient_medians"] or
                r["files"]["step_0"]["encoder_sha256"]!=r["initial_encoder_sha256"] or
                r["files"]["final"]["encoder_sha256"]!=r["final_encoder_sha256"]):
            raise ValueError("incorrect smoke checkpoints")
        for key,e in r["files"].items():
            if e["file"]!=key+".pt" or e["step"]!=(0 if key=="step_0" else updates):
                raise ValueError("incorrect smoke snapshot")
    elif r["files"]:
        raise ValueError("pilot weights should be discarded")
    valid=16*len(study["validation"]["stages"])
    if (r["validation"]["observations"]!=2*valid or r["validation"]["anchors"]!=valid
            or sum(r["validation"]["delays"].values())!=2*valid):
        raise ValueError("different validation panel")
    cfgopt=cfg["optimization"]
    log=records(folder/"log.jsonl")
    period=max(1,total//cfgopt["evaluation_count"])
    expected=[i for i in range(1,total+1) if i in (1,total) or i%period==0 or i%cfgopt["log_period"]==0]
    if [v["iteration"] for v in log]!=expected:
        raise ValueError("missing or unexpected log entries")
    for v in log:
        canonical(v)
        if (not v["train"] or v["positions_s"]<=0 or v["step"]!=(0 if control else v["iteration"])
                or bool(v.get("val_a"))!=(v["iteration"]%period==0 or v["iteration"]==total)):
            raise ValueError("invalid log record")
    c=cfg["sampling"]
    n=cfgopt["batch"]
    lengths=np.array(study["train"]["lengths"],np.int64)
    rng=np.random.default_rng(0)
    lower=15+c["margin"]
    prefix=np.cumsum(lengths-c["margin"]-max(c["delays"])-1-lower)
    f=rng.integers(prefix[-1],size=n)
    games=np.searchsorted(prefix,f,side="right")
    frames=lower+f-np.r_[0,prefix[:-1]][games]
    ports=rng.integers(2,size=n)
    rng.choice((4,),n)
    d=rng.choice(c["delays"],size=n,p=c["probabilities"])
    if r["first_draw"]!=sha([x.tolist() for x in (games,frames,ports,d)]):
        raise ValueError("different training sample")


def replicate(folder,destination):
    if destination.exists():
        if (not destination.is_dir() or destination.is_symlink()
                or {f.name:file_sha(f) for f in folder.iterdir()}!=
                   {f.name:file_sha(f) for f in destination.iterdir()}):
            raise ValueError("local results conflict")
        return
    destination.mkdir(parents=True,exist_ok=False)
    for f in sorted(folder.iterdir()):
        if f.is_symlink() or not f.is_file() or not re.fullmatch(r"[\w.-]+",f.name):
            raise ValueError("invalid measurement entry")
        dst=destination/f.name
        with f.open("rb") as src,dst.open("xb") as out:
            shutil.copyfileobj(src,out)
        if file_sha(f)!=file_sha(dst):
            raise ValueError("invalid local result copy")


def accept(name):
    if not re.fullmatch(r"f1-[a-f0-9]{24}",name):
        raise ValueError("unknown allocation")
    rev=approved_source()
    exp=Path(os.environ["DWM_EXP"])/"F1"
    reg=access.registry()
    ledger=[v for v in records(reg/"runpod_costs.jsonl") if v["lease"]==name]
    closed,=[v for v in ledger if v["event"]=="closed"]
    received,=[v for v in ledger if v["event"]=="received"]
    reserved,=[v for v in ledger if v["event"]=="reserved"]
    if not closed["allocated"] or not closed["removed"] or not closed["exited"]:
        raise ValueError("missing closure evidence")
    source=reserved["transfer"]
    if source["source_revision"]!=rev or source["stage"]!="T-F1-03":
        raise ValueError("active source has changed")
    path=local_root()/"development.json"
    if file_sha(path)!=source["development"]:
        raise ValueError("changed payload")
    study=recipes.parse(path)["studies"]
    entries=recipes.matrix(active_tree()/"configs/matrix_F1.json")
    ckpt=Path(os.environ["DWM_CKPT"])
    root=ckpt/"offsite"/name
    if root.resolve()!=Path(os.environ["G"]).resolve()/"dwm-ckpt/offsite"/name:
        raise ValueError("non-local download")
    doc,receipts=measures(root,received,source)
    runs={}
    envs=set()
    for mode in ("smoke","pilot"):
        for alias,entry in entries.items():
            f=root/mode/alias
            checked=pilot.existing(f,rev,entry["sha256"],mode)
            if checked is None or checked[0]!=f or checked[1]["code_rev"]!=rev:
                raise ValueError("no measurements "+alias)
            r=checked[1]
            validate(f,r,entry["cfg"],alias,mode,study[mode],entry["sha256"])
            if mode=="pilot":
                runs[alias]=r
            envs.add(sha(r["environment"]))
    if len(envs)!=1:
        raise ValueError("heterogeneous pilot environment")
    forecast=pilot.freeze(entries,runs)
    print("verified homogeneous profiles",forecast["common_steps"],forecast["estimates_gpu_h"])
    dest=ckpt/"enc_pilot"/rev
    for alias in entries:
        smoke=Path("/tmp")/("dwm_smoke_enc_"+alias)
        if smoke.is_symlink():
            raise ValueError("invalid smoke directory")
        # Separate attempts preserve every local smoke run, including pending ones.
        target=smoke/("attempt_runpod_"+name)
        replicate(root/"smoke"/alias,target)
        replicate(root/"pilot"/alias,dest/alias)
    if pilot.prerequisites(entries,rev)!=doc["smoke"]:
        raise ValueError("remote smoke records were not the selected set")
    cost=reg/"compute_log.jsonl"
    prev={(r.get("allocation"),r.get("mode"),r.get("alias")) for r in records(cost)}
    seconds=sum(r["seconds"] for r in receipts)
    for r in receipts:
        if (name,r["mode"],r["alias"]) in prev:
            continue
        append(cost,dict(r,schema="dwm-compute/1",phase="F1",allocation=name,
                   output=str(root/r["mode"]/r["alias"]),gpu_h=r["seconds"]/3600,farm_h=0,games=0,frames=0,
                   runpod_usd=closed["charged_upper_usd"]*r["seconds"]/seconds,
                   cost_mode="conservative upper bound allocated by runtime"))
    pilot.sealed(exp/"provider_evidence.json",dict(source=source,allocation=name,receipts=receipts,
                 download_sha256=received["sha256"],closure=closed,files=doc,environment_hashes=sorted(envs)))
    print("ready for local one-time freeze",rev)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--allocation",required=True)
    accept(cli.parse_args().allocation)
