"""Verify complete F1 runs by ordinal identity, never by scores. No remote operations."""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

from dwm.registry import access
from dwm.registry.records import records, append, sha, file_sha, canonical, code_revision
from dwm.train import matrix_source as proof, recipes, pilot, worker_matrix
from dwm.train.pack_development import local_root
from dwm.train.receive_pilot import replicate


PRODUCTS={"config.json","config.json.sha256","log.jsonl","run.json",
          "step_0.pt","step_500.pt","step_1000.pt","step_2000.pt","step_4000.pt","final.pt"}


def inventory(root,received,ordered,*,complete):
    download=root/"received.json"
    if download.is_symlink() or file_sha(download)!=received["sha256"]:
        raise ValueError("unapproved download")
    rows=recipes.parse(download)
    expected={"enc/"+key+"/"+f for key in ordered for f in PRODUCTS}
    expected.update(("progress.log","receipts.jsonl"))
    if complete:
        expected.add("F1/runs.json")
    if len(rows)!=len(expected) or {r["name"] for r in rows}!=expected:
        raise ValueError("unverified matrix product set")
    for row in rows:
        path=root/row["name"]
        if (path.resolve()!=path or not path.is_file() or path.stat().st_size!=row["size"]
                or not 0<row["size"]<=200*2**20 or file_sha(path)!=row["sha256"]):
            raise ValueError("altered file "+path.name)
    if {p.relative_to(root).as_posix() for p in root.rglob("*") if not p.is_dir()}!=expected|{"received.json"}:
        raise ValueError("unexpected file in local return directory")
    if not complete and b"ValueError: pairing lost" not in (root/"progress.log").read_bytes():
        raise ValueError("unreviewed job failure")


def check_receipt(row,key,r,source):
    if (row["mode"]!="matrix" or row["success"] is not True or row["device"]!="cuda"
            or row["backend"]!="runpod" or row["worker_sha256"]!=source["worker_sha256"]
            or row["source_revision"]!=source["source_revision"] or row["updates"]!=r["updates"]
            or row["alias"]!=r["alias"] or row["seed"]!=r["seed"]
            or row["output"]!="/workspace/f1/out/enc/"+key
            or not math.isfinite(row["seconds"]) or row["seconds"]<r["elapsed_s"]):
        raise ValueError("unverifiable worker receipt "+key)
    canonical(row)


def validate_receipt(name,document,source,ordered,*,complete):
    from dwm.train.run_matrix import verify_run
    from dwm.train.matrix_validation import validate
    root,t,received,closed=proof.deployed(name)
    if t!=source or received["success"] is not complete:
        raise ValueError("inconsistent status or deployment identity")
    inventory(root,received,ordered,complete=complete)
    receipts=records(root/"receipts.jsonl")
    study=recipes.parse(local_root()/"development.json")["studies"]["pilot"]
    budget_sha=sha(document)
    rev=document["code_rev"]
    verified={}
    measurements={}
    for key,row in zip(ordered,receipts,strict=True):
        alias,s=key.rsplit("_s",1)
        seed=int(s)
        entry=document["source_configs"][alias]
        cfg=recipes.unflatten(document["frozen"]["effective_configs"][alias])
        folder=root/"enc"/key
        found=pilot.existing(folder,rev,entry,"matrix",budget_sha)
        if found is None or found[0]!=folder:
            raise ValueError("different revision or missing matrix unit "+key)
        r=found[1]
        check_receipt(row,key,r,t)
        if r["environment"]!=document["runs"][alias]["environment"]:
            raise ValueError("hardware or software changed since calibration")
        verify_run(folder,r,cfg,alias,seed,study["inputs"])
        validate(folder,r,cfg,alias,seed,study,entry,budget_sha,rev)
        if seed==0 and r["initial_encoder_sha256"]!=document["runs"][alias]["initial_encoder_sha256"]:
            raise ValueError("unpaired calibration and matrix")
        verified[key]=r
        measurements[key]=file_sha(folder/"run.json")
        print("authenticated",key,r["updates"],measurements[key],flush=True)
    if complete:
        report=dict(source_revision=rev,measurements=measurements,budget_sha256=budget_sha,
                    worker_sha256=t["worker_sha256"])
        if (root/"F1/runs.json").read_bytes()!=canonical(report):
            raise ValueError("inconsistent measurement index")
    return dict(allocation=name,download_sha256=received["sha256"],source=t,closure=closed,
                complete=complete,ordered=ordered,measurements=measurements,receipts=receipts),verified


def check_paired(document,runs,expected):
    if list(runs)!=expected or len(runs)!=len(set(expected)):
        raise ValueError("incorrect coverage or order")
    init={}
    draws={}
    for key,run in runs.items():
        alias=run["alias"]
        if key!=f"{alias}_s{run['seed']}":
            raise ValueError("mislabelled run")
        cfg=recipes.unflatten(document["frozen"]["effective_configs"][alias])
        worker_matrix.check_pair(run,cfg["encoder"]["latent_dim"],run["seed"],init,draws)
    if len(expected)==16 and (len(init)!=4 or set(draws)!={0,1,2} or
            sum(x["control"] for x in runs.values())!=2):
        raise ValueError("unbalanced complete matrix")


def account(evidence):
    log=access.registry()/"compute_log.jsonl"
    past={(r.get("allocation"),r.get("alias"),r.get("seed")):r for r in records(log)}
    total=sum(r["seconds"] for r in evidence["receipts"])
    name=evidence["allocation"]
    root=Path(os.environ["DWM_CKPT"])/"offsite"/name
    for key,r in zip(evidence["ordered"],evidence["receipts"],strict=True):
        entry=dict(r,schema="dwm-compute/1",phase="F1",allocation=name,output=str(root/"enc"/key),
                   gpu_h=r["seconds"]/3600,farm_h=0,games=0,frames=0,
                   runpod_usd=evidence["closure"]["charged_upper_usd"]*r["seconds"]/total,
                   cost_mode="conservative upper bound allocated by runtime")
        identity=(name,r["alias"],r["seed"])
        if identity in past:
            if past[identity]!=entry:
                raise ValueError("conflicting cost evidence")
        else:
            append(log,entry)


def complete_order():
    return proof.keys(recipes.matrix(Path(os.environ["DWM"])/"configs/matrix_F1.json"))


def prefix(name,*,publish):
    document,t,worker,files=proof.original()
    order=complete_order()
    expected=order[:order.index("rnd128_s0")+1]
    if len(expected)!=12 or b'raise ValueError("pairing lost")' not in files["dwm/train/run_matrix.py"]:
        raise ValueError("unreviewed prefix")
    evidence,verified=validate_receipt(name,document,t,expected,complete=False)
    check_paired(document,verified,expected)
    doc=dict(schema="dwm-matrix-prefix/1",status="coordinator_failed",cause="pairing lost at rnd128_s0",
             evidence=evidence,order=order,remaining=order[len(expected):],budget_sha256=sha(document))
    path=Path(os.environ["DWM_EXP"])/"F1"/("prefix_"+name+".json")
    if publish:
        account(evidence)
        print("authenticated prefix",pilot.sealed(path,doc),doc["remaining"])
    if proof.sealed(path)!=doc:
        raise ValueError("changed prefix evidence")
    return doc,verified


def assemble(name,previous=None):
    if (Path(os.environ["DWM_EXP"])/"F1/runs.json").exists():
        raise ValueError("matrix already sealed")
    document,initial,_,_=proof.original()
    order=complete_order()
    combined={}
    allocations=[]
    if previous:
        partial,initial_rows=prefix(previous,publish=False)
        combined.update(initial_rows)
        allocations.append(partial["evidence"])
        from dwm.train.recover_matrix import continuation
        source=continuation(partial,create=False)
        todo=partial["remaining"]
    else:
        source=initial
        todo=order
    receipt,runs=validate_receipt(name,document,source,todo,complete=True)
    allocations.append(receipt)
    if set(combined)&set(runs):
        raise ValueError("duplicate observation")
    combined.update(runs)
    check_paired(document,combined,order)
    root=Path(os.environ["DWM_CKPT"])
    dst=root/"enc"
    if dst.resolve()!=Path(os.environ["G"]).resolve()/"dwm-ckpt/enc":
        raise ValueError("unapproved result directory")
    for a in allocations:
        account(a)
        for key in a["ordered"]:
            origin=root/"offsite"/a["allocation"]/"enc"/key
            replicate(origin,dst/key)
            if file_sha(dst/key/"run.json")!=a["measurements"][key]:
                raise ValueError("receipt changed")
    path=Path(os.environ["DWM_EXP"])/"F1/matrix_provider.json"
    storage=dict(schema="dwm-matrix-evidence/1",stage="T-F1-04",allocations=allocations,
                 code_rev=document["code_rev"],budget_sha256=sha(document),receiver_rev=code_revision(),
                 order=order,selection=None)
    print("verified matrix evidence",pilot.sealed(path,storage))


def ensure_collection(frozen):
    """Return authorized source and files, or fail before any training is possible."""
    exp=Path(os.environ["DWM_EXP"])/"F1"
    path=exp/"matrix_provider.json"
    reservations=[r for r in records(access.registry()/"runpod_costs.jsonl")
                  if r["event"]=="reserved" and r["transfer"]["stage"]=="T-F1-04"]
    if not reservations:
        raise ValueError("no allocated matrix")
    if not path.is_file():
        raise ValueError("deployed matrix requires verified complete receipts before collection")
    provider=proof.sealed(path)
    document,initial,_,_=proof.original()
    if (provider["schema"]!="dwm-matrix-evidence/1" or provider["stage"]!="T-F1-04" or
            provider["budget_sha256"]!=sha(frozen) or sha(frozen)!=sha(document) or
            provider["code_rev"]!=document["code_rev"] or provider["selection"] is not None
            or len(provider["allocations"]) not in (1,2)):
        raise ValueError("missing or inconsistent matrix evidence")
    expected=complete_order()
    names=[]
    identified={}
    for i,a in enumerate(provider["allocations"]):
        root,t,received,closed=proof.deployed(a["allocation"])
        if (closed!=a["closure"] or t!=a["source"] or received["sha256"]!=a["download_sha256"]
                or t["budget_sha256"]!=sha(document) or (i==0 and t!=initial)
                or t["source_revision"]!=provider["code_rev"] or
                received["success"] is not (i==len(provider["allocations"])-1)):
            raise ValueError("invalid allocation in matrix")
        if i:
            partial=proof.sealed(exp/("prefix_"+provider["allocations"][0]["allocation"]+".json"))
            if (t["prefix_sha256"]!=sha(partial) or partial["evidence"]!=provider["allocations"][0]
                    or partial["remaining"]!=a["ordered"]):
                raise ValueError("continuation changed")
        inventory(root,received,a["ordered"],complete=a["complete"])
        for key in a["ordered"]:
            folder=Path(os.environ["DWM_CKPT"])/"enc"/key
            if (key not in expected or key in names or folder.is_symlink() or
                    file_sha(root/"enc"/key/"run.json")!=a["measurements"][key] or
                    file_sha(folder/"run.json")!=a["measurements"][key] or
                    any(folder.parent.glob(folder.name+"_attempt_*"))):
                raise ValueError("unverified local run")
            names.append(key)
            identified[key]=recipes.parse(folder/"run.json")
    if provider["order"]!=names or names!=expected:
        raise ValueError("invalid coverage")
    check_paired(document,identified,names)
    return provider["code_rev"],sha(provider),identified


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--allocation",required=True)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument("--verify-prefix",action="store_true")
    mode.add_argument("--previous")
    args=parser.parse_args()
    if args.verify_prefix:
        prefix(args.allocation,publish=True)
    else:
        assemble(args.allocation,args.previous)


if __name__=="__main__":
    main()
