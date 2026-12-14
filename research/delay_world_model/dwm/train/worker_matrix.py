"""Execute the full sealed matrix on a single authorized worker. No local selection."""
from __future__ import annotations
import argparse
import gc
import os
from pathlib import Path
from dwm.registry.records import canonical,publication,file_sha,sha
from dwm.train import train_encoder, recipes
from dwm.train.worker_bindings import root,proof,code_revision


def check_pair(report,width,seed,init,draws):
    digest=report["initial_encoder_sha256"]
    if init.setdefault((width,seed),digest)!=digest:
        raise ValueError("unpaired encoder initialization")
    first=report["first_draw"]
    if report["control"]:
        if first is not None or report["iterations"] or report["updates"]:
            raise ValueError("random control was sampled or updated")
    elif not first or draws.setdefault(seed,first)!=first:
        raise ValueError("unpaired first training sample")


def remaining(entries,prefix):
    order=[f"{name}_s{seed}" for name,v in entries.items() for seed in v["seeds"]]
    if len(order)!=16 or prefix!=order[:len(prefix)] or len(prefix)>=len(order):
        raise ValueError("unapproved continuation schedule")
    return order[len(prefix):]


def execute(matrix,out,manifest):
    base=root().parent/"out"
    if out.resolve()!=base/"enc" or manifest.resolve()!=base/"F1/runs.json":
        raise ValueError("unapproved matrix paths")
    entries=recipes.matrix(matrix)
    auth=proof()
    if auth["stage"]!="T-F1-04":
        raise ValueError("unauthorized comparison")
    budget=recipes.parse(root()/"effective.json")
    if (budget["sha256"]!=auth["budget_sha256"] or auth["source_revision"]!=budget["source_revision"]
            or budget["configs"]!={k:v["sha256"] for k,v in entries.items()}
            or set(budget["effective"])!=set(entries)):
        raise ValueError("invalid frozen matrix")
    revision=code_revision()
    todo=remaining(entries,budget.get("skip_prefix",[]))
    hashes={}
    init={}
    draws={}
    with train_encoder.data(entries["inv"]["cfg"]) as samples:
        for name,value in entries.items():
            cfg=recipes.unflatten(budget["effective"][name])
            if cfg["optimization"]["updates"]!=(budget["updates"] if cfg["encoder"]["train"] else 0):
                raise ValueError("incorrect effective update count")
            for seed in value["seeds"]:
                key=f"{name}_s{seed}"
                if key not in todo:
                    continue
                folder=out/key
                report=train_encoder.run(cfg,seed,folder,"matrix",samples,
                         source_hash=value["sha256"],revision=revision,budget_sha=budget["sha256"])
                if (report["updates"]!=cfg["optimization"]["updates"] or
                        set(report["files"])!={"step_0","step_500","step_1000","step_2000","step_4000","final"}):
                    raise ValueError("missing snapshot")
                check_pair(report,cfg["encoder"]["latent_dim"],seed,init,draws)
                hashes[key]=file_sha(folder/"run.json")
                print("measured",key,hashes[key],flush=True)
                gc.collect()
    if list(hashes)!=todo:
        raise ValueError("incomplete matrix")
    publication(manifest,canonical(dict(source_revision=revision,measurements=hashes,
                          budget_sha256=budget["sha256"],worker_sha256=os.environ["DWM_WORKER_DIGEST"])))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--matrix",required=True,type=Path)
    parser.add_argument("--out",required=True,type=Path)
    parser.add_argument("--manifest",required=True,type=Path)
    args=parser.parse_args()
    execute(args.matrix,args.out,args.manifest)
