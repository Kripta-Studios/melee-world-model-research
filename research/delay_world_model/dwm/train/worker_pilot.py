"""Produce raw profile evidence on the worker. Only the local authority may freeze it."""
import argparse
import gc
import os
from pathlib import Path
from dwm.registry.records import canonical,publication,file_sha
from dwm.train import train_encoder, recipes
from dwm.train.worker_bindings import root,proof,code_revision


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--steps",type=int,required=True)
    parser.add_argument("--matrix",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    base=root().parent/"out"
    if args.out.resolve()!=base/"measurements.json" or args.steps!=200:
        raise ValueError("unapproved measurements or output")
    entries=recipes.matrix(args.matrix)
    revision=code_revision()
    smoke={}
    for name,e in entries.items():
        d=Path("/tmp/dwm_smoke_enc_"+name)
        r=recipes.parse(d/"run.json")
        if (r["mode"]!="smoke" or r["seed"]!=0 or r["code_rev"]!=revision or r["iterations"]!=50
                or r["alias"]!=name or r["updates"]!=(0 if r["control"] else 50)
                or e["sha256"]!=r["source_sha256"] or r["log_sha256"]!=file_sha(d/"log.jsonl")):
            raise ValueError("missing or changed smoke evidence")
        smoke[name]=file_sha(d/"run.json")
    runs={}
    with train_encoder.data(entries["inv"]["cfg"]) as samples:
        for name,value in entries.items():
            cfg=value["cfg"]
            path=base/"pilot"/name
            train_encoder.run(cfg,cfg["pilot"]["seed"],path,"pilot",samples,
                              source_hash=value["sha256"],revision=revision)
            runs[name]=file_sha(path/"run.json")
            print("measured",name,runs[name],flush=True)
            gc.collect()
    publication(args.out,canonical(dict(source_revision=revision,smoke=smoke,pilot=runs,
                                       worker_sha256=os.environ["DWM_WORKER_DIGEST"])))


if __name__=="__main__":
    main()
