"""Train only the missing runs in the sealed F1 matrix. Derive a manifest from evidence."""
import argparse
import gc
import os
from pathlib import Path
from dwm.registry import access
from dwm.registry.records import code_revision,file_sha,sha,records
from dwm.train import recipes,pilot,train_encoder


def verify_run(folder,r,cfg,alias,seed,inputs):
    selected={"step_"+str(step) for step in cfg["optimization"]["checkpoints"]}|{"final"}
    if (r["mode"]!="matrix" or r["alias"]!=alias or r["seed"]!=seed or
            r["updates"]!=cfg["optimization"]["updates"] or r["control"]==cfg["encoder"]["train"]
            or r["config_sha256"]!=sha(recipes.plain(cfg)) or r["inputs"]!=inputs or set(r["files"])!=selected):
        raise ValueError("incomplete or foreign matrix record")
    for step,record in r["files"].items():
        expected=(r["updates"] if step=="final" else int(step.split("_")[1]))
        if r["control"]:
            expected=0
        if record["file"]!=step+".pt" or record["step"]!=expected:
            raise ValueError("invalid step identity")
        path=folder/record["file"]
        if path.is_symlink() or file_sha(path)!=record["sha256"]:
            raise ValueError("checkpoint failed verification")
    if (r["initial_encoder_sha256"]!=r["files"]["step_0"]["encoder_sha256"] or
            r["final_encoder_sha256"]!=r["files"]["final"]["encoder_sha256"]):
        raise ValueError("endpoint identity mismatch")
    if r["control"] and any(f["encoder_sha256"]!=r["initial_encoder_sha256"] for f in r["files"].values()):
        raise ValueError("frozen encoder changed")
    return dict(alias=alias,seed=seed,control=r["control"],directory=str(folder),
                config=str(folder/"config.json"),config_sha256=r["config_sha256"],
                run=str(folder/"run.json"),run_sha256=file_sha(folder/"run.json"),
                params=r["parameters"],snapshots=r["files"],updates=r["updates"],
                sha256=r["files"]["final"]["sha256"],path=str(folder/"final.pt"))


def execute(matrix,out,manifest):
    if not all(access.done(t) for t in ("T-F1-02","T-F1-03")):
        raise ValueError("the evaluator and the calibrated budget must be approved")
    root=Path(os.environ["DWM_CKPT"])/"enc"
    exp=Path(os.environ["DWM_EXP"])/"F1"
    if out.resolve()!=root.resolve() or out.is_symlink() or manifest.resolve()!=(exp/"runs.json").resolve():
        raise ValueError("unapproved matrix destination")
    budget=exp/"budget.json"
    frozen=pilot.read_budget(budget,matrix)
    budget_hash=file_sha(budget)
    collector=code_revision()
    ledger=access.registry()/"runpod_costs.jsonl"
    deployed=ledger.is_file() and any(
        r["event"]=="reserved" and r["transfer"]["stage"]=="T-F1-04" for r in records(ledger))
    evidence=exp/"matrix_provider.json"
    if deployed or evidence.exists() or evidence.is_symlink() or (exp/"provider_evidence.json").exists():
        from dwm.train.receive_matrix import ensure_collection
        rev,provider_hash,verified=ensure_collection(frozen)
    else:
        rev,provider_hash,verified=collector,None,None
        if rev!=frozen["code_rev"]:
            raise ValueError("the local trainer changed after the pilot")
    entries=recipes.matrix(matrix)
    runs={}
    seeds={}
    with train_encoder.data(entries["inv"]["cfg"]) as samples:
        for name,value in entries.items():
            cfg=recipes.unflatten(frozen["frozen"]["effective_configs"][name])
            for seed in value["seeds"]:
                key=f"{name}_s{seed}"
                base=out/key
                found=pilot.existing(base,rev,value["sha256"],"matrix",budget_hash)
                if verified is not None and (not found or found[0]!=base or found[1]!=verified[key]):
                    raise ValueError("deployed runs are verification only, missing or changed "+key)
                if found is None:
                    folder=pilot.next_dir(base)
                    report=train_encoder.run(cfg,seed,folder,"matrix",samples,
                                  source_hash=value["sha256"],revision=rev,budget_sha=budget_hash)
                    gc.collect()
                else:
                    folder,report=found
                runs[key]=verify_run(folder,report,cfg,name,seed,samples[3])
                signature=report["initial_encoder_sha256"]
                group=(cfg["encoder"]["latent_dim"],seed)
                if seeds.setdefault(group,signature)!=signature:
                    raise ValueError("model initialization was not paired")
                if not report["control"] and not report["first_draw"]:
                    raise ValueError("training has no recorded sample")
                print("verified matrix run",key,report["updates"],runs[key]["sha256"],flush=True)
    if len(runs)!=16 or sum(r["control"] for r in runs.values())!=2 or collector!=code_revision():
        raise ValueError("invalid matrix size or changed code")
    doc=dict(schema="dwm-runs/1",phase="F1",code_rev=rev,runs=runs,budget_sha256=budget_hash,
             optimization_steps=frozen["frozen"]["common_steps"],matrix_sha256=file_sha(matrix),
             inputs=samples[3],selection=None)
    if verified is not None:
        if file_sha(evidence)!=provider_hash:
            raise ValueError("matrix provenance changed during collection")
        doc["provider_sha256"]=provider_hash
        doc["collector_rev"]=collector
    print("verified runs",pilot.sealed(manifest,doc))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--matrix",required=True,type=Path)
    parser.add_argument("--out",required=True,type=Path)
    parser.add_argument("--manifest",required=True,type=Path)
    args=parser.parse_args()
    execute(args.matrix,args.out,args.manifest)


if __name__=="__main__":
    main()
