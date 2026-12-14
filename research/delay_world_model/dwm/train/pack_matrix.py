"""Bind the one-shot encoder budget to the same numerical worker used for profiling."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile

from dwm.registry import access
from dwm.registry.records import records,canonical,sha,file_sha,publication
from dwm.train import pack_worker as pw,recipes,pilot,lease
from dwm.train.pack_development import local_root


def ready():
    if not all(access.done(k) for k in ("T-F1-02","T-F1-03")):
        raise ValueError("matrix requires approved evaluator and pilot")
    exp=Path(os.environ["DWM_EXP"])/"F1"
    if (exp/"runs.json").exists():
        raise ValueError("matrix already sealed")
    base=pw.active_tree()
    for name in ("dwm/train/run_matrix.py","dwm/train/pilot.py"):
        if file_sha(base/name)!=file_sha(Path(os.environ["DWM"])/name):
            raise ValueError("different comparative routine")
    document=pilot.read_budget(exp/"budget.json",base/"configs/matrix_F1.json")
    evidence=recipes.parse(exp/"provider_evidence.json")
    if (file_sha(exp/"provider_evidence.json")!=(exp/"provider_evidence.json.sha256").read_text().strip()
            or evidence["source"]["source_revision"]!=document["code_rev"]
            or not evidence["closure"]["removed"] or not evidence["closure"]["exited"]):
        raise ValueError("homogeneous comparison requires the verified worker measurements")
    if pw.approved_source()!=document["code_rev"]:
        raise ValueError("code changed since calibration")
    if any(v["environment"]["gpu"]!=lease.GPU for v in document["runs"].values()):
        raise ValueError("heterogeneous devices")
    return document,evidence


def build_files(document,evidence):
    root=local_root()
    rev=document["code_rev"]
    gate=pw.approved(rev)
    hashes=evidence["source"]
    first=root/("code_"+hashes["archive"]+".tar")
    if first.is_symlink() or file_sha(first)!=hashes["archive"]:
        raise ValueError("unknown calibration archive")
    import tarfile
    with tarfile.open(first,"r:") as src:
        body=src.extractfile("worker.json").read(200000)
    initial=json.loads(body)
    files=pw.sources()
    if (sha(initial)!=hashes["worker_sha256"] or initial["data_sha256"]!=file_sha(root/"development.json")
            or initial["files"]!={k:hashlib.sha256(v).hexdigest() for k,v in files.items()}
            or initial["source_revision"]!=rev or initial["gate"]!=gate):
        raise ValueError("different model, loader or inputs")
    del files["dwm/train/pilot.py"]
    tools=Path(__file__).parent
    files["workflow.py"]=(tools/"worker_matrix_flow.py").read_bytes()
    files["dwm/train/run_matrix.py"]=(tools/"worker_matrix.py").read_bytes()
    for k in ("workflow.py","dwm/train/run_matrix.py"):
        compile(files[k],k,"exec")
    budget=dict(sha256=sha(document),source_revision=rev,configs=document["source_configs"],
                effective=document["frozen"]["effective_configs"],updates=document["frozen"]["common_steps"])
    files["effective.json"]=canonical(budget)
    return files,initial


def build():
    document,evidence=ready()
    rev=document["code_rev"]
    root=local_root()
    files,initial=build_files(document,evidence)
    work=Path(tempfile.mkdtemp(prefix="matrix_parity_",dir=root))
    pw.emit(work,files)
    parity=pw.verify_parity(work)
    if parity!=initial["parity"] or rev!=pw.approved_source():
        raise ValueError("different optimizer or synthetic features")
    gate=pw.approved(rev)
    receipt=dict(schema="dwm-worker/1",stage="T-F1-04",source_revision=rev,gate=gate,
               files={k:hashlib.sha256(v).hexdigest() for k,v in files.items()},parity=parity,
               data_sha256=initial["data_sha256"],budget_sha256=sha(document),parent_worker=sha(initial),
               source_files=pw.auxiliary_sources())
    files["worker.json"]=canonical(receipt)
    digest=pw.archive(root,files)
    transfer=dict(worker_sha256=sha(receipt),archive=digest,source_revision=rev,gate=gate,
                  development=receipt["data_sha256"],stage=receipt["stage"],budget_sha256=sha(document))
    pilot.sealed(root/("matrix_"+sha(document)+".json"),transfer)
    print("ready",sha(transfer),digest)


def stage():
    root=local_root()
    doc,evidence=ready()
    f=root/("matrix_"+sha(doc)+".json")
    t=recipes.parse(f)
    if (file_sha(f)!=f.with_suffix(".json.sha256").read_text().strip() or
            t["budget_sha256"]!=sha(doc) or t["source_revision"]!=doc["code_rev"]
            or t["gate"]!=pw.approved(doc["code_rev"]) or t["stage"]!="T-F1-04"):
        raise ValueError("unapproved release")
    files,init=build_files(doc,evidence)
    tar=root/("code_"+t["archive"]+".tar")
    import tarfile
    if tar.is_symlink() or file_sha(tar)!=t["archive"]:
        raise ValueError("altered code")
    with tarfile.open(tar,mode="r:") as src:
        body=src.extractfile("worker.json").read(200000)
    r=json.loads(body)
    if (sha(r)!=t["worker_sha256"] or r["parity"]!=init["parity"] or r["stage"]!="T-F1-04"
            or r["source_revision"]!=doc["code_rev"] or r["budget_sha256"]!=sha(doc)
            or r["source_files"]!=pw.auxiliary_sources() or r["data_sha256"]!=init["data_sha256"]):
        raise ValueError("unapproved binding")
    files["worker.json"]=canonical(r)
    if pw.archive(root,files)!=t["archive"]:
        raise ValueError("different code")
    return payload(t,tar,init)


def payload(t,tar,init):
    root=local_root()
    if (tar.is_symlink() or tar!=root/("code_"+t["archive"]+".tar")
            or file_sha(tar)!=t["archive"]):
        raise ValueError("unapproved matrix transfer")
    items=[dict(name="code.tar",size=tar.stat().st_size,sha256=t["archive"])]
    paths=[tar]
    data=root/"development.json"
    payload=recipes.parse(data)
    if sha(payload)!=t["development"] or sha(payload)!=init["data_sha256"]:
        raise ValueError("not the approved development dataset")
    items.append(dict(lease.flat_file(root,data.name,data.stat().st_size,sha(payload)),name="data/"+data.name))
    paths.append(data)
    for split,n in (("rpar_train",512),("val_a",128)):
        entry=payload["files"][split]
        name=split+".f32.gz"
        if entry["name"]!=name or entry["games"]!=n:
            raise ValueError("unexpected selection")
        items.append(dict(lease.flat_file(root,name,entry["bytes"],entry["compressed_sha256"]),name="data/"+name))
        paths.append(root/name)
    for fn,size,digest in lease.WHEELS:
        name="wheels/"+fn
        items.append(lease.flat_file(root,name,size,digest))
        paths.append(root/name)
    if len(paths)!=6 or sum(i["size"] for i in items)>500*2**20:
        raise ValueError("unexpected transfer volume")
    return t,paths,items


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    flags=cli.add_mutually_exclusive_group()
    flags.add_argument("--execute",action="store_true")
    flags.add_argument("--verify",action="store_true")
    args=cli.parse_args()
    if not (args.execute or args.verify):
        build()
    release=stage()
    print("verified matrix inputs",len(release[1]),sha(release[0]),flush=True)
    if args.execute:
        lease.deploy(*release)
