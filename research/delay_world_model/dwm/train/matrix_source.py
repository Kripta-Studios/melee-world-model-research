"""Verify the frozen historical source of each F1 allocation without executing an archive."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import tarfile

from dwm.registry import access
from dwm.registry.records import records,sha,canonical,file_sha
from dwm.train import matrix_archive,pack_worker,recipes,pilot
from dwm.train.pack_development import local_root


def check_release(t):
    if not re.fullmatch("[0-9a-f]{64}",t["archive"]):
        raise ValueError("invalid code digest")
    path=local_root()/("code_"+t["archive"]+".tar")
    if path.is_symlink() or file_sha(path)!=t["archive"]:
        raise ValueError("changed transfer archive")
    files={}
    with tarfile.open(path,"r:") as arc:
        for obj in arc:
            if (not obj.isfile() or not re.fullmatch(r"(?:[a-zA-Z0-9_-]+/)*[\w-]+\.(?:py|json)",obj.name)
                    or obj.name in files or obj.size>5*2**20):
                raise ValueError("unapproved release content")
            files[obj.name]=arc.extractfile(obj).read()
    raw=files.pop("worker.json")
    worker=json.loads(raw)
    if (canonical(worker)!=raw or sha(worker)!=t["worker_sha256"] or
            worker["source_revision"]!=t["source_revision"] or worker["gate"]!=t["gate"]
            or worker["stage"]!="T-F1-04" or worker["data_sha256"]!=t["development"]
            or worker["budget_sha256"]!=t["budget_sha256"] or
            worker["files"]!={k:hashlib.sha256(v).hexdigest() for k,v in files.items()}):
        raise ValueError("inconsistent worker provenance")
    return worker,files


def sealed(path):
    if (path.is_symlink() or path.with_suffix(path.suffix+".sha256").is_symlink() or
            file_sha(path)!=path.with_suffix(path.suffix+".sha256").read_text().strip()):
        raise ValueError("invalid seal for "+path.name)
    doc=recipes.parse(path)
    if sha(doc)!=file_sha(path):
        raise ValueError("noncanonical document")
    return doc


def original():
    if not all(access.done(k) for k in ("T-F1-02","T-F1-03")):
        raise ValueError("unapproved matrix")
    exp=Path(os.environ["DWM_EXP"])/"F1"
    matrix=Path(os.environ["DWM"])/"configs/matrix_F1.json"
    document=pilot.read_budget(exp/"budget.json",matrix)
    rev=document["code_rev"]
    base=matrix_archive.archived(rev)
    launch=matrix_archive.approved(Path(os.environ["G"]),rev)
    t=sealed(local_root()/("matrix_"+sha(document)+".json"))
    pilot_proof=sealed(exp/"provider_evidence.json")
    if (t!=launch or not pilot_proof["closure"]["removed"] or not pilot_proof["closure"]["exited"] or
            t["budget_sha256"]!=sha(document) or t["development"]!=pilot_proof["source"]["development"]
            or file_sha(local_root()/"development.json")!=t["development"]):
        raise ValueError("different source, calibration or transfer")
    for name in (("dwm/train/recipes.py dwm/train/pilot.py dwm/train/encoder_data.py "
                  "dwm/train/train_encoder.py dwm/models/encoders.py dwm/models/inverse.py "
                  "dwm/models/heads.py dwm/models/regularizers.py dwm/models/count.py "
                  "dwm/registry/records.py dwm/data/windows.py dwm/data/mirror.py "
                  "dwm/data/statistics.py configs/matrix_F1.json").split()+
                 ["configs/enc_"+n+".json" for n in recipes.VARIANTS]):
        current=Path(os.environ["DWM"])/name
        if current.is_symlink() or file_sha(current)!=file_sha(base/name):
            raise ValueError("numerical change since deployment "+name)
    for name,symbols in (("dwm/eval/probes.py","weight_digest read_stats"),
                         ("dwm/train/run_matrix.py","verify_run")):
        if pack_worker.select(Path(os.environ["DWM"])/name,symbols)!=pack_worker.select(base/name,symbols):
            raise ValueError("receipt checker changed after launch")
    worker,files=check_release(t)
    effective=json.loads(files["effective.json"])
    if (worker["parent_worker"]!=pilot_proof["source"]["worker_sha256"]
            or effective!=dict(sha256=sha(document),source_revision=rev,configs=document["source_configs"],
                effective=document["frozen"]["effective_configs"],updates=document["frozen"]["common_steps"])
            or worker["source_files"]["preexisting"]!=pack_worker.auxiliary_sources()["preexisting"]):
        raise ValueError("different pilot, configuration or external evaluator")
    return document,t,worker,files


def keys(entries):
    return [f"{n}_s{seed}" for n,entry in entries.items() for seed in entry["seeds"]]


def deployed(name):
    if not re.fullmatch("f1-[a-f0-9]{24}",name):
        raise ValueError("unexpected allocation")
    lines=[x for x in records(access.registry()/"runpod_costs.jsonl") if x["lease"]==name]
    one=lambda event: [r for r in lines if r["event"]==event]
    reserved,=one("reserved")
    received,=one("received")
    closed,=one("closed")
    if (not closed["exited"] or not closed["removed"] or not closed["allocated"]
            or reserved["transfer"]["stage"]!="T-F1-04" or len(one("uploaded"))!=1):
        raise ValueError("missing upload or closure")
    root=Path(os.environ["DWM_CKPT"])/"offsite"/name
    if root.resolve(strict=True)!=Path(os.environ["G"]).resolve()/"dwm-ckpt/offsite"/name:
        raise ValueError("unexpected local result directory")
    return root,reserved["transfer"],received,closed
