"""Data binding for the isolated F1 worker. No registry, network or credentials."""
from __future__ import annotations
from contextlib import contextmanager
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time

import numpy as np
from dwm.registry.records import append,canonical,sha,file_sha,utc


def root():
    return Path(os.environ["DWM"]).resolve()


def proof():
    folder=root()
    path=folder/"worker.json"
    if file_sha(path)!=os.environ["DWM_WORKER_DIGEST"]:
        raise ValueError("unapproved worker")
    receipt=json.loads(path.read_bytes())
    for name,digest in receipt["files"].items():
        f=folder/name
        if not f.resolve().is_relative_to(folder) or f.is_symlink() or file_sha(f)!=digest:
            raise ValueError("invalid worker source "+name)
    return receipt


def code_revision():
    return proof()["source_revision"]


def local_data():
    base=root().parent/"data"
    f=base/"development.json"
    if f.is_symlink() or file_sha(f)!=proof()["data_sha256"]:
        raise ValueError("unapproved payload")
    doc=json.loads(f.read_bytes())
    if (doc["schema"]!="dwm-f1-development/1" or set(doc["files"])!={"rpar_train","val_a"}
            or set(doc["studies"])!={"smoke","pilot"}):
        raise ValueError("unexpected data layout")
    return base,doc


def inflate():
    base,doc=local_data()
    for split,count in (("rpar_train",512),("val_a",128)):
        entry=doc["files"][split]
        src=base/(split+".f32.gz")
        target=base/(split+".f32")
        if (src.is_symlink() or target.is_symlink() or src.name!=entry["name"]
                or entry["games"]!=count or src.stat().st_size!=entry["bytes"]
                or file_sha(src)!=entry["compressed_sha256"]):
            raise ValueError("development payload mismatch")
        if not target.exists():
            h=hashlib.sha256()
            remaining=entry["original_bytes"]
            if not 0<remaining<2*2**30:
                raise ValueError("unbounded output")
            with gzip.open(src,"rb") as stream, target.open("xb") as dst:
                while remaining:
                    data=stream.read(min(remaining,4*2**20))
                    if not data:
                        raise ValueError("unexpected end")
                    h.update(data)
                    dst.write(data)
                    remaining-=len(data)
                if stream.read(1) or h.hexdigest()!=entry["raw_sha256"]:
                    raise ValueError("invalid physical prefix")
        if file_sha(target)!=entry["raw_sha256"]:
            raise ValueError("altered rows")
        target.chmod(0o400)
        print("verified",split,count,entry["original_bytes"],flush=True)


def safe_disk():
    for path in (root(),Path("/tmp")):
        if shutil.disk_usage(path).free<20*2**30:
            raise OSError("insufficient free disk on worker")


def capacity():
    """Use the tighter of host available memory and the process cgroup."""
    available=next(int(s.split()[1])*1024 for s in Path("/proc/meminfo").read_text().splitlines()
                   if s.startswith("MemAvailable:"))
    for name,used in (("memory.max","memory.current"),("memory/memory.limit_in_bytes","memory/memory.usage_in_bytes")):
        p=Path("/sys/fs/cgroup")/name
        if p.exists() and p.read_text().strip()!="max":
            limit=int(p.read_text())
            current=int((Path("/sys/fs/cgroup")/used).read_text())
            available=min(available,limit-current)
    safe_disk()
    if available<5*2**30:
        raise MemoryError("insufficient worker RAM")
    return available


class Slice:
    real=True
    closed=False
    def __init__(self,base,study,split,entry,count):
        from dwm.data.windows import gather
        self.split=split
        labels="train" if split=="rpar_train" else "validation"
        d=study[labels]
        self.lengths=np.asarray(d["lengths"],np.int64)
        self.starts=self.lengths.cumsum()-self.lengths
        self.stages=np.asarray(d["stages"],np.int64)
        self.index_sha=d["selection"]
        self.inputs=study["inputs"]["train" if labels=="train" else "val"]
        self.games=tuple(range(count))
        self.anchors=None if labels=="train" else np.asarray(study["anchors"],np.int64)
        source=base/(split+".f32")
        n=int(self.lengths.sum())
        if (len(self.lengths)!=count or len(self.stages)!=count or (self.lengths<300).any()
                or (self.stages<0).any() or (self.stages>5).any()
                or self.index_sha!=self.inputs["selection"]
                or source.is_symlink() or source.stat().st_size!=entry["original_bytes"]
                or source.stat().st_size<n*376 or file_sha(source)!=entry["raw_sha256"]):
            raise ValueError("invalid selection or changed compact rows")
        self._packed=np.memmap(source,dtype="<f4",mode="r",shape=(n,94))
        self.gather=gather.__get__(self)


def eval_anchors(blk,D,stride=4,margin=120,seed=20261212,count=16):
    if (blk.split,D,stride,margin,seed,count)!=("val_a",4,4,120,20261212,16):
        raise ValueError("noncanonical validation anchors")
    rng=np.random.default_rng(seed)
    got=[]
    for i,n in enumerate(blk.lengths):
        f=np.arange(margin+15,int(n)-margin-19,stride,dtype=np.int64)
        got.extend((i,int(x)) for x in rng.choice(f,count,replace=False))
    if not np.array_equal(blk.anchors,got):
        raise ValueError("different validation anchors")
    return blk.anchors.copy()


def compare_train_key(info,games):
    mode={16:"smoke",512:"pilot"}[len(games)]
    study=local_data()[1]["studies"][mode]
    if (info["train_index_sha"]!=study["train"]["selection"]
            or info["train_games"]!=len(games) or info!=study["normalization"]
            or sha(info)!=study["inputs"]["stats_sha256"]):
        raise ValueError("different training statistics")


@contextmanager
def data(cfg,train_limit=None,val_limit=None):
    from dwm.train.encoder_data import Validation
    capacity()
    base,doc=local_data()
    mode={(16,8):"smoke",(None,None):"pilot"}[(train_limit,val_limit)]
    nt,nv=(16,8) if mode=="smoke" else (512,128)
    item=doc["studies"][mode]
    train=Slice(base,item,"rpar_train",doc["files"]["rpar_train"],nt)
    val=Slice(base,item,"val_a",doc["files"]["val_a"],nv)
    validation=Validation(val,cfg)
    info=item["normalization"]
    compare_train_key(info,train.games)
    if validation.signature!=item["inputs"]["val_anchors"]:
        raise ValueError("wrong validation sample")
    yield train,validation,info,item["inputs"]


def log_cost(mode,alias,seed,elapsed,device,success,where,steps):
    append(root().parent/"receipts.jsonl",dict(mode=mode,alias=alias,seed=seed,utc=utc(),
           seconds=elapsed,device=device,success=success,output=str(where),updates=steps,
           source_revision=code_revision(),worker_sha256=os.environ["DWM_WORKER_DIGEST"],
           backend="runpod",runpod_usd=None))


def cpu_parity():
    """Synthetic cross-environment equivalence. Does not read the replay files."""
    from dwm.train.worker_check import signature
    print(json.dumps(signature(),sort_keys=True,allow_nan=False))


if __name__=="__main__":
    if sys.argv[1:]==["--parity"]:
        cpu_parity()
    elif sys.argv[1:]==["--verify"]:
        capacity()
        import torch
        if (not torch.cuda.is_available() or torch.cuda.device_count()!=1
                or not torch.cuda.is_bf16_supported()):
            raise RuntimeError("unsupported training GPU")
        print("dependencies",sys.version.split()[0],torch.__version__,np.__version__,torch.cuda.get_device_name(0))
        inflate()
    else:
        raise ValueError("unknown worker task")
