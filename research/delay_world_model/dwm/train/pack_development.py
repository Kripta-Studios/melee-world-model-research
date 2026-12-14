"""Build the F1 development-only payload locally. This module has no network access."""
from __future__ import annotations
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import time

import numpy as np

from dwm.data import mirror, statistics, windows
from dwm.data.leak import Catalog, compare_train_key, partition
from dwm.registry import access
from dwm.registry.records import append, canonical, file_sha, publication, sha, utc

RPAR_SHA = "6045e6fb9411f16ad13b9eadc502cd5dd3c7719b386ccc2fd81d3949b1abb3f5"
SIZES = {"smoke":(16,8),"pilot":(512,128)}
LIMITS = {"rpar_train":512,"val_a":128}


def local_root():
    access.need("STOP-3","F1 offsite")
    access.require("F1",phase="F1")
    if not access.done("T-F1-01"):
        raise ValueError("data not approved")
    root=Path(os.environ["DWM_DATA"])/"f1-development"
    if root.resolve()!=(Path(os.environ["G"]).resolve()/"dwm-data/f1-development"):
        raise ValueError("foreign staging tree")
    root.mkdir(exist_ok=True,mode=0o700)
    return root


def check_order(blk):
    expected="train" if blk.split=="rpar_train" else "val_a"
    ids=[g["sha1"] for g in blk.games]
    if (blk.split not in LIMITS or len(ids)>LIMITS[blk.split] or ids!=sorted(set(ids))
            or any(partition(key)!=expected for key in ids)
            or not np.isin(blk.stages,np.arange(6)).all()
            or blk._packed.shape!=(int(blk.lengths.sum()),94)
            or blk._packed.dtype.str!="<f4" or not blk._packed.flags.c_contiguous):
        raise ValueError("wrong development cohort or packing")


def write_member(blk,directory):
    """Emit the exact selected prefix of a compact array, never the backing file."""
    check_order(blk)
    if len(blk.games)!=LIMITS[blk.split]:
        raise ValueError("wrong selected prefix")
    out=directory/(blk.split+".f32.gz")
    n=int(blk.lengths.sum())
    h=hashlib.sha256()
    if out.exists():
        if out.is_symlink():
            raise ValueError("invalid existing archive")
        with gzip.open(out,"rb") as stream:
            for j in range(0,n,4096):
                buf=memoryview(blk._packed[j:j+4096]).cast("B")
                if stream.read(len(buf))!=buf:
                    raise ValueError("existing export changed")
                h.update(buf)
            if stream.read(1):
                raise ValueError("extra data after authorized prefix")
    else:
        tmp=directory/("part_"+str(time.time_ns()))
        with tmp.open("xb") as file:
            with gzip.GzipFile(filename="",fileobj=file,mode="wb",mtime=0,compresslevel=1) as stream:
                for j in range(0,n,4096):
                    buf=memoryview(blk._packed[j:j+4096]).cast("B")
                    h.update(buf)
                    stream.write(buf)
            file.flush()
            os.fsync(file.fileno())
        tmp.rename(out)
    return dict(name=out.name,compressed_sha256=file_sha(out),bytes=out.stat().st_size,
                original_bytes=n*376,raw_sha256=h.hexdigest(),games=len(blk.games))


def describe(blk):
    check_order(blk)
    return dict(lengths=blk.lengths.tolist(),stages=blk.stages.tolist(),selection=blk.index_sha)


def build():
    root=local_root()
    if shutil.disk_usage("/mnt/c").free < 22*2**30:
        raise OSError("insufficient disk headroom")
    cat=Catalog()
    study={"schema":"dwm-f1-development/1","files":{},"studies":{}}
    for mode,(nt,nv) in SIZES.items():
        with mirror.load("rpar_train",limit=nt if nt!=512 else None,catalog=cat) as train:
            if mode=="smoke":
                info=statistics.fit(train)
            else:
                path=access.registry()/"baselines/rpar_train_stats.json"
                if path.is_symlink() or file_sha(path)!=RPAR_SHA:
                    raise ValueError("unknown normalization")
                info=json.loads(path.read_bytes())
                study["files"][train.split]=write_member(train,root)
                print("train bytes",study["files"][train.split]["bytes"],flush=True)
            compare_train_key(info,train.games)
            facts=dict(train=describe(train),normalization=info)
            train_inputs=dict(train.inputs)
        with mirror.load("val_a",limit=nv,catalog=cat) as val:
            if mode=="pilot":
                study["files"][val.split]=write_member(val,root)
            idx=windows.eval_anchors(val,4,seed=20261212,count=16)
            facts.update(validation=describe(val),anchors=idx.tolist(),
                         inputs=dict(train=train_inputs,val=dict(val.inputs),val_anchors=sha(idx.tolist()),
                                     stats_sha256=sha(info),queue_regime="proxy offline"))
        study["studies"][mode]=facts
    for field in ("train","validation"):
        small,large=[study["studies"][k][field] for k in ("smoke","pilot")]
        for key in ("lengths","stages"):
            if small[key]!=large[key][:len(small[key])]:
                raise ValueError("mismatched smoke prefix")
    if study["studies"]["smoke"]["anchors"]!=study["studies"]["pilot"]["anchors"][:8*16]:
        raise ValueError("validation prefix changed")
    path=root/"development.json"
    if not path.exists():
        publication(path,canonical(study))
    if path.is_symlink() or path.read_bytes()!=canonical(study):
        raise ValueError("development data changed")
    report=dict(event="staged",phase="F1",stop="STOP-3",utc=utc(),sha256=sha(study),
                bytes=sum(v["bytes"] for v in study["files"].values()),selections=SIZES,transferred=False)
    append(access.access_log(),report)
    print("prepared on this computer",report,flush=True)


if __name__=="__main__":
    build()
