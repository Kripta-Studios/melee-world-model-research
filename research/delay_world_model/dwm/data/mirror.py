"""Content-addressed, read-only WSL copies of the two allowed compact derivatives.

The authority for a derivative is always its pinned Windows manifest. A manifest is
registered only after the actual source bytes and their complete copy verify.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import stat
import time
import numpy as np

from dwm.data import windows as w
from dwm.data.prepare import record
from dwm.registry import access
from dwm.registry.records import canonical, file_sha, sha

DEVELOPMENT = {"val_a", "rpar_train"}
BUDGET = 2_500_000_000


def logical_root():
    g = Path(os.environ["G"]).resolve()
    root = Path(os.environ["DWM_DATA"])/"replays_v1"
    if root.resolve() != g/"dwm-data/replays_v1" or root.is_symlink():
        raise ValueError("foreign replay mirror root")
    return root


def locate(split, digest):
    if split not in DEVELOPMENT or not re.fullmatch(r"[a-f0-9]{64}", digest):
        raise ValueError("unapproved replay derivative")
    root = logical_root()
    path = root/split/digest/"rows.npy"
    if path.is_symlink() or path.resolve() != root.resolve()/split/digest/"rows.npy":
        raise ValueError("foreign derivative link")
    return path


def source(blk):
    if blk.closed or blk.split not in DEVELOPMENT:
        raise access.AccessDenied("development copy", blk.split)
    access.require(blk.split, phase="F1")
    directory = w.destination(blk)
    manifest, rows = directory/"manifest.json", directory/"rows.npy"
    if manifest.is_symlink() or rows.is_symlink() or not (manifest.is_file() and rows.is_file()):
        raise ValueError("missing or linked authoritative derivative")
    data = manifest.read_bytes()
    m = json.loads(data)
    if (canonical(m) != data or m.get("schema") != "dwm-replay/1" or
            m["split"] != blk.split or m["regenerable"] is not True or m["inputs"] != blk.inputs or
            m["length"] != int(blk.lengths.sum()) or rows.stat().st_size != m["length"]*376+128):
        raise ValueError("inconsistent Windows replay derivative")
    expected = sorted((g["start"],g["n"],g["sha1"]) for g in blk.games)
    fields = m["by_file"]
    from dwm.data.leak import authority, CACHE_SHA, ITEMS_SHA
    if set(fields) != set(authority().C.ALL_FIELDS)|{"projectiles"}:
        raise ValueError("missing source field")
    for name, metadata in fields.items():
        key = ITEMS_SHA if name=="projectiles" else CACHE_SHA
        segment_sha = metadata.pop("authorized_segments_sha256")
        if (segment_sha != sha(dict(index=key,layout=metadata)) or
                metadata["verified_full"] is not False or
                [(s,n,d) for s,n,d,h in metadata["segments"]] != expected or
                not all(re.fullmatch(r"[a-f0-9]{64}",h) for s,n,d,h in metadata["segments"])):
            raise ValueError("derivative source segments changed")
    info = dict(schema="dwm-local-replay/1",split=blk.split, selection=blk.index_sha,
                sha256=m["sha256"], manifest=hashlib.sha256(data).hexdigest(),
                bytes=rows.stat().st_size, regenerable=True)
    return rows, info


def check_capacity(total_bytes):
    if not 0 < total_bytes <= BUDGET:
        raise ValueError("unexpected derivative size")
    for root in (Path("/mnt/c"), Path(os.environ["G"])):
        if shutil.disk_usage(root).free < (20 << 30) + total_bytes + (256 << 20):
            raise OSError("the local copy would leave insufficient disk reserve")


def copy_checked(src, dst, digest):
    """No truncation, automatic cleanup or in-place repair. Leave failures for review."""
    if dst.is_symlink() or src.is_symlink() or not src.is_file():
        raise ValueError("invalid input or output for mirror")
    if dst.exists():
        if not dst.is_file() or file_sha(dst) != digest:
            raise ValueError("existing mirror is inconsistent")
        return
    dst.parent.mkdir(parents=True,exist_ok=False)
    h = hashlib.sha256()
    with src.open("rb") as source_file, dst.open("xb") as target:
        for chunk in iter(lambda:source_file.read(8<<20),b""):
            h.update(chunk)
            target.write(chunk)
        target.flush()
        os.fsync(target.fileno())
    if h.hexdigest() != digest or file_sha(dst) != digest:
        raise ValueError("source or copy digest mismatch")
    dst.chmod(stat.S_IRUSR|stat.S_IRGRP)


def authority_path(split):
    if split not in DEVELOPMENT:
        raise ValueError("unknown replay derivative")
    return access.registry()/"baselines"/("local_"+split+".json")


def verify_pinned(path, info):
    if path.is_symlink() or not path.is_file() or path.read_bytes() != canonical(info):
        raise ValueError("unregistered or changed replay source")


def stage(split):
    start = time.monotonic()
    if split not in DEVELOPMENT:
        raise access.AccessDenied("development copy", split)
    with w.load_cache(split,packed=False) as blk:
        src, info = source(blk)
        target = locate(split,info["sha256"])
        path = authority_path(split)
        if path.exists() or path.is_symlink():
            verify_pinned(path,info)
        if target.exists() and not path.exists():
            if file_sha(src) != info["sha256"]:
                raise ValueError("unregistered mirror lacks a matching source")
        if not target.exists():
            check_capacity(BUDGET)
        copy_checked(src,target,info["sha256"])
        if source(blk)[1] != info:
            raise ValueError("source changed during copy")
        record(path.name,info)
        print(split,info,round(time.monotonic()-start,2),flush=True)


def attach(blk):
    src, info = source(blk)
    verify_pinned(authority_path(blk.split),info)
    path = locate(blk.split,info["sha256"])
    if (not path.is_file() or path.stat().st_size != info["bytes"] or
            path.stat().st_mode & 0o222 or file_sha(path) != info["sha256"]):
        raise ValueError("damaged or writable local copy")
    mapped = np.load(path,mmap_mode="r",allow_pickle=False)
    if (mapped.shape != (int(blk.lengths.sum()),94) or mapped.dtype != np.float32
            or mapped.flags.writeable or not mapped.flags.c_contiguous):
        raise ValueError("unexpected local replay layout")
    blk._packed = mapped
    blk.inputs.update(rows=info["sha256"],manifest=info["manifest"])


def load(split, *, limit=None, catalog=None):
    """Validate the complete source manifest and copy before each logical open."""
    if split not in DEVELOPMENT | {"rpar_val_a"}:
        raise access.AccessDenied("development copy", split)
    blk = w.load_cache(split,limit=limit,packed=False,catalog=catalog)
    try:
        if split == "rpar_val_a" or limit is not None:
            base = "val_a" if split=="rpar_val_a" else split
            with w.load_cache(base,packed=False,catalog=blk.catalog) as full:
                attach(full)
                blk.use_prefix(full)
        else:
            attach(blk)
        return blk
    except BaseException:
        blk.close()
        raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("splits",nargs="+",choices=sorted(DEVELOPMENT))
    for split in parser.parse_args().splits:
        stage(split)


if __name__ == "__main__":
    main()
