"""Prepare immutable development subsets or profile the full permitted replay corpus."""
import argparse
import json
from pathlib import Path
import resource
import time
from dwm.data.leak import Catalog, PAIR_SHA, cohort_key, register_e0
from dwm.data.windows import load_cache, pack, to_nc61, destination
from dwm.data.statistics import fit, other_rate
from dwm.registry import access
from dwm.registry.records import canonical, publication, sha


def record(name, data):
    path = access.registry()/"baselines"/name
    if path.exists():
        if path.is_symlink() or path.read_bytes() != canonical(data):
            raise ValueError("record changed " + name)
    else:
        publication(path,canonical(data))


def metadata(catalog):
    meta = register_e0()
    va = catalog.selection("val_a", 128)
    selection = dict(rpar_sha=PAIR_SHA, va128_sha=sha([g["sha1"] for g in va]),
                     va128=[g["sha1"] for g in va], rpar_train=[g["sha1"] for g in catalog.selection("rpar_train")],
                     correspondence=catalog.layout_sha, counts=meta["counts"], indices=meta["metadata_sha"])
    record("replay_selection.json", selection)
    print("counts",meta["counts"], "validation",selection["va128_sha"], "layout",catalog.layout_sha,flush=True)


def development(catalog):
    before = time.monotonic()
    wanted = ("rpar_train","val_a")
    size = {s:sum(g["n"] for g in catalog.selection(s))*376 for s in wanted}
    print("projected data bytes",size,flush=True)
    for name in wanted:
        with load_cache(name,catalog=catalog,packed=False) as blk:
            pack(blk)
            print(name,len(blk.games),int(blk.lengths.sum()),blk.inputs,round(time.monotonic()-before,1), flush=True)


def profile(catalog):
    before = time.monotonic()
    with load_cache("train", catalog=catalog, packed=False) as blk:
        info = fit(blk)
        record("rfox_train_stats.json",info)
        print("training",info["train_rows"],len(info["vocab"]["actions"]),flush=True)
        with (catalog.base/"vocab.json").open() as src:
            if info["vocab"] != json.load(src):
                raise ValueError("train-only vocabulary differs from E0 reference")
    with load_cache("val_a", catalog=catalog, packed=False) as blk:
        other = other_rate(blk,info["vocab"])
        print("validation",int(blk.lengths.sum()),"OTHER",other,flush=True)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    metrics = dict(peak_rss_bytes=rss, seconds=round(time.monotonic()-before,2),
                   training_rows=info["train_rows"], validation_rows=int(blk.lengths.sum()),
                   validation_other_rate=other, train_index_sha=info["train_index_sha"])
    print(json.dumps(metrics),flush=True)
    if rss >= 6_000_000_000:
        raise MemoryError("R-FOX streaming exceeded 6 GB")
    root = access.registry()/"baselines"
    publication(root/("replay_rss_"+sha(metrics)[:12]+".json"), canonical(metrics))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command",choices=["metadata","development","profile"])
    args = parser.parse_args()
    catalog = Catalog()
    metadata(catalog)
    if args.command == "development":
        development(catalog)
    if args.command == "profile":
        profile(catalog)


if __name__ == "__main__":
    main()
