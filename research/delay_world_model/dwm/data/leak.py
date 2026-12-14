"""Metadata-only split checks. No independent or retired replay is ever loaded."""
from collections import Counter
import hashlib
import importlib
import json
import os
from pathlib import Path
import re
import sys

from dwm.registry import access
from dwm.registry.records import sha, file_sha, canonical, publication

CACHE_SHA = "9100d56521b025772fe658bbf3982e58ab223b96d05998dc356948774be17de6"
ITEMS_SHA = "890a5d0ef5fa75bb64e3964c254a826205b0fd75a271359c6b3d314f59ee889c"
PAIR_SHA = "5beff46ec9702de647cdc61bead1e0ef7c15e08ee6e94cf1399e5d887ccb5be0"
KEYS = ("sha1", "split", "start", "n", "stage")


def authority():
    expected = access.assert_e1_authority()
    e = importlib.import_module("e1common")
    if Path(e.__file__).resolve() != expected:
        raise access.AccessDenied("wrong E1 authority", "e1common")
    e.assert_test_unopened()
    return e


def e1_module(name):
    if name not in ("data", "models", "adapter_faynt", "evaluate", "train"):
        raise ValueError("unexpected E1 module")
    e = authority()
    spec = importlib.util.find_spec(name)
    if not spec or Path(spec.origin).resolve() != (Path(e.HERE)/(name+".py")).resolve():
        raise access.AccessDenied("alternate E1 module", name)
    return importlib.import_module(name)


def bucket(digest):
    if not re.fullmatch(r"[a-f0-9]{40}", digest):
        raise ValueError("invalid sha1")
    return int(hashlib.sha256(("A6-split-v1|"+digest).encode()).hexdigest()[:8], 16) / 2**32


def partition(digest):
    v = bucket(digest)
    return "train" if v < .606 else "val_a" if v < .6515 else "val_b" if v < .697 else "test"


def alignment(base, side):
    def layout(idx):
        if (idx.get("split_key") != "split_v1_E1" or idx.get("split_name") != "A6-split-v1-E1"
                or idx.get("contains_test") or idx.get("splits") != ["train","val"]):
            raise ValueError("unexpected split metadata")
        keys, pos, seen = [], 0, set()
        for g in idx["games"]:
            digest = g["sha1"]
            if digest in seen or g["start"] != pos or g["n"] <= 0:
                raise ValueError("duplicate or misaligned game")
            tag = partition(digest)
            if tag == "test" or g["split"] != ("val" if tag.startswith("val") else tag):
                raise access.AccessDenied("split", "cache")
            keys.append(tuple(g[k] for k in KEYS))
            pos += g["n"]
            seen.add(digest)
        if pos != idx["n_rows"]:
            raise ValueError("total length mismatch")
        return keys
    a, b = layout(base), layout(side)
    if a != b:
        raise ValueError("projectile sidecar mismatch")
    return sha(a)


def inventory():
    access.require("metadata", phase="F1")
    e = authority()
    manifests = [Path(p) for p in e.SPLITS_FILES_DEFAULT]
    with manifests[0].open(encoding="utf-8") as src:
        e0 = [json.loads(line)["sha1"] for line in src]
    with manifests[1].open(encoding="utf-8") as src:
        cohort = [json.loads(line) for line in src]
    index = Path(e.REPO)/"evidence/E1/independent_test_inventory.jsonl"
    with index.open(encoding="utf-8") as src:
        independent = [g["sha1"] for g in map(json.loads, src) if g["kind"] == "game"]
    ids = {g["sha1"] for g in cohort}
    if (len(cohort) != len(ids) or len(independent) != len(set(independent))
            or len(e0) != len(set(e0)) or not set(e0) <= ids or ids.intersection(independent)):
        raise ValueError("duplicate or overlapping split inventory")
    for g in cohort:
        if e.expected_split(g["sha1"]) != g[e.SPLIT_KEY]:
            raise ValueError("manifest differs from E1")
    sizes = Counter(map(partition, ids))
    if sizes != Counter(train=2199, val_a=163, val_b=170, test=1128) or len(independent) != 822:
        raise ValueError("unexpected split counts")
    allowed = {s:partition(s) for s in e0 if partition(s) in {"train", "val_a"}}
    if Counter(allowed.values()) != Counter(train=180, val_a=10) or len(e0) != 288:
        raise ValueError("E0 intersection differs")
    return dict(counts=dict(sizes, independent=len(independent)), e0=allowed, metadata_sha={
                f"{p.parent.name}/{p.name}":file_sha(p) for p in [*manifests, index]})


def register_e0():
    data = inventory()
    path = access.registry() / "baselines/e0_allowed.json"
    payload = canonical(data["e0"])
    if path.exists():
        if path.is_symlink() or payload != path.read_bytes():
            raise ValueError("E0 authorization list changed")
    else:
        publication(path, payload)
    return data


def cohort_key(games):
    return sha([{key:g[key] for key in KEYS} for g in games])


class Catalog:
    def __init__(self):
        access.require("metadata", phase="F1")
        e = authority()
        self.base = Path(e.CACHE_ROOT)/"e1_v1_trval"
        self.side = Path(e.CACHE_ROOT)/"e1_v1_trval_items"
        for root, digest in ((self.base, CACHE_SHA), (self.side, ITEMS_SHA)):
            if (root.is_symlink() or (root/"index.json").is_symlink() or
                    file_sha(root/"index.json") != digest):
                raise ValueError("unrecognized cache metadata")
        base, side = [json.loads((root/"index.json").read_bytes()) for root in (self.base,self.side)]
        self.layout_sha = alignment(base, side)
        self.n_rows = base["n_rows"]
        games = base["games"]
        e.assert_split_allowed(games, split_rows=e.read_split_rows())
        if self.n_rows != 24753258 or len(games) != 2532:
            raise ValueError("unexpected R-FOX size")
        train, val = [sorted([g for g in games if g["split"] == t], key=lambda g:g["sha1"])
                      for t in ("train", "val")]
        va = [g for g in val if partition(g["sha1"]) == "val_a"]
        rtrain, rval = train[:512], val[:128]
        selection = "".join(f'{g["split"]} {g["sha1"]} {g["n"]}\n' for g in rtrain + rval)
        if hashlib.sha256(selection.encode()).hexdigest() != PAIR_SHA:
            raise ValueError("R-PAR selection mismatch")
        self.splits = dict(train=train, val_a=va, rpar_train=rtrain,
                           rpar_val_a=[g for g in rval if partition(g["sha1"]) == "val_a"],
                           rpar_val=rval, val_b=[g for g in val if partition(g["sha1"]) == "val_b"])
        if list(map(len, self.splits.values())) != [2199,163,512,60,128,170]:
            raise ValueError("unexpected split sizes")

    def selection(self, split, limit=None):
        if split not in self.splits:
            raise access.AccessDenied("unknown replay split", split)
        if limit is not None and (type(limit) is not int or limit < 1 or limit > len(self.splits[split])):
            raise ValueError("invalid game count")
        return tuple(self.splits[split][:limit])


def train_only(games):
    if not games or any(partition(g["sha1"]) != "train" or g["split"] != "train" for g in games):
        raise access.AccessDenied("training-only statistics", "val or test")


def compare_train_key(ckpt, games):
    train_only(games)
    if ckpt.get("train_index_sha") != cohort_key(games):
        raise ValueError("checkpoint belongs to a different training cohort")
