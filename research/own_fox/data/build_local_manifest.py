"""Inventory the canonical local Fox train/val corpus without opening test data.

The cache index is an explicit train/val-only capability.  This script refuses
any other split, verifies every referenced raw replay by SHA-1, and emits
separate train and validation manifests outside the repository.  Validation is
preserved as-is; no metric or model output is inspected.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path


def raw_path(source_dir: str, sha1: str) -> Path:
    parsed = Path(source_dir)
    if parsed.name.lower() != "parsed":
        raise ValueError(f"unexpected parsed directory: {source_dir}")
    return parsed.parent / "slp" / f"{sha1}.slp"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.out.exists():
        raise FileExistsError(f"refusing existing output directory: {args.out}")

    index_bytes = args.index.read_bytes()
    index = json.loads(index_bytes)
    if index.get("contains_test") is not False:
        raise ValueError("index must explicitly declare contains_test=false")
    if set(index.get("splits", [])) != {"train", "val"}:
        raise ValueError(f"unexpected splits: {index.get('splits')}")
    games = index.get("games", [])
    if len({g["sha1"] for g in games}) != len(games):
        raise ValueError("duplicate SHA-1 in canonical index")

    args.out.mkdir(parents=True)
    handles = {
        split: (args.out / f"{split}.jsonl").open("w", encoding="utf-8", newline="\n")
        for split in ("train", "val")
    }
    counts: Counter[str] = Counter()
    frames: Counter[str] = Counter()
    sizes: Counter[str] = Counter()
    try:
        for game in sorted(games, key=lambda g: (g["split"], g["sha1"])):
            split = game["split"]
            if split not in handles:
                raise ValueError(f"forbidden split in train/val index: {split}")
            source = raw_path(game["source_dir"], game["sha1"])
            sha1 = hashlib.sha1()
            sha256 = hashlib.sha256()
            nbytes = 0
            with source.open("rb") as replay:
                for chunk in iter(lambda: replay.read(4 * 1024 * 1024), b""):
                    sha1.update(chunk)
                    sha256.update(chunk)
                    nbytes += len(chunk)
            if sha1.hexdigest() != game["sha1"]:
                raise ValueError(f"raw replay SHA-1 mismatch: {source}")
            record = {
                "sha1": game["sha1"],
                "sha256": sha256.hexdigest(),
                "bytes": nbytes,
                "frames": int(game["n"]),
                "split": split,
                "raw_path": str(source),
                "source_dataset": "erickfm/melee-ranked-replays",
                "source_revision": "ef54ddc230e01373ff2a179b49a7e559af788081",
                "source_license": "MIT",
                "upstream_filter": "2 human players; Fox/Fox; no teams/follower; complete GAME!/TIME!; >=1500; contiguous; upstream exact/near-duplicate exclusions",
            }
            handles[split].write(json.dumps(record, sort_keys=True) + "\n")
            counts[split] += 1
            frames[split] += int(game["n"])
            sizes[split] += nbytes
    finally:
        for handle in handles.values():
            handle.close()

    manifests = {}
    for split in ("train", "val"):
        path = args.out / f"{split}.jsonl"
        manifests[split] = {
            "path": path.name,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "games": counts[split],
            "frames": frames[split],
            "bytes": sizes[split],
        }
    summary = {
        "schema": "own-fox-local-corpus-v1",
        "contains_test": False,
        "upstream_index": str(args.index),
        "upstream_index_sha256": hashlib.sha256(index_bytes).hexdigest(),
        "split_name": index.get("split_name"),
        "split_key": index.get("split_key"),
        "manifests": manifests,
        "unique_sha1": len(games),
        "validation_policy": "fixed canonical val; no reselection and no metrics inspected",
        "storage_policy": "references canonical local raws; no payload copied",
    }
    summary_path = args.out / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
