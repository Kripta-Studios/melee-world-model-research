"""Build a stock meleebot dataset from an explicitly train/val-only E1 cohort.

Only exact replay paths named in the already filtered cache index are touched.
The staging directory contains hard links, so the upstream builder cannot see a
holdout replay even if one exists beside the authorised files.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", required=True)
    ap.add_argument("--raw-root", action="append", required=True)
    ap.add_argument("--stage", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--train", type=int, default=128)
    ap.add_argument("--val", type=int, default=24)
    ap.add_argument("--finalize", action="store_true",
                    help="after upstream build, restore E1 val flags and write provenance")
    args = ap.parse_args()

    index_path = Path(args.index).resolve()
    index = json.loads(index_path.read_text(encoding="utf-8"))
    if index.get("contains_test") or set(index.get("splits", [])) != {"train", "val"}:
        raise SystemExit("refusing an index that is not strictly train/val-only")
    games = index["games"]
    if any(g.get("split") not in {"train", "val"} for g in games):
        raise SystemExit("index contains a non train/val row")
    selected = ([g for g in games if g["split"] == "train"][: args.train]
                + [g for g in games if g["split"] == "val"][: args.val])
    if len(selected) != args.train + args.val:
        raise SystemExit("not enough train/val games")
    split = {g["sha1"]: g["split"] for g in selected}

    stage = Path(args.stage).resolve()
    dataset = Path(args.dataset).resolve()
    if not args.finalize:
        stage.mkdir(parents=True, exist_ok=True)
        roots = [Path(p).resolve() for p in args.raw_root]
        missing = []
        for digest in split:
            candidates = [root / f"{digest}.slp" for root in roots]
            src = next((p for p in candidates if p.is_file()), None)
            if src is None:
                missing.append(digest)
                continue
            dst = stage / src.name
            if not dst.exists():
                os.link(src, dst)
        if missing:
            raise SystemExit(f"missing {len(missing)} selected replays: {missing[:3]}")
        manifest = {
            "schema": "own-fox-dataset-selection-v1",
            "index": str(index_path),
            "index_sha256": sha256(index_path),
            "counts": {"train": args.train, "val": args.val},
            "selected": [{"sha1": g["sha1"], "split": g["split"]} for g in selected],
            "contains_test": False,
        }
        (stage / "selection.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"stage": str(stage), "linked": len(split), "contains_test": False}))
        return

    games_path = dataset / "games.npz"
    arrays = dict(np.load(games_path))
    replay = arrays["replay"].astype(str)
    replay_sha = np.array([name[:-4] if name.endswith(".slp") else name for name in replay])
    unknown = sorted(set(replay_sha) - set(split))
    if unknown:
        raise SystemExit(f"builder emitted an unselected replay: {unknown[:3]}")
    arrays["val"] = np.array([split[s] == "val" for s in replay_sha], dtype=np.int64)
    tmp = games_path.with_suffix(".tmp.npz")
    np.savez(tmp, **arrays)
    os.replace(tmp, games_path)
    meta_path = dataset / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta.update({
        "split_source": str(index_path),
        "split_source_sha256": sha256(index_path),
        "selected_train_games": args.train,
        "selected_val_games": args.val,
        "perspective_train": int((arrays["val"] == 0).sum()),
        "perspective_val": int((arrays["val"] == 1).sum()),
        "contains_test": False,
    })
    meta_path.write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({"dataset": str(dataset), "train": meta["perspective_train"],
                      "val": meta["perspective_val"], "contains_test": False}))


if __name__ == "__main__":
    main()
