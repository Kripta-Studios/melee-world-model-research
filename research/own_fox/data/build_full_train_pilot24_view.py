"""Create a zero-copy view: all canonical train plus the pilot's fixed 24 val.

The full frames file is hard-linked; offsets in the filtered games table remain
absolute into that file.  No replay parsing or holdout/test access occurs.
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
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", type=Path, required=True)
    ap.add_argument("--pilot-selection", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.out.exists():
        raise FileExistsError(f"refusing existing output: {args.out}")

    meta = json.loads((args.full / "meta.json").read_text(encoding="utf-8"))
    if meta.get("contains_test") is not False:
        raise ValueError("full dataset must declare contains_test=false")
    selection = json.loads(args.pilot_selection.read_text(encoding="utf-8"))
    if selection.get("contains_test") is not False:
        raise ValueError("pilot selection must declare contains_test=false")
    val_ids = {r["sha1"] for r in selection["selected"] if r["split"] == "val"}
    if len(val_ids) != 24:
        raise ValueError(f"expected 24 pilot validation replays, got {len(val_ids)}")

    games_path = args.full / "games.npz"
    with np.load(games_path, allow_pickle=False) as games:
        replay_ids = np.asarray([str(x).removesuffix(".slp") for x in games["replay"]])
        train_mask = games["val"] == 0
        fixed_val_mask = (games["val"] == 1) & np.isin(replay_ids, sorted(val_ids))
        mask = train_mask | fixed_val_mask
        arrays = {key: games[key][mask] for key in games.files}
    if int(train_mask.sum()) != 4398 or int(fixed_val_mask.sum()) != 48:
        raise ValueError(f"unexpected perspectives: train={train_mask.sum()} val24={fixed_val_mask.sum()}")
    selected_val_ids = {str(x).removesuffix(".slp") for x in arrays["replay"][arrays["val"] == 1]}
    if selected_val_ids != val_ids:
        raise ValueError("fixed validation IDs do not round-trip")

    args.out.mkdir(parents=True)
    os.link(args.full / "frames.bin", args.out / "frames.bin")
    np.savez(args.out / "games.npz", **arrays)
    output_meta = {
        "schema": "own-fox-full-train-pilot24-view-v1",
        "contains_test": False,
        "train_replays": 2199,
        "train_perspectives": 4398,
        "validation_replays": 24,
        "validation_perspectives": 48,
        "validation_relation": "fixed pilot 24 is a strict subset of canonical 333 validation replays",
        "frames_reference": "hard link to full train+333-val frames.bin; games offsets remain absolute",
        "selection_policy": "all canonical train; exact pilot validation IDs; no metric-based selection",
        "full_games_sha256": sha256(games_path),
        "pilot_selection_sha256": sha256(args.pilot_selection),
    }
    (args.out / "meta.json").write_text(json.dumps(output_meta, indent=2) + "\n", encoding="utf-8", newline="\n")
    result = {
        **output_meta,
        "games_sha256": sha256(args.out / "games.npz"),
        "meta_sha256": sha256(args.out / "meta.json"),
        "frames_sha256": sha256(args.out / "frames.bin"),
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
