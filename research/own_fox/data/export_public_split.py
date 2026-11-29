"""Export a path-free train/val split and the exact pilot ordering."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", type=Path, required=True)
    ap.add_argument("--pilot-selection", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    index = json.loads(args.index.read_text(encoding="utf-8"))
    pilot = json.loads(args.pilot_selection.read_text(encoding="utf-8"))
    if index.get("contains_test") is not False or set(index.get("splits", [])) != {"train", "val"}:
        raise ValueError("source index is not an explicit train/val-only capability")
    if pilot.get("contains_test") is not False:
        raise ValueError("pilot selection does not explicitly exclude test")

    rows = sorted(
        ({"sha1": g["sha1"], "split": g["split"], "frames": int(g["n"])} for g in index["games"]),
        key=lambda row: row["sha1"],
    )
    if len(rows) != 2532 or len({r["sha1"] for r in rows}) != 2532:
        raise ValueError("unexpected canonical corpus identity")
    pilot_rows = [
        {"ordinal": i, "sha1": row["sha1"], "split": row["split"]}
        for i, row in enumerate(pilot["selected"])
    ]
    if sum(r["split"] == "train" for r in pilot_rows) != 128 or sum(r["split"] == "val" for r in pilot_rows) != 24:
        raise ValueError("unexpected pilot split")
    corpus_ids = {r["sha1"]: r["split"] for r in rows}
    if any(corpus_ids.get(r["sha1"]) != r["split"] for r in pilot_rows):
        raise ValueError("pilot identity/split is not a subset of the canonical corpus")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    split_path = args.out_dir / "corpus_split_v1.jsonl"
    split_path.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows), encoding="utf-8", newline="\n")
    pilot_path = args.out_dir / "pilot_selection_v1.json"
    pilot_payload = {
        "schema": "own-fox-pilot-selection-v1",
        "contains_test": False,
        "selection_order": "exact order used by the preflight; not metric-selected",
        "counts": {"train": 128, "val": 24},
        "selected": pilot_rows,
    }
    pilot_path.write_text(json.dumps(pilot_payload, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({
        "corpus_split": {"rows": len(rows), "sha256": sha256(split_path)},
        "pilot_selection": {"rows": len(pilot_rows), "sha256": sha256(pilot_path)},
    }, indent=2))


if __name__ == "__main__":
    main()
