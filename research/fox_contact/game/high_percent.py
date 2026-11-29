"""Audit stock outcomes after both fighters reach the late-percent decision gate."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
from closeouts import parse_game


def episodes(data, own):
    rival = 1 - own
    stocks, pct = data["stocks"].astype(int), data["percent"]
    gap = np.abs(data["pos_x"][:, own] - data["pos_x"][:, rival])
    # Death/rebirth animation may retain damage from the previous stock.
    live = (data["action"] > 13).all(axis=1) & (stocks > 0).all(axis=1)
    high = live & (pct[:, own] >= 80) & (pct[:, rival] >= 70)
    close = high & (gap <= 32) & ~data["airborne"][:, own].astype(bool)
    ends = np.flatnonzero(np.any(np.diff(stocks, axis=0) != 0, axis=1)) + 1
    rows = []
    start = 0
    for end in [*ends, len(stocks)]:
        found = np.flatnonzero(high[start:end])
        if len(found):
            first = start + int(found[0])
            losses = stocks[end-1] - stocks[end] if end < len(stocks) else None
            rows.append({
                "frame": int(data["frame_id"][first]),
                "stocks": [int(stocks[first, own]), int(stocks[first, rival])],
                "high_frames": int(high[first:end].sum()),
                "grounded_within_32_frames": int(close[first:end].sum()),
                "candidate_stock_lost": None if losses is None else bool(losses[own] > 0),
                "rival_stock_lost": None if losses is None else bool(losses[rival] > 0),
            })
        start = end
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifests", nargs="+", type=Path)
    results = []
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "game.slp"
        for manifest in parser.parse_args().manifests:
            doc = json.loads(manifest.read_bytes())
            with ZipFile(manifest.parent / doc["archive"]["file"]) as archive:
                for row in doc["games"]:
                    replay = row["replay"]
                    raw = archive.read(replay["member"])
                    if hashlib.sha256(raw).hexdigest() != replay["sha256"]:
                        raise ValueError(row["id"])
                    path.write_bytes(raw)
                    data, meta = parse_game(str(path))
                    own = list(meta["ports"]).index(row["candidate_port"] - 1)
                    results.append({"game": row["id"], "episodes": episodes(data, own)})
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
