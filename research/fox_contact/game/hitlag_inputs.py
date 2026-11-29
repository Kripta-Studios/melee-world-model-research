"""Measure the candidate's last hitlag-frame stick after taking damage."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

from closeouts import parse_game


def inputs(arr, own):
    pct = arr["percent"][:, own]
    stocks = arr["stocks"][:, own]
    lag = arr["hitlag_left"][:, own]
    increases = np.flatnonzero((np.diff(pct) > 0.05) & (np.diff(stocks) == 0)) + 1
    # Multiple damage increments can belong to one continuous hitlag period.
    ends = set()
    for i in increases:
        if lag[i] <= 0:
            continue
        while i + 1 < len(lag) and lag[i + 1] > 0 and stocks[i + 1] == stocks[i]:
            i += 1
        if i + 1 < len(lag) and stocks[i + 1] == stocks[i]:
            ends.add(i)
    rows = []
    for i in sorted(ends):
        x, y = float(arr["joy_x"][i, own]), float(arr["joy_y"][i, own])
        rows.append({"frame": int(arr["frame_id"][i]), "x": x, "y": y,
                     "stock": int(stocks[i]), "rival_stock": int(arr["stocks"][i, 1-own])})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifests", type=Path, nargs="+")
    args = parser.parse_args()
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "game.slp"
        for manifest in args.manifests:
            doc = json.loads(manifest.read_bytes())
            with ZipFile(manifest.parent / doc["archive"]["file"]) as archive:
                for game in doc["games"]:
                    replay = game["replay"]
                    raw = archive.read(replay["member"])
                    if hashlib.sha256(raw).hexdigest() != replay["sha256"]:
                        raise ValueError(game["id"])
                    path.write_bytes(raw)
                    arr, meta = parse_game(str(path))
                    own = list(meta["ports"]).index(game["candidate_port"] - 1)
                    events = inputs(arr, own)
                    last = [e for e in events if e["stock"] == e["rival_stock"] == 1]
                    for label, group in (("all", events), ("one_stock_each", last)):
                        centered = sum(max(abs(e["x"]), abs(e["y"])) < .1 for e in group)
                        print(json.dumps({"game": game["id"], "phase": label,
                                          "periods": len(group), "centered": centered}))


if __name__ == "__main__":
    main()
