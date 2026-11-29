"""Find near-level outward falls with a jump left and measure their outcomes."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from research.fox_contact.game.recovery_audit import EDGES, parse_game


def departures(data, port, edge):
    x = np.abs(data["pos_x"][:, port])
    y = data["pos_y"][:, port]
    action = data["action"][:, port]
    stocks = data["stocks"][:, port]
    air = data["airborne"][:, port].astype(bool)
    outward = np.r_[False, x[1:] > x[:-1]]
    matches = ((action == 29) & air & (data["jumps_left"][:, port] > 0) &
               (x > edge) & (x <= edge + 5) & (np.abs(y) <= 3) & outward)
    landing = (~air & (x <= edge) & (y >= -1) & (action > 13))
    losses = np.r_[False, stocks[1:] < stocks[:-1]]
    ends = np.flatnonzero(landing | losses)
    previous_end = -1
    for start in np.flatnonzero(matches):
        if start <= previous_end:
            continue
        idx = np.searchsorted(ends, start, side="right")
        previous_end = ends[idx] if idx < len(ends) else len(x)
        outcome = ("censored" if previous_end == len(x) else
                   "lost" if losses[previous_end] else "landed")
        yield {"frame": int(data["frame_id"][start]), "outcome": outcome}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifests", type=Path, nargs="+")
    rows = []
    seen = set()
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "game.slp"
        for manifest in parser.parse_args().manifests:
            batch = json.loads(manifest.read_bytes())
            with ZipFile(manifest.parent / batch["archive"]["file"]) as archive:
                for g in batch["games"]:
                    digest = g["replay"]["sha256"]
                    key = digest, g["candidate_port"]
                    if key in seen:
                        continue
                    raw = archive.read(g["replay"]["member"])
                    if hashlib.sha256(raw).hexdigest() != digest:
                        raise ValueError(g["id"])
                    seen.add(key)
                    path.write_bytes(raw)
                    data, meta = parse_game(str(path))
                    port = list(meta["ports"]).index(g["candidate_port"] - 1)
                    cases = list(departures(data, port, EDGES[g["stage"]]))
                    rows.append({"game": g["id"], "sha256": digest, "arm": g["arm"],
                                 "opponent": g["opponent"], "cases": cases,
                                 "counts": dict(Counter(c["outcome"] for c in cases))})
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
