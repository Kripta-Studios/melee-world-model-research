"""Measure attempts to get back onto the stage, using public Dolphin replays."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from research.fox_contact.replay_metrics import parse_game

EDGES = {"BATTLEFIELD": 68.4, "FINAL_DESTINATION": 85.5657}


def recoveries(data, own, edge):
    x = data["pos_x"][:, own]
    y = data["pos_y"][:, own]
    state = data["action"][:, own]
    stock = data["stocks"][:, own]
    ids = data["frame_id"]
    pct = data["percent"][:, own]
    active = state > 13  # exclude death, rebirth and rebirth wait
    standing = active & ~data["airborne"][:, own].astype(bool) & (np.abs(x) <= edge) & (y >= -1)
    outside = active & ((np.abs(x) > edge + 2) | (y < -5))
    lost = np.r_[False, stock[1:] < stock[:-1]]
    attempts = []
    start = None
    grounded = False
    for i in np.flatnonzero(standing | outside | lost):
        if start is not None and (lost[i] or standing[i]):
            states = state[start:i + 1]
            on_ledge = np.isin(states, [252, 253])
            transitions = np.diff(np.r_[False, on_ledge, False].astype(int))
            durations = np.flatnonzero(transitions == -1) - np.flatnonzero(transitions == 1)
            attempts.append({
                "start_frame": int(ids[start]), "end_frame": int(ids[i]),
                "outcome": "stock_loss" if lost[i] else "back_on_stage",
                "percent_at_departure": round(float(pct[start]), 2),
                "had_jump_at_departure": bool(data["jumps_left"][start, own]),
                "caught_ledge": bool(on_ledge.any()),
                "ledge_frames": int(on_ledge.sum()),
                "longest_ledge_hold_frames": int(durations.max(initial=0)),
                "bumped_ceiling": bool((states == 250).any()),
                "lowest_y": round(float(y[start:i + 1].min()), 2),
            })
            start = None
        if lost[i]:
            grounded = False
        elif standing[i]:
            grounded = True
        elif grounded and outside[i] and start is None:
            start = int(i)
            grounded = False
    return attempts, start is not None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifests", type=Path, nargs="+")
    args = parser.parse_args()
    records = []
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "match.slp"
        seen = set()
        for manifest in args.manifests:
            doc = json.loads(manifest.read_text())
            with ZipFile(manifest.parent / doc["archive"]["file"]) as archive:
                for row in doc["games"]:
                    source = row["replay"]
                    raw = archive.read(source["member"])
                    digest = sha256(raw).hexdigest()
                    if digest != source["sha256"]:
                        raise ValueError("Replay hash mismatch")
                    if digest in seen:
                        continue
                    seen.add(digest)
                    path.write_bytes(raw)
                    data, meta = parse_game(str(path))
                    own = list(meta["ports"]).index(row["candidate_port"] - 1)
                    attempts, censored = recoveries(data, own, EDGES[row["stage"]])
                    records.append({"game": row["id"], "sha256": digest,
                                    "stage": row["stage"], "candidate_port": row["candidate_port"],
                                    "attempts": attempts, "unfinished_at_end": censored})
    print(json.dumps(records, indent=2))


if __name__ == "__main__":
    main()
