"""Measure ledge occupancy and the first outcome after every continuous hold."""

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


def measure(data, port, edge):
    states = data["action"][:, port]
    ledge = np.isin(states, (252, 253))
    grounded = ((states > 13) & ~ledge & ~data["airborne"][:, port].astype(bool)
                & (np.abs(data["pos_x"][:, port]) <= edge) & (data["pos_y"][:, port] >= -1))
    stock = data["stocks"][:, port]
    loss = np.r_[False, stock[1:] < stock[:-1]]
    changes = np.diff(np.r_[False, ledge, False].astype(int))
    events = []
    for start, end in zip(np.flatnonzero(changes == 1), np.flatnonzero(changes == -1)):
        stop = min(end + 120, len(ledge))
        matches = np.flatnonzero((loss | grounded | ledge)[end:stop])
        event = "window_elapsed" if stop == end + 120 else "replay_ended"
        delay = None
        if len(matches):
            frame = end + int(matches[0])
            event = "stock_loss" if loss[frame] else "landed" if grounded[frame] else "regrabbed"
            delay = int(matches[0])
        events.append({"start_frame": int(data["frame_id"][start]),
                       "hold_frames": int(end-start), "after_release": event,
                       "frames_after_release": delay})
    return {"replay_frames": len(ledge), "ledge_frames": int(ledge.sum()),
            "holds": len(events), "outcomes": dict(Counter(e["after_release"] for e in events)),
            "events": events}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifests", nargs="+", type=Path)
    rows = []
    with TemporaryDirectory() as tmp:
        local = Path(tmp) / "match.slp"
        for manifest in parser.parse_args().manifests:
            batch = json.loads(manifest.read_bytes())
            with ZipFile(manifest.parent / batch["archive"]["file"]) as archive:
                for game in batch["games"]:
                    raw = archive.read(game["replay"]["member"])
                    digest = hashlib.sha256(raw).hexdigest()
                    if digest != game["replay"]["sha256"]:
                        raise ValueError(game["id"])
                    local.write_bytes(raw)
                    data, meta = parse_game(str(local))
                    port = list(meta["ports"]).index(game["candidate_port"] - 1)
                    rows.append({"game": game["id"], "sha256": digest,
                                 **measure(data, port, EDGES[game["stage"]])})
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
