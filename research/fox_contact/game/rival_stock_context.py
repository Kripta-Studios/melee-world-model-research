"""Compare the 180 frames before opponent stock losses in verified replays."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from research.fox_contact.game.recovery_audit import EDGES, parse_game


def losses(data, own, edge):
    rival = 1 - own
    stock = data["stocks"][:, rival].astype(int)
    pct = data["percent"][:, rival].astype(float)
    damage = np.r_[False, (np.diff(pct) > 1e-4) & (np.diff(stock) == 0)]
    life_start = 0
    out = []
    for death in np.flatnonzero(np.diff(stock) < 0) + 1:
        start = max(life_start, death - 180)
        sl = slice(start, death)
        x, y = data["pos_x"][sl], data["pos_y"][sl]
        hit = np.flatnonzero(damage[life_start:death])
        gap = np.hypot(x[:, rival] - x[:, own], y[:, rival] - y[:, own])
        outside = (np.abs(x[:, rival]) > edge) | (y[:, rival] < -5)
        ledge = np.isin(data["action"][sl, own], (252, 253))
        out.append({"frame": int(data["frame_id"][death]),
                    "rival_percent_before": round(float(pct[death - 1]), 2),
                    "frames_since_damage": int(death - life_start - hit[-1]) if len(hit) else None,
                    "window_frames": int(death - start),
                    "own_ledge_frames": int(ledge.sum()),
                    "rival_outside_frames": int(outside.sum()),
                    "own_ledge_same_side_rival_outside_frames":
                        int((ledge & outside & (x[:, own] * x[:, rival] > 0)).sum()),
                    "frames_within_20_units": int((gap <= 20).sum())})
        life_start = int(death)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifests", type=Path, nargs="+")
    rows = []
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "match.slp"
        for manifest in parser.parse_args().manifests:
            doc = json.loads(manifest.read_bytes())
            with ZipFile(manifest.parent / doc["archive"]["file"]) as archive:
                for game in doc["games"]:
                    raw = archive.read(game["replay"]["member"])
                    digest = hashlib.sha256(raw).hexdigest()
                    if digest != game["replay"]["sha256"]:
                        raise ValueError(game["id"])
                    path.write_bytes(raw)
                    data, meta = parse_game(str(path))
                    own = list(meta["ports"]).index(game["candidate_port"] - 1)
                    rows.append({"game": game["id"], "sha256": digest, "won": game["won"],
                                 "rival_losses": losses(data, own, EDGES[game["stage"]])})
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
