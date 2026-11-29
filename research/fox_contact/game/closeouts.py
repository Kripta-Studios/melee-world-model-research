"""Audit conversions, retaliation and last-stock situations in public replays."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from research.fox_exchanges.analyze import extract_misses, extract_openings, parse_game


def analyze(path, row):
    arr, meta = parse_game(str(path))
    own = list(meta["ports"]).index(row["candidate_port"] - 1)
    other = 1 - own
    opened = [e for e in extract_openings(arr, row["stage"], own) if e["focal_opened"]]
    missed = extract_misses(arr, row["stage"], own)
    stocks = arr["stocks"].astype(int)
    pct = arr["percent"].astype(float)
    damage = np.maximum(0, np.diff(pct, axis=0))
    damage[np.diff(stocks, axis=0) != 0] = 0
    final_duel = np.flatnonzero((stocks == 1).all(axis=1))
    deaths = []
    for i in np.flatnonzero(stocks[1:, own] < stocks[:-1, own]) + 1:
        active = np.flatnonzero((arr["action"][:i, own] > 10) & (stocks[:i, own] == stocks[i-1, own]))
        if len(active) == 0:
            continue
        last = int(active[-1])
        start = max(0, last - 299)
        transitions = np.r_[start, start + 1 + np.flatnonzero(np.diff(arr["action"][start:last+1, own]))]
        deaths.append({"stock_before": int(stocks[i-1, own]), "last_active_pct": float(pct[last, own]),
                       "stock_lost_frame": int(arr["frame_id"][i]),
                       "last_300_frames_state_changes": [
                           {"frame": int(arr["frame_id"][t]), "action": int(arr["action"][t, own]),
                            "x": round(float(arr["pos_x"][t, own]), 2),
                            "y": round(float(arr["pos_y"][t, own]), 2),
                            "jumps": int(arr["jumps_left"][t, own])}
                           for t in transitions]})
    last_stock = None
    if len(final_duel):
        a, b = int(final_duel[0]), int(final_duel[-1])
        # The stock counter drops before Slippi clears the dead fighter's
        # damage. Attribute that displayed percent to its preceding life.
        start_pct = pct[a].copy()
        for player in (own, other):
            decrements = np.flatnonzero(np.diff(stocks[:a + 1, player]) < 0) + 1
            if len(decrements) and np.all(arr["action"][decrements[-1]:a + 1, player] <= 13):
                start_pct[player] = 0
        last_stock = {"start_frame": int(arr["frame_id"][a]), "frames": b - a + 1,
                      "own_pct_at_start": round(float(start_pct[own]), 2),
                      "rival_pct_at_start": round(float(start_pct[other]), 2),
                      "damage_dealt": round(float(damage[a:b, other].sum()), 2),
                      "damage_received": round(float(damage[a:b, own].sum()), 2)}
    return {"game": row["id"], "won": row["won"], "openings": len(opened),
            "followed_by_another_hit": sum(e["continuation"] for e in opened),
            "missed_normals": len(missed), "punished_misses": sum(e["punished"] for e in missed),
            "one_stock_each": last_stock, "deaths": deaths}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("manifests", type=Path, nargs="+")
    args = ap.parse_args()
    rows = []
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "game.slp"
        for manifest in args.manifests:
            m = json.loads(manifest.read_text())
            with ZipFile(manifest.parent / m["archive"]["file"]) as archive:
                for row in m["games"]:
                    raw = archive.read(row["replay"]["member"])
                    assert hashlib.sha256(raw).hexdigest() == row["replay"]["sha256"]
                    path.write_bytes(raw)
                    rows.append(analyze(path, row))
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
