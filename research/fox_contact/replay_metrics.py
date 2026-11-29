"""Measure opening contact and controller changes directly from Dolphin replays."""

import argparse
from collections import Counter
from pathlib import Path
import hashlib
import json
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "pilot" / "e0"))
from parse_a6 import parse_game


def zero_damage_losses(losses, damage):
    # A lost stock without recorded damage is a proxy. The replay may omit a
    # stock-ending hit's percent increase, so this cannot prove a self-destruct.
    start = 0
    count = 0
    for at in np.flatnonzero(losses):
        count += int(not damage[start:at + 1].any())
        start = at + 1
    return count


def measure(path, candidate_port):
    data, meta = parse_game(str(path))
    own = list(meta["ports"]).index(candidate_port - 1)
    rival = 1 - own
    frame_ids = data["frame_id"]
    # Headless Dolphin can accept input and deal damage before Slippi frame
    # zero. Use every recorded frame, including the negative opening frames.
    stocks = data["stocks"]
    percents = data["percent"].astype(float)
    stock_losses = np.diff(stocks.astype(int), axis=0) < 0
    increments = np.maximum(np.diff(percents, axis=0), 0)
    increments[stock_losses] = 0
    damage = increments > 0.0001
    contacts = damage.any(axis=1)
    # A stock loss before observable damage censors the opening. Counting a
    # stock-ending frame as a hit would misclassify unassisted falls.
    stops = np.flatnonzero(contacts | stock_losses.any(axis=1))
    opening, first_frame = "no_event", None
    if len(stops):
        i = stops[0]
        first_frame = int(frame_ids[i + 1])
        if stock_losses[i].any():
            opening = "stock_loss_censored"
        elif damage[i].all():
            opening = "trade"
        else:
            opening = "own_first" if damage[i, rival] else "received_first"
    controls = np.column_stack([data[k][:, own] for k in (
        "buttons_phys", "joy_x", "joy_y", "cstick_x", "cstick_y", "trig_l_phys", "trig_r_phys")])
    return {
        "opening": opening, "opening_frame": first_frame,
        "damage_dealt": float(increments[:, rival].sum()),
        "damage_received": float(increments[:, own].sum()),
        "own_stock_losses_without_recorded_damage": zero_damage_losses(stock_losses[:, own], damage[:, own]),
        "rival_stock_losses_without_recorded_damage": zero_damage_losses(stock_losses[:, rival], damage[:, rival]),
        "recorded_controls": len(np.unique(controls, axis=0)),
        "control_changes": int(np.any(controls[1:] != controls[:-1], axis=1).sum()),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("manifest", type=Path)
    args = ap.parse_args()
    manifest = json.loads(args.manifest.read_text())
    archive = args.manifest.parent / manifest["archive"]["file"]
    assert hashlib.sha256(archive.read_bytes()).hexdigest() == manifest["archive"]["sha256"]
    rows = []
    with ZipFile(archive) as bundle, TemporaryDirectory() as tmp:
        path = Path(tmp) / "game.slp"
        for game in manifest["games"]:
            replay = game["replay"]
            raw = bundle.read(replay["member"])
            assert hashlib.sha256(raw).hexdigest() == replay["sha256"]
            path.write_bytes(raw)
            rows.append(dict(game=game["id"], phase=game.get("phase", "main"),
                             arm=game.get("arm"), sha256=replay["sha256"],
                             **measure(path, game["candidate_port"])))
    counts = Counter(r["opening"] for r in rows if r["phase"] == "main")
    print(json.dumps({"openings_main": counts, "games": rows}, indent=2))


if __name__ == "__main__":
    main()
