"""Create a path-free receipt for paired fixed-nair Dolphin cells."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "pilot" / "e0"))
from parse_a6 import parse_game  # noqa: E402

LABELS = {65: "nair", 66: "fair", 67: "bair", 68: "uair", 69: "dair"}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stock_audit(percent, stocks):
    rows = []
    life_max = [float(percent[0, p]) for p in range(2)]
    for i in range(1, len(stocks)):
        for p in range(2):
            life_max[p] = max(life_max[p], float(percent[i - 1, p]))
            if stocks[i, p] < stocks[i - 1, p]:
                rows.append({"column": p, "frame_row": i,
                             "max_percent_life": round(life_max[p], 3),
                             "fall_without_damage": life_max[p] < .5})
                life_max[p] = 0.0
    return rows


def attack_rows(data, own):
    action, rival = data["action"][:, own], 1 - own
    attacking = np.isin(action, list(LABELS)) & (data["stocks"][:, own] > 0)
    starts = np.flatnonzero(attacking & ~np.r_[False, attacking[:-1]])
    out = Counter()
    for start in starts:
        move = int(action[start])
        end = int(start)
        while end + 1 < len(action) and attacking[end + 1]:
            end += 1
        confirm_end = min(len(action) - 1, end + 10)
        dealt = np.diff(data["percent"][:, rival].astype(float), prepend=float(data["percent"][0, rival]))
        confirmed = bool(np.any(dealt[start:confirm_end + 1] > .0001))
        out[(move, confirmed)] += 1
    return {LABELS[m]: {"sequences": out[(m, False)] + out[(m, True)],
                        "confirmed": out[(m, True)]}
            for m in LABELS if out[(m, False)] + out[(m, True)]}


def cell(label: str, directory: Path):
    result_path, metrics_path = directory / "result.json", directory / "candidate_metrics.json"
    result = json.loads(result_path.read_bytes())
    replay = next((directory / "replays").rglob("*.slp"))
    data, meta = parse_game(str(replay))
    port = int(result["candidate_port"])
    own = list(meta["ports"]).index(port - 1); rival = 1 - own
    delta = np.diff(data["percent"].astype(float), axis=0, prepend=data["percent"][:1].astype(float))
    own_hit = np.flatnonzero(delta[:, rival] > .0001)
    rival_hit = np.flatnonzero(delta[:, own] > .0001)
    first = "candidate" if len(own_hit) and (not len(rival_hit) or own_hit[0] < rival_hit[0]) else "opponent"
    losses = stock_audit(data["percent"], data["stocks"])
    final = result["result"]
    metrics = json.loads(metrics_path.read_bytes())
    return {
        "label": label, "arm": result["arm"], "candidate_port": port,
        "frames": int(final["frames"]), "winner": int(final["winner"]),
        "final_stocks": {"candidate": int(final["stocks"][str(port)]),
                         "opponent": int(final["stocks"][str(3 - port)])},
        "final_percent": {"candidate": float(final["percent"][str(port)]),
                          "opponent": float(final["percent"][str(3 - port)])},
        "first_hit": first, "aerials": attack_rows(data, own),
        "candidate_autodeaths": sum(x["fall_without_damage"] for x in losses if x["column"] == own),
        "opponent_autodeaths": sum(x["fall_without_damage"] for x in losses if x["column"] == rival),
        "named_nair_decisions": int(metrics.get("decisions", {}).get("nair", 0)),
        "sha256": {"result": digest(result_path), "candidate_metrics": digest(metrics_path),
                   "replay": digest(replay)},
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cell", action="append", required=True,
                    help="label=raw_output_directory")
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    rows = []
    for spec in args.cell:
        label, path = spec.split("=", 1)
        rows.append(cell(label, Path(path)))
    payload = {"schema": "fox_contact_fixed_nair_ab_result.v1", "cells": rows}
    args.out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps(rows, sort_keys=True))


if __name__ == "__main__":
    main()
