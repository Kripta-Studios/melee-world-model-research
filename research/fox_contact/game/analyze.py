"""Replay diagnostics: first hit and conservative unassisted-death proxy."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "pilot" / "e0"))
from parse_a6 import parse_game  # noqa: E402

EDGES = {"BATTLEFIELD": 68.4, "FINAL_DESTINATION": 85.5657}


def positive_damage(percent, stocks):
    delta = np.diff(percent.astype(float), prepend=percent[0])
    return (delta > 1e-4) & np.r_[False, stocks[1:] == stocks[:-1]]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cell", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--stage", choices=tuple(EDGES), help="required for legacy cells lacking stage in result.json")
    args = ap.parse_args()
    result = json.loads((args.cell / "result.json").read_text())
    replay = next((args.cell / "replays").rglob("*.slp"))
    arr, meta = parse_game(str(replay))
    ports = list(meta["ports"])
    cport = int(result["candidate_port"]) - 1
    ci = ports.index(cport); oi = 1 - ci
    cs = arr["stocks"][:, ci].astype(int); os = arr["stocks"][:, oi].astype(int)
    cp = arr["percent"][:, ci].astype(float); op = arr["percent"][:, oi].astype(float)
    recv, dealt = positive_damage(cp, cs), positive_damage(op, os)
    candidates = []
    if recv.any(): candidates.append((int(np.flatnonzero(recv)[0]), "opponent"))
    if dealt.any(): candidates.append((int(np.flatnonzero(dealt)[0]), "candidate"))
    first = min(candidates) if candidates else None
    stage = result.get("stage") or args.stage
    if stage is None:
        raise ValueError("stage absent from result; pass --stage")
    edge = EDGES[stage]
    deaths = []
    previous = 0
    for at in np.flatnonzero(cs[1:] < cs[:-1]) + 1:
        damage = float(np.diff(cp[previous:at + 1], prepend=cp[previous]).clip(min=0).sum())
        lo = max(previous, at - 60)
        off = (np.abs(arr["pos_x"][lo:at, ci]) > edge) | (arr["pos_y"][lo:at, ci] < 0)
        inferred = damage <= 1e-4 and bool(len(off) and (off[-1] or off.mean() >= .5))
        deaths.append({"frame_index": int(at), "damage_since_spawn": damage,
                       "offstage_fraction_last60": float(off.mean()) if len(off) else 0.,
                       "inferred_unassisted_death": inferred})
        previous = at
    payload = {"schema": "fox_contact_replay_diagnostic.v1",
               "cell": args.cell.name, "first_hit_by": None if first is None else first[1],
               "first_hit_frame_index": None if first is None else first[0],
               "candidate_damage_dealt": float(np.diff(op, prepend=op[0]).clip(min=0)[dealt].sum()),
               "candidate_deaths": deaths,
               "inferred_unassisted_deaths": sum(d["inferred_unassisted_death"] for d in deaths)}
    out = args.out or (args.cell / "diagnostic.json")
    out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps(payload, sort_keys=True))


if __name__ == "__main__":
    main()
