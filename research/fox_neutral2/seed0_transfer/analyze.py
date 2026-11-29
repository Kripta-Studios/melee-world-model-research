"""Validate and summarize the frozen four-cell seed-0 transfer diagnostic."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean

C = "faynt:10M-Arena,neutral2=1/FOX"
V = "faynt:10M-Arena/FOX"
CELLS = {
    "bf_p1": ("BATTLEFIELD", 16600, C, V, 1),
    "bf_p2": ("BATTLEFIELD", 16601, V, C, 2),
    "fd_p1": ("FINAL_DESTINATION", 16602, C, V, 1),
    "fd_p2": ("FINAL_DESTINATION", 16603, V, C, 2),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    rows, hashes, cells, selected, frames = [], {}, {}, 0, 0
    for name, (stage, seed, pa, pb, candidate_port) in CELLS.items():
        path = a.root / name / "results.jsonl"
        raw = path.read_bytes()
        got = [json.loads(x) for x in raw.splitlines()]
        if len(got) != 1:
            raise ValueError(f"{name}: expected one row")
        r = got[0]
        if (r["stage"], r["seed"], r["a"], r["b"], r["a_port"], r["sim"], r["ucf"]) != (
                stage, seed, pa, pb, 1, True, True):
            raise ValueError(f"{name}: frozen contract mismatch")
        candidate_is_a = pa == C
        score = r["score"] if candidate_is_a else 1 - r["score"]
        margin = ((r["stocks_a"] - r["stocks_b"]) if candidate_is_a
                  else (r["stocks_b"] - r["stocks_a"]))
        metrics = json.loads((a.root / name / "selector_metrics.json").read_text())
        cells[name] = {"stage": stage, "candidate_port": candidate_port, "game_seed": seed,
                       "score": score, "stock_margin": margin, "timeout": r["timeout"],
                       "selected": metrics["selected"], "candidate_frames": metrics["frames"]}
        rows.append((score, margin, bool(r["timeout"])))
        selected += metrics["selected"]
        frames += metrics["frames"]
        hashes[name] = hashlib.sha256(raw).hexdigest()
    result = {"schema": "fox_neutral2_seed0_transfer_result.v1", "valid": True,
              "policy_seed": 0, "policy_reset_each_game": True,
              "distinct_game_seeds": sorted(v[1] for v in CELLS.values()),
              "cells": cells,
              "aggregate": {"games": 4, "score": mean(x[0] for x in rows),
                            "stock_margin": mean(x[1] for x in rows),
                            "timeouts": sum(x[2] for x in rows), "selected": selected,
                            "candidate_frames": frames,
                            "selection_rate": selected / frames if frames else 0},
              "raw_sha256": hashes,
              "scope": "simulator-only transfer diagnostic; not Elo, promotion or result selection"}
    a.out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
