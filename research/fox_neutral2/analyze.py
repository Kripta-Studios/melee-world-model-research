"""Strict validation and candidate-normalized scoring for neutral2."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from statistics import mean


CANDIDATE = "faynt:10M-Arena,neutral2=1/FOX"
CONTROL = "faynt:10M-Arena/FOX"
STAGES = ("BATTLEFIELD", "FINAL_DESTINATION")


def normalize(raw, candidate_is_a, seed_slot):
    out = dict(raw, raw_score=raw["score"], raw_a_port=raw["a_port"],
               candidate_was_raw_a=candidate_is_a, seed_slot=seed_slot,
               order_arm="candidate_a" if candidate_is_a else "candidate_b")
    if candidate_is_a:
        return out
    out.update(a=raw["b"], b=raw["a"], score=1.0 - raw["score"],
               stocks_a=raw["stocks_b"], stocks_b=raw["stocks_a"],
               a_port=3 - raw["a_port"])
    return out


def _stats(rows):
    return {"games": len(rows), "wins": sum(r["score"] == 1 for r in rows),
            "losses": sum(r["score"] == 0 for r in rows),
            "draws": sum(r["score"] == 0.5 for r in rows),
            "score": mean(r["score"] for r in rows),
            "stock_margin": mean(r["stocks_a"] - r["stocks_b"] for r in rows),
            "timeouts": sum(bool(r["timeout"]) for r in rows)}


def analyze_rows(raw_rows, first_seed, games):
    if games not in (4, 16):
        raise ValueError("neutral2 analysis accepts the frozen 4-game smoke or 16-game cohort")
    if len(raw_rows) != games or {r["seed"] for r in raw_rows} != set(range(first_seed, first_seed + games)):
        raise ValueError("missing, duplicate or unexpected seeds")
    normalized = []
    order = Counter()
    for raw in raw_rows:
        candidate_is_a = raw["a"] == CANDIDATE and raw["b"] == CONTROL
        candidate_is_b = raw["a"] == CONTROL and raw["b"] == CANDIDATE
        if not (candidate_is_a or candidate_is_b):
            raise ValueError("unexpected policy order")
        if (raw["a_char"], raw["b_char"], raw["sim"], raw["ucf"]) != ("FOX", "FOX", True, True):
            raise ValueError("unexpected characters or runtime settings")
        if raw["stage"] not in STAGES or raw["a_port"] not in (1, 2):
            raise ValueError("invalid stage or port")
        seed_slot = (raw["seed"] - first_seed) // 4 + 1
        row = normalize(raw, candidate_is_a, seed_slot)
        normalized.append(row)
        order["candidate_a" if candidate_is_a else "candidate_b"] += 1
    cells = Counter((r["stage"], r["a_port"]) for r in normalized)
    if set(cells) != {(s, p) for s in STAGES for p in (1, 2)} or len(set(cells.values())) != 1:
        raise ValueError("unbalanced candidate stage/port cells")
    if games == 16 and order != {"candidate_a": 8, "candidate_b": 8}:
        raise ValueError("unbalanced raw A/B order")
    return {"schema": "fox_neutral2_exploratory_score.v1",
            "candidate": CANDIDATE, "control": CONTROL,
            "first_seed": first_seed, "exploratory": True,
            "design": {"raw_order": dict(order),
                       "stage_port_counts": {f"{s}/P{p}": cells[s, p] for s in STAGES for p in (1, 2)}},
            "overall": _stats(normalized),
            "by_raw_order": {
                "candidate_a": _stats([r for r in normalized if r["candidate_was_raw_a"]]),
                "candidate_b": _stats([r for r in normalized if not r["candidate_was_raw_a"]]),
            },
            "by_stage_port": {f"{s}/P{p}": _stats([r for r in normalized
                              if (r["stage"], r["a_port"]) == (s, p)])
                              for s in STAGES for p in (1, 2)},
            "normalized": normalized}


def analyze_files(paths, first_seed, games):
    blobs = [path.read_bytes() for path in paths]
    rows = [json.loads(line) for blob in blobs for line in blob.splitlines()]
    out = analyze_rows(rows, first_seed, games)
    out["input_sha256"] = [hashlib.sha256(blob).hexdigest() for blob in blobs]
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, nargs="+")
    parser.add_argument("--first-seed", required=True, type=int)
    parser.add_argument("--games", required=True, type=int)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.write_text(json.dumps(analyze_files(args.results, args.first_seed, args.games),
                                   indent=2, sort_keys=True) + "\n")

