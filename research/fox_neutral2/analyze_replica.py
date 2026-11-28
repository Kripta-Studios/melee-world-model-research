"""Analyze the frozen independent neutral2 orientation replica (never pool N16)."""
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
SEEDS = set(range(16100, 16124))


def _stats(rows):
    if not rows:
        return {"games": 0, "wins": 0, "losses": 0, "draws": 0,
                "score": None, "stock_margin": None, "timeouts": 0}
    return {"games": len(rows), "wins": sum(r["score"] == 1 for r in rows),
            "losses": sum(r["score"] == 0 for r in rows),
            "draws": sum(r["score"] == 0.5 for r in rows),
            "score": mean(r["score"] for r in rows),
            "stock_margin": mean(r["stocks_a"] - r["stocks_b"] for r in rows),
            "timeouts": sum(bool(r["timeout"]) for r in rows)}


def _validate_arm(raw_rows, candidate_is_a):
    if len(raw_rows) != 24 or {r["seed"] for r in raw_rows} != SEEDS:
        raise ValueError("each arm must contain the same frozen seeds 16100-16123")
    expected = (CANDIDATE, CONTROL) if candidate_is_a else (CONTROL, CANDIDATE)
    normalized = []
    for raw in raw_rows:
        if (raw["a"], raw["b"], raw["a_char"], raw["b_char"]) != (*expected, "FOX", "FOX"):
            raise ValueError("unexpected policy order or character")
        if raw["stage"] not in STAGES or raw["a_port"] not in (1, 2) or not raw["sim"] or not raw["ucf"]:
            raise ValueError("unexpected stage, port or runtime")
        row = dict(raw, raw_score=raw["score"], raw_a_port=raw["a_port"],
                   candidate_was_raw_a=candidate_is_a)
        if not candidate_is_a:
            row.update(a=raw["b"], b=raw["a"], score=1.0 - raw["score"],
                       stocks_a=raw["stocks_b"], stocks_b=raw["stocks_a"],
                       a_port=3 - raw["a_port"])
        normalized.append(row)
    cells = Counter((r["stage"], r["a_port"]) for r in normalized)
    if cells != Counter({(stage, port): 6 for stage in STAGES for port in (1, 2)}):
        raise ValueError("arm is not balanced 6 per candidate stage x port cell")
    return normalized


def analyze_replica(arm_a, arm_b):
    if {r["seed"] for r in arm_a} != {r["seed"] for r in arm_b}:
        raise ValueError("arms must use the same frozen seeds")
    a = _validate_arm(arm_a, True)
    b = _validate_arm(arm_b, False)
    rows = a + b
    overall, by_a, by_b = _stats(rows), _stats(a), _stats(b)
    criterion = (overall["score"] >= 28 / 48 and by_a["score"] >= 0.5
                 and by_b["score"] >= 0.5 and overall["stock_margin"] > 0)
    return {
        "schema": "fox_neutral2_independent_replica48.v1",
        "scope": "independent_replica_only; excludes smoke and exploratory_n16",
        "candidate": CANDIDATE, "control": CONTROL,
        "seeds": "16100-16123 repeated in both raw orientations",
        "overall": overall,
        "by_raw_order": {"candidate_a": by_a, "candidate_b": by_b},
        "by_termination": {
            "timeout": _stats([r for r in rows if r["timeout"]]),
            "death": _stats([r for r in rows if not r["timeout"]]),
        },
        "by_stage_port": {f"{s}/P{p}": _stats([r for r in rows
                          if (r["stage"], r["a_port"]) == (s, p)])
                          for s in STAGES for p in (1, 2)},
        "decision": {
            "criterion": "score>=28/48 AND score>=0.5 in each raw order AND stock_margin>0",
            "meets_descriptive_consistency_criterion": criterion,
            "promotion_authorized": False,
        },
        "normalized": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm_a", type=Path)
    parser.add_argument("arm_b", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    blobs = [args.arm_a.read_bytes(), args.arm_b.read_bytes()]
    raw = [[json.loads(line) for line in blob.splitlines()] for blob in blobs]
    result = analyze_replica(*raw)
    result["input_sha256"] = [hashlib.sha256(blob).hexdigest() for blob in blobs]
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")

