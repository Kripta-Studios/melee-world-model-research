"""Validate, normalize and score the preregistered 192-game Mac confirmation."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, stdev


CANDIDATE = "faynt:10M-Arena,tactical=risk1/FOX"
CONTROL = "faynt:10M-Arena/FOX"
T_CRITICAL_95_ONE_SIDED_DF191 = 1.652870547230389
BATCHES = (
    {"id": 1, "seed": 15000, "candidate_is_a": True},
    {"id": 2, "seed": 15048, "candidate_is_a": False},
    {"id": 3, "seed": 15096, "candidate_is_a": True},
    {"id": 4, "seed": 15144, "candidate_is_a": False},
)


def normalize(raw, candidate_is_a, batch_id):
    out = dict(raw)
    out.update(batch_id=batch_id, raw_a=raw["a"], raw_b=raw["b"], raw_score=raw["score"],
               raw_a_port=raw["a_port"], candidate_was_raw_a=candidate_is_a)
    if candidate_is_a:
        return out
    out.update(a=raw["b"], b=raw["a"], a_char=raw["b_char"], b_char=raw["a_char"],
               score=1.0 - raw["score"], stocks_a=raw["stocks_b"], stocks_b=raw["stocks_a"],
               a_port=3 - raw["a_port"])
    return out


def primary(scores):
    if len(scores) != 192:
        raise ValueError("primary analysis requires exactly 192 games")
    value = mean(scores)
    standard_error = stdev(scores) / math.sqrt(len(scores))
    lower = value - T_CRITICAL_95_ONE_SIDED_DF191 * standard_error
    return {"n": len(scores), "score": value, "standard_error": standard_error,
            "method": "game-level Student-t lower bound, one-sided 95%, df=191",
            "lower_95_one_sided": lower, "threshold": 0.5, "passes": lower > 0.5}


def stats(rows):
    return {"games": len(rows), "wins": sum(r["score"] == 1 for r in rows),
            "losses": sum(r["score"] == 0 for r in rows), "draws": sum(r["score"] == 0.5 for r in rows),
            "score": mean(r["score"] for r in rows),
            "stock_margin": mean(r["stocks_a"] - r["stocks_b"] for r in rows),
            "timeouts": sum(r["timeout"] for r in rows)}


def load_batch(root, plan):
    path = root / f"batch_{plan['id']}" / "results.jsonl"
    raw_bytes = path.read_bytes()
    raw = [json.loads(line) for line in raw_bytes.splitlines()]
    if len(raw) != 48 or {r["seed"] for r in raw} != set(range(plan["seed"], plan["seed"] + 48)):
        raise ValueError(f"batch {plan['id']}: unexpected rows or seeds")
    expected = (CANDIDATE, CONTROL) if plan["candidate_is_a"] else (CONTROL, CANDIDATE)
    if any((r["a"], r["b"]) != expected for r in raw):
        raise ValueError(f"batch {plan['id']}: policy order changed")
    rows = [normalize(r, plan["candidate_is_a"], plan["id"]) for r in raw]
    cells = Counter((r["stage"], r["a_port"]) for r in rows)
    if cells != Counter({(stage, port): 12 for stage in ("BATTLEFIELD", "FINAL_DESTINATION") for port in (1, 2)}):
        raise ValueError(f"batch {plan['id']}: unbalanced stage/port cells: {cells}")
    if any(not r["sim"] or not r["ucf"] for r in rows):
        raise ValueError(f"batch {plan['id']}: simulator/UCF contract changed")
    return rows, hashlib.sha256(raw_bytes).hexdigest()


def heterogeneity(batch_stats, overall_score):
    variance = overall_score * (1 - overall_score)
    q = sum(b["games"] * (b["score"] - overall_score) ** 2 for b in batch_stats) / variance if variance else 0.0
    df = len(batch_stats) - 1
    return {"method": "Cochran Q on four batch scores (descriptive)", "q": q, "df": df,
            "i_squared": max(0.0, (q - df) / q) if q else 0.0,
            "batch_score_min": min(b["score"] for b in batch_stats),
            "batch_score_max": max(b["score"] for b in batch_stats),
            "batch_score_sd": stdev(b["score"] for b in batch_stats)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--normalized", required=True, type=Path)
    parser.add_argument("--score", required=True, type=Path)
    args = parser.parse_args()
    all_rows, hashes, per_batch = [], {}, []
    for plan in BATCHES:
        rows, digest = load_batch(args.root, plan)
        all_rows.extend(rows)
        hashes[f"batch_{plan['id']}"] = digest
        per_batch.append({"batch_id": plan["id"], "first_seed": plan["seed"],
                          "candidate_was_raw_a": plan["candidate_is_a"], **stats(rows)})
    result = {"schema": "fox_risk1_mac_confirm192_score.v1", "candidate": CANDIDATE, "control": CONTROL,
              "exploratory_cohorts_included": False, "raw_sha256": hashes, "primary": primary([r["score"] for r in all_rows]),
              "overall": stats(all_rows), "batches": per_batch,
              "heterogeneity": heterogeneity(per_batch, mean(r["score"] for r in all_rows))}
    args.normalized.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in all_rows), encoding="utf-8")
    args.score.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
