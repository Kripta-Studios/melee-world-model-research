"""Strict seed-cluster analysis for the frozen neutral2 confirm192."""
from __future__ import annotations
from collections import Counter, defaultdict
import argparse, hashlib, json, math, statistics
from pathlib import Path

CANDIDATE = "faynt:10M-Arena,neutral2=1/FOX"
CONTROL = "faynt:10M-Arena/FOX"
T95_DF95 = 1.661052

def stats(rows):
    scores = [r["score"] for r in rows]
    margins = [r["stocks_a"] - r["stocks_b"] for r in rows]
    return {"games": len(rows), "wins": sum(x == 1 for x in scores),
            "losses": sum(x == 0 for x in scores), "draws": sum(x == .5 for x in scores),
            "score": statistics.mean(scores) if scores else None,
            "stock_margin": statistics.mean(margins) if margins else None,
            "timeouts": sum(bool(r["timeout"]) for r in rows)}

def analyze(paths):
    schedules = [(16200, True), (16200, False), (16248, True), (16248, False)]
    normalized, by_batch, hashes = [], {}, []
    for batch, (path, (start, cand_a)) in enumerate(zip(paths, schedules), 1):
        blob = path.read_bytes(); hashes.append(hashlib.sha256(blob).hexdigest())
        raw = [json.loads(x) for x in blob.splitlines()]
        if len(raw) != 48 or {r["seed"] for r in raw} != set(range(start, start + 48)):
            raise ValueError(f"batch {batch}: wrong row count or seeds")
        expected = (CANDIDATE, CONTROL) if cand_a else (CONTROL, CANDIDATE)
        out = []
        for r in raw:
            if (r["a"], r["b"], r["a_char"], r["b_char"]) != (*expected, "FOX", "FOX"):
                raise ValueError(f"batch {batch}: policy/character mismatch")
            if r["stage"] not in ("BATTLEFIELD", "FINAL_DESTINATION") or r["a_port"] not in (1, 2) or not r["sim"] or not r["ucf"]:
                raise ValueError(f"batch {batch}: runtime/cell mismatch")
            n = dict(r, batch=batch, raw_score=r["score"], raw_a_port=r["a_port"], candidate_was_raw_a=cand_a)
            if not cand_a:
                n.update(a=r["b"], b=r["a"], score=1-r["score"], stocks_a=r["stocks_b"],
                         stocks_b=r["stocks_a"], a_port=3-r["a_port"])
            out.append(n)
        cells = Counter((r["stage"], r["a_port"]) for r in out)
        if cells != Counter({(s, p): 12 for s in ("BATTLEFIELD", "FINAL_DESTINATION") for p in (1, 2)}):
            raise ValueError(f"batch {batch}: not balanced by candidate stage/port")
        normalized += out; by_batch[str(batch)] = stats(out)
    groups = defaultdict(list)
    for r in normalized: groups[r["seed"]].append(r)
    if set(groups) != set(range(16200, 16296)) or any(len(v) != 2 or {x["candidate_was_raw_a"] for x in v} != {True, False} for v in groups.values()):
        raise ValueError("seed pairing/orientation invariant failed")
    pair_scores = {str(k): statistics.mean(x["score"] for x in v) for k, v in sorted(groups.items())}
    vals = list(pair_scores.values()); mean = statistics.mean(vals); sd = statistics.stdev(vals)
    se = sd / math.sqrt(len(vals)); lower = mean - T95_DF95 * se
    orient = {"candidate_raw_a": stats([r for r in normalized if r["candidate_was_raw_a"]]),
              "candidate_raw_b": stats([r for r in normalized if not r["candidate_was_raw_a"]])}
    diffs = [next(x["score"] for x in v if x["candidate_was_raw_a"]) - next(x["score"] for x in v if not x["candidate_was_raw_a"]) for v in groups.values()]
    timeout = [r for r in normalized if r["timeout"]]; death = [r for r in normalized if not r["timeout"]]
    result = {"schema": "fox_neutral2_confirm192.v1", "input_sha256": hashes,
      "primary": {"clusters": 96, "games": 192, "mean_pair_score": mean, "cluster_sd": sd,
                  "cluster_se": se, "t_0.95_df95": T95_DF95, "lower_95_one_sided": lower,
                  "criterion": "lower_95_one_sided > 0.5", "pass": lower > .5},
      "overall": stats(normalized), "by_raw_orientation": orient, "by_batch": by_batch,
      "by_seed_block": {"16200-16247": stats([r for r in normalized if r["seed"] < 16248]),
                         "16248-16295": stats([r for r in normalized if r["seed"] >= 16248])},
      "by_stage_port": {f"{s}/P{p}": stats([r for r in normalized if (r["stage"], r["a_port"]) == (s,p)]) for s in ("BATTLEFIELD", "FINAL_DESTINATION") for p in (1,2)},
      "by_termination": {"timeout": stats(timeout), "stock_ended": stats(death)},
      "timeout_winners": {"candidate": sum(r["score"] == 1 for r in timeout), "control": sum(r["score"] == 0 for r in timeout), "draw": sum(r["score"] == .5 for r in timeout)},
      "heterogeneity": {"batch_score_range": [min(x["score"] for x in by_batch.values()), max(x["score"] for x in by_batch.values())],
                         "batch_score_sd": statistics.stdev(x["score"] for x in by_batch.values()),
                         "orientation_pair_difference_mean_a_minus_b": statistics.mean(diffs),
                         "orientation_pair_difference_sd": statistics.stdev(diffs)},
      "pair_scores": pair_scores, "normalized": normalized,
      "decision": {"top1": "neutral2" if lower > .5 else "not_confirmed", "further_rounds": False}}
    return result

if __name__ == "__main__":
    p=argparse.ArgumentParser(); p.add_argument("batches", nargs=4, type=Path); p.add_argument("--out", required=True, type=Path); a=p.parse_args()
    a.out.write_text(json.dumps(analyze(a.batches), indent=2, sort_keys=True)+"\n")
