"""Independent strict validation of the four raw batches; does not import analyze.py."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path


CANDIDATE = "faynt:10M-Arena,tactical=risk1/FOX"
CONTROL = "faynt:10M-Arena/FOX"
PLANS = ((1, 15000, True), (2, 15048, False), (3, 15096, True), (4, 15144, False))
STAGES = {"BATTLEFIELD", "FINAL_DESTINATION"}


def require_type(value, kind, label):
    if type(value) is not kind:
        raise ValueError(f"{label}: expected exact {kind.__name__}, got {type(value).__name__}")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate_row(row, batch_id, expected_a, expected_b, seeds, candidate_is_a):
    required = {"time", "a", "b", "a_char", "b_char", "stage", "score", "stocks_a", "stocks_b",
                "frames", "a_port", "seed", "timeout", "sim", "ucf"}
    missing = required - row.keys()
    if missing:
        raise ValueError(f"batch {batch_id}: missing fields {sorted(missing)}")
    if (row["a"], row["b"], row["a_char"], row["b_char"]) != (expected_a, expected_b, "FOX", "FOX"):
        raise ValueError(f"batch {batch_id}: unexpected policy/character controls")
    require_type(row["seed"], int, "seed")
    require_type(row["a_port"], int, "a_port")
    require_type(row["stocks_a"], int, "stocks_a")
    require_type(row["stocks_b"], int, "stocks_b")
    require_type(row["frames"], int, "frames")
    require_type(row["timeout"], bool, "timeout")
    require_type(row["sim"], bool, "sim")
    require_type(row["ucf"], bool, "ucf")
    if type(row["score"]) not in (int, float) or isinstance(row["score"], bool):
        raise ValueError("score must be numeric, not bool")
    if row["seed"] not in seeds or row["a_port"] not in (1, 2) or row["stage"] not in STAGES:
        raise ValueError(f"batch {batch_id}: seed/port/stage outside frozen controls")
    if row["score"] not in (0, 0.5, 1) or not all(0 <= row[k] <= 4 for k in ("stocks_a", "stocks_b")):
        raise ValueError(f"batch {batch_id}: invalid score/stocks")
    if row["frames"] <= 0 or not row["sim"] or not row["ucf"] or not math.isfinite(float(row["time"])):
        raise ValueError(f"batch {batch_id}: invalid frame/sim/UCF/time controls")
    delta = row["stocks_a"] - row["stocks_b"]
    if delta and row["score"] != float(delta > 0):
        raise ValueError(f"batch {batch_id}: winner conflicts with stocks")
    candidate_score = float(row["score"] if candidate_is_a else 1 - row["score"])
    candidate_port = row["a_port"] if candidate_is_a else 3 - row["a_port"]
    return candidate_score, candidate_port


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--prereg", required=True, type=Path)
    parser.add_argument("--attestation", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    prereg = json.loads(args.prereg.read_text())
    audit = json.loads(args.attestation.read_text())
    pins = prereg["pinned"]
    comparisons = {
        "backend": pins["backend_sha256"], "selector": pins["selector_sha256"],
        "runner": pins["runner_sha256"], "run_script": pins["run_script_sha256"],
        "analysis": pins["analysis_sha256"], "model": pins["model_sha256"],
    }
    for name, expected in comparisons.items():
        if audit["files"][name] != expected:
            raise ValueError(f"runtime audit differs from prereg pin at {name}")
    for name in ("melee_llm", "melee_brute", "slippi_ai"):
        if audit["revisions"][name] != pins[f"{name}_revision"]:
            raise ValueError(f"runtime revision differs at {name}")

    summary, seen_global = [], set()
    total_wins = total_losses = total_draws = total_timeouts = 0
    for batch_id, first_seed, candidate_is_a in PLANS:
        raw_path = args.root / f"batch_{batch_id}" / "results.jsonl"
        rows = [json.loads(line) for line in raw_path.read_bytes().splitlines()]
        if len(rows) != 48:
            raise ValueError(f"batch {batch_id}: expected 48 rows")
        seeds, cells, scores = set(range(first_seed, first_seed + 48)), Counter(), []
        expected_a, expected_b = ((CANDIDATE, CONTROL) if candidate_is_a else (CONTROL, CANDIDATE))
        for row in rows:
            score, port = validate_row(row, batch_id, expected_a, expected_b, seeds, candidate_is_a)
            if row["seed"] in seen_global:
                raise ValueError(f"duplicate seed {row['seed']}")
            seen_global.add(row["seed"])
            cells[row["stage"], port] += 1
            scores.append(score)
        if {row["seed"] for row in rows} != seeds:
            raise ValueError(f"batch {batch_id}: missing/duplicate seeds")
        expected_cells = Counter({(stage, port): 12 for stage in STAGES for port in (1, 2)})
        if cells != expected_cells:
            raise ValueError(f"batch {batch_id}: unbalanced candidate stage/port cells")
        metrics_path = args.root / f"batch_{batch_id}" / "selector_metrics.json"
        metrics = json.loads(metrics_path.read_text())
        if metrics.get("mode") != "risk1" or set(metrics.get("reasons", {})) - {
                "unchanged", "offstage_inward", "high_percent_edge"}:
            raise ValueError(f"batch {batch_id}: invalid selector telemetry")
        if sum(metrics["reasons"].values()) != metrics["frames"] or metrics["frames"] <= 0:
            raise ValueError(f"batch {batch_id}: inconsistent selector frame controls")
        log = (args.root / f"batch_{batch_id}" / "run.log").read_text()
        if not log.startswith("[faynt_backend_override] Faynt eager backend = cpu\n") or "real " not in log:
            raise ValueError(f"batch {batch_id}: backend/timing control absent from log")
        wins, losses, draws = scores.count(1.0), scores.count(0.0), scores.count(0.5)
        timeouts = sum(row["timeout"] for row in rows)
        total_wins += wins; total_losses += losses; total_draws += draws; total_timeouts += timeouts
        summary.append({"batch": batch_id, "first_seed": first_seed, "candidate_is_raw_a": candidate_is_a,
                        "raw_sha256": sha256(raw_path), "wins": wins, "losses": losses, "draws": draws,
                        "score_sum": sum(scores), "timeouts": timeouts, "cells": 4, "per_cell": 12,
                        "selector_frames": metrics["frames"]})
    output = {"schema": "fox_risk1_mac_confirm192_strict_validation.v1", "valid": True,
              "runtime_pins_match_prereg": True, "games": 192, "unique_seeds": len(seen_global),
              "wins": total_wins, "losses": total_losses, "draws": total_draws,
              "score_sum": total_wins + total_draws * 0.5, "timeouts": total_timeouts, "batches": summary}
    args.out.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n")
    print(json.dumps(output, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
