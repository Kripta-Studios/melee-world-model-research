"""Strict paired summary and frozen ladder gates for chunk Dolphin rows."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import statistics

ARMS = {"control", "candidate"}
STAGES = {"BATTLEFIELD", "FINAL_DESTINATION"}


def _margin(row: dict) -> int:
    return int(row["candidate_stocks"]) - int(row["opponent_stocks"])


def analyze(rows: list[dict], opponent: str, phase: str) -> dict:
    expected_reps = {"main": 1, "main+replica": 2}[phase]
    selected = [r for r in rows if r["opponent"] == opponent and r["phase"] in (
        {"main"} if phase == "main" else {"main", "replica"})]
    expected_n = expected_reps * 4 * 2
    if len(selected) != expected_n:
        raise ValueError(f"expected {expected_n} rows, got {len(selected)}")
    if any(r.get("technical_exclusion") for r in selected):
        raise ValueError("technical exclusions make the gate fail closed")
    counts = Counter((r["phase"], r["stage"], int(r["candidate_port"]), r["arm"])
                     for r in selected)
    phases = {"main"} if phase == "main" else {"main", "replica"}
    expected = Counter((p, s, port, arm) for p in phases for s in STAGES
                       for port in (1, 2) for arm in ARMS)
    if counts != expected:
        raise ValueError("stage/port/arm cells are not exactly balanced")

    pairs: dict[tuple, dict[str, dict]] = defaultdict(dict)
    for row in selected:
        key = (row["phase"], row["stage"], int(row["candidate_port"]), int(row["policy_seed"]))
        if row["arm"] in pairs[key]:
            raise ValueError(f"duplicate arm in pair {key}")
        pairs[key][row["arm"]] = row
    if len(pairs) != expected_reps * 4 or any(set(pair) != ARMS for pair in pairs.values()):
        raise ValueError("policy-seed pairing invariant failed")

    candidate = [r for r in selected if r["arm"] == "candidate"]
    control = [r for r in selected if r["arm"] == "control"]
    deltas = [_margin(pair["candidate"]) - _margin(pair["control"])
              for pair in pairs.values()]
    wins = sum(bool(r["won"]) for r in candidate)
    cell_wins = {f"{stage}/P{port}": sum(bool(r["won"]) for r in candidate
                 if r["stage"] == stage and int(r["candidate_port"]) == port)
                 for stage in sorted(STAGES) for port in (1, 2)}
    positive_delta = statistics.fmean(deltas) > 0
    gate = ((wins >= 3 and positive_delta) if phase == "main" else
            (wins >= 6 and min(cell_wins.values()) >= 1 and positive_delta))
    return {
        "schema": "fox_chunks_dolphin_summary.v1",
        "opponent": opponent,
        "phase": phase,
        "games_per_arm": len(candidate),
        "candidate_wins": wins,
        "control_wins": sum(bool(r["won"]) for r in control),
        "candidate_stock_margin_mean": statistics.fmean(map(_margin, candidate)),
        "control_stock_margin_mean": statistics.fmean(map(_margin, control)),
        "paired_stock_margin_deltas": deltas,
        "paired_stock_margin_delta_mean": statistics.fmean(deltas),
        "candidate_wins_by_stage_port": cell_wins,
        "gate": "replica_signal" if phase == "main" else "stable_win",
        "gate_pass": gate,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=Path, required=True)
    parser.add_argument("--opponent", required=True)
    parser.add_argument("--phase", choices=("main", "main+replica"), required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.rows.read_text().splitlines() if line.strip()]
    result = analyze(rows, args.opponent, args.phase)
    text = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.out:
        args.out.write_text(text)
    print(text, end="")


if __name__ == "__main__":
    main()
