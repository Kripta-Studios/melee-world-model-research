"""Fit a local-only rating overlay from real result rows plus the pinned public graph.

Input JSONL rows must be one of:
  {"opponent": "faynt", "score": 1.0}
  {"p1": "neutral2", "p2": "faynt", "score": 1.0}
Score is from neutral2's perspective and must be 0, 0.5, or 1.
This tool performs no network writes and cannot publish to the official board.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import analyze_plan as plan


def read_rows(path: Path, known: set[str]):
    rows = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        opponent = row.get("opponent")
        if opponent is None:
            names = (row.get("p1"), row.get("p2"))
            if "neutral2" not in names:
                raise ValueError(f"line {line_no}: expected one side named neutral2")
            opponent = names[1] if names[0] == "neutral2" else names[0]
        score = row.get("score")
        if opponent not in known or score not in (0, 0.5, 1):
            raise ValueError(f"line {line_no}: invalid opponent or score")
        rows.append((opponent, float(score)))
    if not rows:
        raise ValueError("no result rows")
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("results", type=Path)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    snapshot_path = plan.PUBLIC_SNAPSHOT_PATH
    snapshot = plan.load_public_snapshot()
    base_games, players = plan.graph_from_standings(snapshot)
    rows = read_rows(args.results, set(players))
    additions = [(plan.NEW, opponent, score) for opponent, score in rows]
    rating = plan.ratings(base_games, players, additions)
    ordered = sorted(rating.items(), key=lambda x: -x[1])
    result = {
        "scope": "LOCAL OVERLAY ONLY; real local results added to a frozen public graph; not an official rating or submission",
        "public_board_unchanged": True,
        "inputs": {"distributed_public_snapshot_sha256": plan.sha256(snapshot_path),
                   "original_api_raw_sha256": "7ef47a46f83b35bd4a639265b31556fb064a06b4e34adae413e1f4332af44242",
                   "real_results_path": str(args.results),
                   "real_results_sha256": hashlib.sha256(args.results.read_bytes()).hexdigest(),
                   "real_results_games": len(rows)},
        "neutral2": {"elo": rating[plan.NEW],
                     "rank": next(i for i, x in enumerate(ordered, 1) if x[0] == plan.NEW),
                     "above_frozen_3403": rating[plan.NEW] > 3403,
                     "above_refit_faynt": rating[plan.NEW] > rating["faynt"]},
        "refit_faynt_elo": rating["faynt"],
        "record_by_opponent": {},
        "local_ranking": [{"id": p.replace(plan.NEW, "neutral2"), "elo": elo} for p, elo in ordered],
    }
    for opponent, score in rows:
        rec = result["record_by_opponent"].setdefault(opponent, {"wins": 0, "losses": 0, "draws": 0})
        rec["wins" if score == 1 else "losses" if score == 0 else "draws"] += 1
    text = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.out:
        args.out.write_text(text, encoding="utf-8")
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
