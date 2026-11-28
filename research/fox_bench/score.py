"""Summarize one balanced, every-frame Fox mirror pilot from the local farm."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from statistics import mean


STAGES = ("BATTLEFIELD", "FINAL_DESTINATION")


def summarize(path, candidate, opponent, first_seed, games):
    if games < 4 or games % 4:
        raise ValueError("game count must include complete four-game stage/port blocks")
    if candidate == opponent:
        raise ValueError("candidate and opponent must have distinct policy labels")
    raw = path.read_bytes()
    rows = [json.loads(line) for line in raw.splitlines()]
    if len(rows) != games or {r["seed"] for r in rows} != set(range(first_seed, first_seed + games)):
        raise ValueError("missing, duplicate or unexpected game seeds")
    cells = Counter()
    for row in rows:
        if (row["a"], row["b"], row["a_char"], row["b_char"]) != (candidate, opponent, "FOX", "FOX"):
            raise ValueError("unexpected policy, seat or character")
        if row["sim"] is not True or row["ucf"] is not True or row["stage"] not in STAGES:
            raise ValueError("unexpected simulator, UCF setting or stage")
        if row["a_port"] not in (1, 2) or row["score"] not in (0, 0.5, 1):
            raise ValueError("invalid port or score")
        if any(type(row[k]) is not int or not 0 <= row[k] <= 4 for k in ("stocks_a", "stocks_b")):
            raise ValueError("invalid stock count")
        delta = row["stocks_a"] - row["stocks_b"]
        if delta and row["score"] != float(delta > 0):
            raise ValueError("winner inconsistent with final stocks")
        cells[row["stage"], row["a_port"]] += 1
    if len(cells) != 4 or set(cells.values()) != {games // 4}:
        raise ValueError("unbalanced stage/port assignments")

    def stats(group):
        return dict(games=len(group), wins=sum(r["score"] == 1 for r in group),
                    losses=sum(r["score"] == 0 for r in group), draws=sum(r["score"] == 0.5 for r in group),
                    score=mean(r["score"] for r in group),
                    stock_margin=mean(r["stocks_a"] - r["stocks_b"] for r in group),
                    timeouts=sum(r["timeout"] for r in group))

    return dict(candidate=candidate, opponent=opponent, first_seed=first_seed,
                input_sha256=hashlib.sha256(raw).hexdigest(), overall=stats(rows),
                by_stage_port={f"{stage}/P{port}": stats([r for r in rows if
                               (r["stage"], r["a_port"]) == (stage, port)]) for stage, port in sorted(cells)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--opponent", required=True)
    parser.add_argument("--first-seed", required=True, type=int)
    parser.add_argument("--games", required=True, type=int)
    args = parser.parse_args()
    print(json.dumps(summarize(args.results, args.candidate, args.opponent, args.first_seed, args.games), indent=2))
