"""Summarize how often a different candidate could affect the first-hit label."""

from collections import defaultdict
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent


def summarize(roots):
    counts = defaultdict(int)
    for rows in roots:
        assert len(rows) == 4 and len({r["candidate_id"] for r in rows}) == 4
        wins = [r["outcome"] == "own_first" for r in rows]
        prior = max(rows, key=lambda r: r["bc_logp"])
        counts["roots"] += 1
        counts["any_decisive"] += any(r["outcome"] in ("own_first", "received_first") for r in rows)
        counts["all_own_first"] += all(wins)
        counts["some_but_not_all_own_first"] += any(wins) and not all(wins)
        counts["never_own_first"] += not any(wins)
        counts["oracle_own_first"] += any(wins)
        counts["prior_own_first"] += prior["outcome"] == "own_first"
    return dict(counts)


def main():
    groups = defaultdict(list)
    path = HERE.parent / "fox_e1_firsthit" / "v2" / "rows.jsonl"
    for line in path.read_text().splitlines():
        row = json.loads(line)
        groups[row["root_id"]].append(row)
    out = {}
    for split in ("fit", "evaluation"):
        subset = [rs for rs in groups.values() if rs[0]["split"] == split]
        assert len(subset) == 256
        out[split] = {"all": summarize(subset)}
        for low, high in ((0, 8), (8, 16), (16, 31)):
            selected = [rs for rs in subset if low <= rs[0]["distance"] < high]
            out[split][f"distance_{low}_to_under_{high}"] = summarize(selected)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
