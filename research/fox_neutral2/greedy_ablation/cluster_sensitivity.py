"""Post-run conservative sensitivity: cluster the two raw orientations by seed."""
from __future__ import annotations

from collections import defaultdict
import argparse
import json
import math
from pathlib import Path
import statistics


T975_DF7 = 2.364624251


def summary(values):
    mean = statistics.mean(values)
    sd = statistics.stdev(values)
    se = sd / math.sqrt(len(values))
    return {
        "clusters": len(values), "mean": mean, "sd": sd, "se": se,
        "t_0.975_df7": T975_DF7,
        "ci95_two_sided": [mean - T975_DF7 * se, mean + T975_DF7 * se],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    source = json.loads(args.result.read_text())
    grouped = defaultdict(dict)
    for row in source["normalized"]:
        grouped[(row["seed"], row["orientation"])][row["arm"]] = row
    by_seed = defaultdict(list)
    for (seed, _), pair in grouped.items():
        by_seed[seed].append({
            "score": pair["neutral2"]["score"] - pair["greedyall"]["score"],
            "stock": pair["neutral2"]["stock_margin"] - pair["greedyall"]["stock_margin"],
        })
    if set(by_seed) != set(range(16800, 16808)) or any(len(rows) != 2 for rows in by_seed.values()):
        raise ValueError("expected eight seeds with two orientations each")
    score_by_seed = {seed: statistics.mean(row["score"] for row in by_seed[seed])
                     for seed in sorted(by_seed)}
    stock_by_seed = {seed: statistics.mean(row["stock"] for row in by_seed[seed])
                     for seed in sorted(by_seed)}
    output = {
        "schema": "fox_neutral2_greedy_ablation_seed_cluster_sensitivity.v1",
        "status": "post-run conservative sensitivity; not preregistered primary",
        "reason": "the 16 paired games contain only eight unique game seeds, each used in two raw orientations",
        "score_difference_neutral2_minus_greedyall": summary(list(score_by_seed.values())),
        "stock_margin_difference_neutral2_minus_greedyall": summary(list(stock_by_seed.values())),
        "per_seed": {str(seed): {
            "score_difference": score_by_seed[seed],
            "stock_margin_difference": stock_by_seed[seed]}
            for seed in sorted(by_seed)},
    }
    args.out.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n")
    print(json.dumps(output, sort_keys=True))


if __name__ == "__main__":
    main()
