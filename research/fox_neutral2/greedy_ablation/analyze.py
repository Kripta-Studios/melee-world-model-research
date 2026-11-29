"""Paired analysis of neutral2 versus always-greedy, each against frozen Faynt."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import statistics


CONTROL = "faynt:10M-Arena/FOX"
CANDIDATES = {
    "neutral2": "faynt:10M-Arena,neutral2=1/FOX",
    "greedyall": "faynt:10M-Arena,greedyall=1/FOX",
}
T975_DF15 = 2.131449545559323


def stats(rows):
    return {
        "games": len(rows),
        "wins": sum(row["score"] == 1 for row in rows),
        "losses": sum(row["score"] == 0 for row in rows),
        "draws": sum(row["score"] == 0.5 for row in rows),
        "score": statistics.mean(row["score"] for row in rows),
        "stock_margin": statistics.mean(row["stock_margin"] for row in rows),
        "timeouts": sum(bool(row["timeout"]) for row in rows),
    }


def paired_summary(values):
    mean = statistics.mean(values)
    sd = statistics.stdev(values)
    se = sd / math.sqrt(len(values))
    return {
        "pairs": len(values), "mean": mean, "sd": sd, "se": se,
        "t_0.975_df15": T975_DF15,
        "ci95_two_sided": [mean - T975_DF15 * se, mean + T975_DF15 * se],
    }


def load_batch(path, arm, orientation):
    blob = path.read_bytes()
    raw = [json.loads(line) for line in blob.splitlines()]
    if len(raw) != 8 or {row["seed"] for row in raw} != set(range(16800, 16808)):
        raise ValueError(f"{path}: wrong rows or seeds")
    expected = ((CANDIDATES[arm], CONTROL) if orientation == "a"
                else (CONTROL, CANDIDATES[arm]))
    normalized = []
    for row in raw:
        if (row["a"], row["b"]) != expected:
            raise ValueError(f"{path}: policy mismatch")
        if (row["a_char"], row["b_char"]) != ("FOX", "FOX"):
            raise ValueError(f"{path}: character mismatch")
        if row["stage"] not in ("BATTLEFIELD", "FINAL_DESTINATION"):
            raise ValueError(f"{path}: stage mismatch")
        if row["a_port"] not in (1, 2) or not row["sim"] or not row["ucf"]:
            raise ValueError(f"{path}: runtime invariant failed")
        if orientation == "a":
            score, candidate_stocks, control_stocks = (
                row["score"], row["stocks_a"], row["stocks_b"])
            candidate_port = row["a_port"]
        else:
            score, candidate_stocks, control_stocks = (
                1 - row["score"], row["stocks_b"], row["stocks_a"])
            candidate_port = 3 - row["a_port"]
        normalized.append({
            "arm": arm, "orientation": orientation, "seed": row["seed"],
            "stage": row["stage"], "candidate_port": candidate_port,
            "score": score, "candidate_stocks": candidate_stocks,
            "control_stocks": control_stocks,
            "stock_margin": candidate_stocks - control_stocks,
            "timeout": bool(row["timeout"]), "frames": row["frames"],
        })
    return normalized, hashlib.sha256(blob).hexdigest()


def combine_metrics(paths, expected_mode):
    payloads = [json.loads(path.read_text()) for path in paths]
    if any(item["schema"] != "faynt_greedy_ablation_metrics.v1"
           or item["mode"] != expected_mode for item in payloads):
        raise ValueError(f"wrong metrics mode for {expected_mode}")
    frames = sum(item["frames"] for item in payloads)
    selected = sum(item["selected"] for item in payloads)
    reasons = Counter()
    for item in payloads:
        reasons.update(item["reasons"])
    return {
        "frames": frames, "selected": selected,
        "selection_rate": selected / frames,
        "reasons": dict(sorted(reasons.items())),
        "sha256": [hashlib.sha256(path.read_bytes()).hexdigest() for path in paths],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    rows = []
    hashes = {}
    for arm in ("neutral2", "greedyall"):
        for orientation in ("a", "b"):
            path = args.root / f"{arm}_{orientation}" / "results.jsonl"
            batch, hashes[f"{arm}_{orientation}"] = load_batch(path, arm, orientation)
            rows.extend(batch)

    for arm in CANDIDATES:
        arm_rows = [row for row in rows if row["arm"] == arm]
        cells = Counter((row["stage"], row["candidate_port"]) for row in arm_rows)
        expected = Counter({(stage, port): 4 for stage in
                            ("BATTLEFIELD", "FINAL_DESTINATION") for port in (1, 2)})
        if cells != expected:
            raise ValueError(f"{arm}: unbalanced cells {cells}")

    by_key = {}
    for row in rows:
        by_key.setdefault((row["orientation"], row["seed"]), {})[row["arm"]] = row
    if len(by_key) != 16 or any(set(pair) != set(CANDIDATES) for pair in by_key.values()):
        raise ValueError("paired arm invariant failed")
    for key, pair in by_key.items():
        left, right = pair["neutral2"], pair["greedyall"]
        if (left["stage"], left["candidate_port"]) != (right["stage"], right["candidate_port"]):
            raise ValueError(f"{key}: paired cell mismatch")

    score_diffs = [pair["neutral2"]["score"] - pair["greedyall"]["score"]
                   for pair in by_key.values()]
    stock_diffs = [pair["neutral2"]["stock_margin"] - pair["greedyall"]["stock_margin"]
                   for pair in by_key.values()]
    output = {
        "schema": "fox_neutral2_greedy_ablation.v1",
        "scope": "paired simulator exploration; not Elo or policy selection",
        "input_sha256": hashes,
        "arms": {arm: stats([row for row in rows if row["arm"] == arm])
                 for arm in CANDIDATES},
        "by_stage_port": {arm: {
            f"{stage}/P{port}": stats([row for row in rows if row["arm"] == arm
                                      and row["stage"] == stage
                                      and row["candidate_port"] == port])
            for stage in ("BATTLEFIELD", "FINAL_DESTINATION") for port in (1, 2)}
            for arm in CANDIDATES},
        "paired": {
            "estimand": "neutral2 minus greedyall on the same seed, raw orientation, stage and candidate port",
            "score_difference": paired_summary(score_diffs),
            "stock_margin_difference": paired_summary(stock_diffs),
            "outcome_pairs": {
                "neutral2_higher": sum(value > 0 for value in score_diffs),
                "equal": sum(value == 0 for value in score_diffs),
                "greedyall_higher": sum(value < 0 for value in score_diffs),
            },
        },
        "selector_metrics": {
            arm: combine_metrics(
                [args.root / f"{arm}_{orientation}" / "selector_metrics.json"
                 for orientation in ("a", "b")], arm)
            for arm in CANDIDATES
        },
        "normalized": sorted(rows, key=lambda row: (row["arm"], row["orientation"], row["seed"])),
    }
    args.out.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"arms": output["arms"], "paired": output["paired"]}, sort_keys=True))


if __name__ == "__main__":
    main()
