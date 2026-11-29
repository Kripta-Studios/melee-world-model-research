"""Compare first-stock outcomes, pairing both ports within each held-out seed."""

import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import mean


MODES = ("initial_policy", "final_policy", "uniform", "guided")


def compare(receipt):
    if receipt["schema"] != "fox_contact_expert_iteration_isolated.v1":
        raise ValueError("Expected the candidate-only search experiment")
    final = receipt["seeds"]["untouched_final"]
    earlier = {s for field in ("development_by_cycle", "diagnostic_by_cycle")
               for cycle in receipt["seeds"][field] for s in cycle}
    if not final or len(set(final)) != len(final) or earlier.intersection(final):
        raise ValueError("Final seeds must be unique and held out")
    expected = {(seed, side, mode) for seed in final for side in (0, 1) for mode in MODES}
    outcomes = {}
    stages = {}
    steps = Counter()
    per_call = receipt["budget"]["native_steps_per_candidate_search"]
    for row in receipt["final_evaluation"]:
        seed, side, mode = key = row["seed"], row["candidate_side"], row["mode"]
        if key not in expected or key in outcomes:
            raise ValueError(f"Unexpected or duplicate cell {key}")
        if stages.setdefault(seed, row["stage"]) != row["stage"]:
            raise ValueError(f"Stage changes across arms for {seed}")
        stocks = row["stocks"]
        diff = stocks[side] - stocks[1-side]
        if row["terminal"] == "stock":
            outcome = "won" if diff > 0 else "lost" if diff < 0 else "simultaneous"
        elif row["terminal"] in ("game", "horizon") and stocks == [4, 4]:
            outcome = "truncated"
        else:
            raise ValueError(f"Unexpected terminal stocks for {key}")
        outcomes[key] = outcome
        frame_budget = row["decisions"] * per_call if mode in ("uniform", "guided") else 0
        if row["native_steps"] != frame_budget:
            raise ValueError(f"Search budget disagrees with decision count for {key}")
        steps[mode] += row["native_steps"]
    if outcomes.keys() != expected:
        raise ValueError("Incomplete final evaluation")
    net = {"won": 1, "lost": -1, "simultaneous": 0, "truncated": 0}
    comparisons = []
    for treatment, control in (("guided", "uniform"), ("final_policy", "initial_policy")):
        differences = []
        for seed in final:
            differences.append(mean(net[outcomes[seed, side, treatment]]
                                    - net[outcomes[seed, side, control]] for side in (0, 1)))
        comparisons.append({"treatment": treatment, "control": control,
                            "mean_first_stock_margin_difference": mean(differences),
                            "improved_seeds": sum(d > 0 for d in differences),
                            "tied_seeds": differences.count(0),
                            "worse_seeds": sum(d < 0 for d in differences)})
    return {"seeds": len(final), "arms": {
        mode: {"outcomes": dict(Counter(v for k, v in outcomes.items() if k[2] == mode)),
               "search_frames": steps[mode]} for mode in MODES}, "paired": comparisons}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    print(json.dumps(compare(json.loads(parser.parse_args().receipt.read_bytes())), indent=2))
