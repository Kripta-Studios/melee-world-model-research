"""Strict paired analysis for the 12-seed risk1 order-cross pilot."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from statistics import mean


SEEDS = set(range(15200, 15212))
SPECS = {
    "risk_a": ("faynt:10M-Arena,tactical=risk1,temperature=1.0/FOX",
               "faynt:10M-Arena,temperature=1.00/FOX"),
    "risk_b": ("faynt:10M-Arena,temperature=1.0/FOX",
               "faynt:10M-Arena,tactical=risk1,temperature=1.00/FOX"),
    "vanilla": ("faynt:10M-Arena,temperature=1.0/FOX",
                "faynt:10M-Arena,temperature=1.00/FOX"),
}


def _load(root: Path, arm: str):
    path = root / arm / "results.jsonl"
    raw = path.read_bytes()
    rows = [json.loads(line) for line in raw.splitlines()]
    if len(rows) != 12 or {r.get("seed") for r in rows} != SEEDS:
        raise ValueError(f"{arm}: rows/seeds do not equal frozen 15200..15211")
    if any((r.get("a"), r.get("b")) != SPECS[arm] for r in rows):
        raise ValueError(f"{arm}: specs/order changed")
    if any(r.get("score") not in (0, 0.5, 1) or not r.get("sim") or not r.get("ucf") for r in rows):
        raise ValueError(f"{arm}: invalid score/simulator/UCF contract")
    by_seed = {r["seed"]: r for r in rows}
    cells = Counter((r["stage"], r["a_port"]) for r in rows)
    expected = Counter({(s, p): 3 for s in ("BATTLEFIELD", "FINAL_DESTINATION") for p in (1, 2)})
    if cells != expected:
        raise ValueError(f"{arm}: unbalanced stage/port cells: {cells}")
    return by_seed, cells, hashlib.sha256(raw).hexdigest()


def _paired(values):
    return {"n": len(values), "mean": mean(values), "values_by_seed": {
        str(seed): value for seed, value in zip(sorted(SEEDS), values)}}


def analyze(root: Path):
    loaded = {arm: _load(root, arm) for arm in SPECS}
    rows = {arm: item[0] for arm, item in loaded.items()}
    for seed in sorted(SEEDS):
        layout = {(rows[arm][seed]["stage"], rows[arm][seed]["a_port"]) for arm in SPECS}
        if len(layout) != 1:
            raise ValueError(f"seed {seed}: stage/port layout differs across arms")

    risk_a_delta = [rows["risk_a"][s]["score"] - rows["vanilla"][s]["score"] for s in sorted(SEEDS)]
    # B's score is 1-raw_A_score in both rows, preserving the same slot and port.
    risk_b_delta = [(1 - rows["risk_b"][s]["score"]) - (1 - rows["vanilla"][s]["score"])
                    for s in sorted(SEEDS)]
    crossed_candidate = ([rows["risk_a"][s]["score"] for s in sorted(SEEDS)] +
                         [1 - rows["risk_b"][s]["score"] for s in sorted(SEEDS)])
    cell_counts = {arm: {f"{s}|{p}": n for (s, p), n in sorted(item[1].items())}
                   for arm, item in loaded.items()}
    return {
        "schema": "fox_risk1_order_cross_pilot.v1",
        "design": {"seeds": "15200-15211", "conditions": list(SPECS), "games": 36,
                   "paired_unit": "same seed, stage, raw slot and port"},
        "validation": {"valid": True, "cell_counts": cell_counts,
                       "raw_sha256": {arm: item[2] for arm, item in loaded.items()}},
        "arms": {arm: {"raw_a_score": mean(r["score"] for r in by_seed.values()),
                       "timeouts": sum(bool(r["timeout"]) for r in by_seed.values()),
                       "mean_raw_a_stock_margin": mean(r["stocks_a"] - r["stocks_b"]
                                                        for r in by_seed.values())}
                 for arm, by_seed in rows.items()},
        "paired": {
            "risk_a_minus_same_slot_vanilla": _paired(risk_a_delta),
            "risk_b_minus_same_slot_vanilla": _paired(risk_b_delta),
            "crossed_risk_candidate_score": {"n": 24, "mean": mean(crossed_candidate)},
            "vanilla_raw_a_order_control": {"n": 12,
                                             "mean_score_minus_half": mean(
                                                 rows["vanilla"][s]["score"] - 0.5 for s in sorted(SEEDS))},
        },
        "interpretation_guard": (
            "Raw A/B reversal changes candidate seat and port. Causal intervention contrasts therefore use "
            "risk_a vs vanilla raw A and risk_b vs vanilla raw B at identical seed/stage/port; the crossed "
            "candidate score is descriptive only."),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = analyze(args.root)
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
