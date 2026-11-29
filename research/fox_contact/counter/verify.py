#!/usr/bin/env python3
"""Verify identity, balance and the deliberately negative promotion verdict."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path


OWN = "d9d54a8701d5a7300ac9aad679e2b8a7e2f2fea23da208abdf40d87509629a88"
FAYNT = "d3a841e6f18eb86ed86d1e94ad0ffc8decebf8dfbb26cc5e670c0fd68a5409b2"


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--own", type=Path, required=True)
    p.add_argument("--faynt", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    search = json.loads((a.root / "result.json").read_text())
    long = json.loads((a.root / "full_eval.json").read_text())
    policy = json.loads((a.root / "policy.json").read_text())
    assert sha(a.own) == OWN == policy["identity"]["candidate_checkpoint_sha256"]
    assert sha(a.faynt) == FAYNT == policy["identity"]["rival_model_sha256"]
    assert search["identity"]["candidate_sha256"] == OWN
    games = long["run"]["games"]
    assert len(games) == 16
    assert Counter((g["seed"], g["candidate_side"], g["baseline"]) for g in games) == Counter(
        (seed, side, baseline) for seed in range(59261100, 59261104)
        for side in (0, 1) for baseline in (False, True))
    candidate = [g for g in games if not g["baseline"]]
    control = [g for g in games if g["baseline"]]
    # The opponent never lost a stock. With stocks unchanged, positive terminal
    # percent is a conservative exact contact witness (percent cannot reset).
    assert all(g["terminal"]["stocks"][1] == 4 for g in games)
    candidate_contact = sum(g["terminal"]["percents"][1] > 0 for g in candidate)
    control_contact = sum(g["terminal"]["percents"][1] > 0 for g in control)
    assert candidate_contact == 5 and control_contact == 1
    assert long["candidate_wins"] == long["control_wins"] == 0
    assert long["candidate_mean_stock_margin"] == -2.0
    assert long["control_mean_stock_margin"] == -3.375
    code = {name: sha(a.root / name) for name in
            ("experiment.py", "evaluate_full.py", "arena_policy.py", "policy.json")}
    result = {"schema": "fox_contact_counter_verification.v1", "status": "PASS",
              "promotion": "NO-GO", "reason": "0/8 wins and 0 opponent stocks taken",
              "identity": {"own_checkpoint_sha256": OWN, "faynt_rival_sha256": FAYNT},
              "long_eval": {"candidate_games": 8, "control_games": 8,
                            "candidate_wins": 0, "control_wins": 0,
                            "candidate_contact_games": candidate_contact,
                            "control_contact_games": control_contact,
                            "candidate_mean_stock_margin": -2.0,
                            "control_mean_stock_margin": -3.375},
              "code_sha256": code}
    a.out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
