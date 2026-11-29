#!/usr/bin/env python3
"""Portable integrity and outcome verifier for the own-Fox E2 pilot."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

BASE = Path(__file__).resolve().parent
REPO = BASE.parents[2]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load(name: str):
    return json.loads((BASE / name).read_text(encoding="utf-8-sig"))


def close(a, b, atol=1e-12):
    return math.isclose(float(a), float(b), rel_tol=0.0, abs_tol=atol)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--skip-checkpoint", action="store_true",
                    help="allow artifact-only verification without the 4 MB checkpoint")
    args = ap.parse_args()
    result, prereg = load("result.json"), load("prereg.json")
    diag, diag_pre = load("diagnostic_result.json"), load("diagnostic_prereg.json")
    attest, game = load("runtime_attestation.json"), json.loads(
        (BASE.parent / "game" / "prereg.json").read_text(encoding="utf-8-sig"))

    expected = {
        "prereg.json": "42996d37498d6c62b39ab9fdfa38d4709ff0b500fa794439f00c0e26b5159bf8",
        "result.json": "36b1b89379d54f41ee1219396ca4406699f62489af6d6da3617c1df653a56546",
        "diagnostic_prereg.json": "3bb97ba3bed2b31ff47e1b9bc9a34cabea7200967745e8a2c3dcfe8b3bef8b82",
        "diagnostic_result.json": "21c44a49631c51d816f3680127eadcdec607024c555e2c720051817877cce66b",
        "executed_code/planner.py": "635d592d63b12a13b363849bc70ebe1cef00ac56a28cc40539ac16031418b27f",
        "executed_code/pilot.py": "7bec90b8cb7276176b114200074a17fe39eb39011df58c24d32b28d5de98ecd8",
        "planner.py": "befad44c68f9b92d7dd26a917bbf207d2ea2707c95fe8288501a2a0df10921a0",
        "pilot.py": "04e6c008c61ac106d581cfbb0a8e5ced36bf025b46f6700a1079a91edbeffbed",
    }
    for name, digest in expected.items():
        assert sha256(BASE / name) == digest, f"hash mismatch: {name}"

    # The result must point to the exact recovered source used on the Mac.
    assert result["code_sha256"] == {
        "planner.py": expected["executed_code/planner.py"],
        "pilot.py": expected["executed_code/pilot.py"],
    }
    snaps = attest["source_snapshots"]
    assert snaps["executed"]["planner_sha256"] == result["code_sha256"]["planner.py"]
    assert snaps["executed"]["pilot_sha256"] == result["code_sha256"]["pilot.py"]
    assert snaps["published_after_output_fixes"]["planner_sha256"] == expected["planner.py"]
    assert snaps["published_after_output_fixes"]["pilot_sha256"] == expected["pilot.py"]
    assert result["prereg_sha256"] == expected["prereg.json"]
    assert diag["prereg_sha256"] == expected["diagnostic_prereg.json"]
    assert attest["pilot"]["public_result_sha256"] == expected["result.json"]
    assert attest["posthoc_diagnostic"]["result_sha256"] == expected["diagnostic_result.json"]

    checkpoint = REPO / result["checkpoint"]["path"]
    assert result["checkpoint"]["sha256"] == prereg["policy"].get(
        "checkpoint_sha256", result["checkpoint"]["sha256"])
    assert result["checkpoint"]["sha256"] == diag["checkpoint_sha256"] == diag_pre["checkpoint_sha256"]
    if not args.skip_checkpoint:
        assert checkpoint.is_file(), f"missing checkpoint: {checkpoint}"
        assert sha256(checkpoint) == result["checkpoint"]["sha256"]

    # Evaluation and diagnostic seeds are disjoint from the separately frozen
    # Dolphin game seeds, including opponent seeds.
    pilot_seeds = set(prereg["simulator"]["paired_seeds"])
    assert len(pilot_seeds) == 4
    diagnostic_seed = {diag_pre["seed"]}
    game_seeds = {c[k] for c in game["cells"] for k in ("candidate_seed", "opponent_seed")
                  if c.get(k) is not None}
    assert pilot_seeds.isdisjoint(diagnostic_seed | game_seeds)
    assert diagnostic_seed.isdisjoint(game_seeds)

    # Recompute every paired outcome from arm metrics and cross-check the
    # pair table and aggregate summary rather than trusting reported totals.
    runs = result["runs"]
    assert len(runs) == 8
    by_key = {(r["seed"], r["arm"]): r for r in runs}
    assert set(by_key) == {(s, arm) for s in pilot_seeds for arm in prereg["arms"]}
    pair_rows = {p["seed"]: p for p in result["pairs"]}
    deltas = []
    for seed in sorted(pilot_seeds):
        greedy = by_key[seed, "greedy_no_search"]["metrics"]["proxy_reward"]
        search = by_key[seed, "e2_search"]["metrics"]["proxy_reward"]
        delta = float(search) - float(greedy)
        assert close(pair_rows[seed]["search_minus_greedy_proxy_reward"], delta)
        deltas.append(delta)
    summary = result["summary"]
    assert summary["n_pairs"] == 4
    assert close(summary["mean_search_minus_greedy_proxy_reward"], sum(deltas) / 4)
    assert close(summary["median_search_minus_greedy_proxy_reward"], 0.0)
    assert summary["search_better_pairs"] == sum(x > 0 for x in deltas)
    assert summary["search_equal_pairs"] == sum(x == 0 for x in deltas)
    search_runs = [r for r in runs if r["arm"] == "e2_search"]
    assert sum(r["search"]["decisions"] for r in search_runs) == 7200
    assert sum(r["search"]["changes"] for r in search_runs) == 0

    counts = diag["counts"]
    assert counts["decisions"] == counts["all_proxy_tied"] == 600
    assert counts["all_raw_actions_identical"] == 0
    assert counts["tactical_prefers_alternative"] == 0
    assert diag["proxy_range"]["max"] == 0.0

    # Public artifacts contain no absolute home path or non-standard NaN.
    public_text = "\n".join((BASE / n).read_text(encoding="utf-8-sig")
                            for n in ("result.json", "diagnostic_result.json"))
    assert "/Users/" not in public_text and "alvaroschwiedop" not in public_text.lower()
    assert "NaN" not in public_text
    print(json.dumps({
        "status": "PASS", "cwd_independent_base": str(BASE),
        "pilot_pairs": 4, "pilot_changes": 0, "diagnostic_proxy_ties": 600,
        "checkpoint_verified": not args.skip_checkpoint,
    }, sort_keys=True))


if __name__ == "__main__":
    main()
