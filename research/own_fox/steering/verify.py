#!/usr/bin/env python3
"""Portable integrity and paired-outcome verifier for the steering block."""
from __future__ import annotations
import hashlib, json, math
from pathlib import Path
import numpy as np

BASE = Path(__file__).resolve().parent
REPO = BASE.parents[2]


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()


def main():
    pre = json.loads((BASE / "prereg.json").read_text())
    out = json.loads((BASE / "result.json").read_text())
    expected = {"prereg.json": "8322379fdeaedab2e669a5b151981cac4e2ce405104d9d5eef816a9eee716033",
                "run.py": "e57d34e56569fe89f3f215ae42f1069af276f03d36d9af1fd63dbb3b61e7bfc3",
                "result.json": "06b58ffb3833c1fdacfa3fe3d5e51842d09c1b8d66e766bbd2eaec3e12ee18e8"}
    for name, digest in expected.items(): assert sha256(BASE / name) == digest, name
    assert out["prereg_sha256"] == expected["prereg.json"]
    assert out["code_sha256"] == expected["run.py"]
    checkpoint = REPO / pre["checkpoint"]["path"]
    assert sha256(checkpoint) == out["checkpoint"]["sha256"] == pre["checkpoint"]["sha256"]
    seeds, sides, arms = set(pre["pairing"]["seeds"]), set(pre["pairing"]["candidate_sides"]), set(pre["arms"])
    runs = out["runs"]
    assert len(runs) == 64
    by = {(r["seed"], r["candidate_side"], r["arm"]): r for r in runs}
    assert set(by) == {(s, p, a) for s in seeds for p in sides for a in arms}
    pairs = {(p["seed"], p["candidate_side"]): p for p in out["pairs"]}
    assert len(pairs) == 32
    stock, damage = [], []
    for seed in seeds:
        for side in sides:
            control, steered = by[seed, side, "control"], by[seed, side, "steered"]
            assert control["sampling"] == steered["sampling"]  # exact CRN coupling by role
            p = pairs[seed, side]
            ds = steered["outcome"]["stock_margin"] - control["outcome"]["stock_margin"]
            dd = steered["outcome"]["damage_margin"] - control["outcome"]["damage_margin"]
            assert p["steered_minus_control_stock_margin"] == ds
            assert math.isclose(p["steered_minus_control_damage_margin"], dd, abs_tol=1e-12)
            stock.append(ds); damage.append(dd)
            for r in (control, steered):
                assert 0 < r["active_frames"] <= pre["simulator"]["max_frame"]
                assert 0 <= r["outcome"]["score"] <= 1
                for k in ("controller_transition_rate", "nonneutral_rate", "attack_input_rate", "action_state_change_rate"):
                    assert 0 <= r["activity"][k] <= 1
    summary = out["summary"]
    assert math.isclose(summary["mean_paired_stock_delta"], float(np.mean(stock)), abs_tol=1e-12)
    assert math.isclose(summary["mean_paired_damage_delta"], float(np.mean(damage)), abs_tol=1e-12)
    assert summary["steering_better_stock_cells"] == sum(x > 0 for x in stock) == 11
    assert summary["steering_equal_stock_cells"] == sum(x == 0 for x in stock) == 4
    assert sum(x < 0 for x in stock) == 17
    assert len({r["trajectory_sha256"] for r in runs}) == 64
    # Steering seeds are independent of the earlier search and Dolphin blocks.
    game = json.loads((BASE.parent / "game" / "prereg.json").read_text())
    search = json.loads((BASE.parent / "search" / "prereg.json").read_text())
    old = set(search["simulator"]["paired_seeds"])
    old |= {c[k] for c in game["cells"] for k in ("candidate_seed", "opponent_seed") if c.get(k) is not None}
    assert seeds.isdisjoint(old)
    text = (BASE / "result.json").read_text()
    assert "/Users/" not in text and "alvaroschwiedop" not in text.lower() and "NaN" not in text
    print(json.dumps({"status": "PASS", "runs": 64, "pairs": 32,
                      "stock_better_equal_worse": [11, 4, 17],
                      "mean_stock_delta": float(np.mean(stock)),
                      "mean_damage_delta": float(np.mean(damage))}, sort_keys=True))


if __name__ == "__main__": main()
