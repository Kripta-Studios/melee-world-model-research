#!/usr/bin/env python3
"""Verify frozen-v1 versus learned macro results without simulator dependencies."""
import hashlib, json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    train = json.loads((HERE / "training_result.json").read_text())
    params = json.loads((HERE / "learned_params.json").read_text())["params"]
    assert train["schema"] == "fox_contact_macro_cem.v1"
    assert train["config"]["population"] == 6 and train["config"]["generations"] == 2
    assert train["config"]["episodes_per_member"] == 2
    names = ("punish_gap", "kill_percent", "entry_min", "entry_max", "laser_gap", "shield_gap", "approach_frames")
    assert all(abs(float(params[n]) - float(v)) < 1e-9 for n, v in zip(names[:-1], train["learned"][:-1]))
    assert int(params["approach_frames"]) == round(train["learned"][-1])
    out = {}
    for opponent in ("arena", "base"):
        x = json.loads((HERE / f"final_{opponent}.json").read_text())
        assert x["arms"] == ["frozen_duelist_script", "arena_cem_learned"]
        assert len(x["games"]) == 8 and len(x["metrics"]) == 2
        frozen, learned = x["metrics"]
        assert frozen["stocks_taken"] > learned["stocks_taken"]
        assert frozen["damage_dealt"] > learned["damage_dealt"]
        out[opponent] = {"frozen": frozen, "learned": learned}
    duel = HERE.parent / "duelist" / "policy.py"
    assert sha(duel) == "125c7e7e53f3cf626fe67c71c8bf5d8245b14c577cb839b664b85352d19290d9"
    print(json.dumps({"status": "PASS", "verdict": "NO_GO", "comparisons": out}, sort_keys=True))


if __name__ == "__main__": main()
