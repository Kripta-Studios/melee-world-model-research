#!/usr/bin/env python3
"""Verify the replay diagnostic and ensure no controller-label payload leaked."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    r = json.loads((a.root / "result.json").read_text())
    n = r["neutral2"]
    assert n["authorized_replays"] == 33 and n["unique_trajectories"] == 19
    w = n["winning_unique_trajectory"]
    assert w["games"] == w["wins"] == 15 and w["stocks_taken"] == 59
    assert w["opening_attribution"] == {"laser": 13, "melee": 248}
    assert w["conversion_opening_attribution"] == {"laser": 4, "melee": 55}
    assert w["conversion_opening_hitboxes"]["bair"] == 19
    assert w["conversion_opening_hitboxes"]["down_special"] == 15
    assert w["conversion_opening_hitboxes"]["usmash"] == 15
    assert w["final_hitboxes"]["usmash"] == 21 and w["final_hitboxes"]["bair"] == 20
    assert r["duelist"]["summary"]["stocks_taken"] == 0
    assert r["duelist"]["summary"]["opening_attacks"] == {"laser_projectile": 2}
    e = json.loads((a.root / "evaluation.json").read_text())
    assert e["decision"] == "NO-GO"
    assert e["cpu9"]["candidate_stocks_taken"] == 1
    assert e["faynt_arena"]["candidate_stocks_taken"] == 0
    assert e["faynt_arena"]["final_stocks"] == {"faynt_arena": 4, "candidate": 0}
    assert e["faynt_arena"]["counter_macro_decisions"] == {"shine": 0, "usmash": 0, "bair": 0}
    # The artifact may expose action-state/attack IDs for diagnosis, but never
    # physical controller labels suitable for imitation.
    forbidden = {"buttons", "buttons_phys", "joy_x", "joy_y", "cstick_x", "cstick_y",
                 "raw_x", "raw_y", "controller", "target_action"}
    def walk(x):
        if isinstance(x, dict):
            assert not (set(x) & forbidden)
            for value in x.values(): walk(value)
        elif isinstance(x, list):
            for value in x: walk(value)
    walk(r); walk(e)
    code = {name: sha(a.root / name) for name in
            ("analyze.py", "policy_v3_counter.py", "run_v3.py", "result.json",
             "evaluation.json")}
    out = {"schema": "fox_contact_arena_exchanges_verify.v1", "status": "PASS",
           "replays": 33, "unique_trajectories": 19, "winning_unique": 15,
           "diagnostic_only_no_controller_labels": True, "code_sha256": code}
    a.out.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    print(json.dumps(out, sort_keys=True))


if __name__ == "__main__":
    main()
