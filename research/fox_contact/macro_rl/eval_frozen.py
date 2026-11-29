#!/usr/bin/env python3
"""Evaluate one already-selected macro scheduler without updating it."""
import argparse, json
from pathlib import Path
import numpy as np

from research.fox_contact.macro_rl.macro_policy import MacroParams
from research.fox_contact.macro_rl.train_mac import evaluate, install_macro_brain


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--selected", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True); ap.add_argument("--opponent", required=True)
    ap.add_argument("--seed", type=int, required=True); ap.add_argument("--episodes", type=int, default=4)
    a = ap.parse_args()
    selected = json.loads(a.selected.read_text()); learned = selected["learned"]
    populations = {}; farm = install_macro_brain(populations)
    result = evaluate(farm, populations, "transfer", [None, learned],
                      a.opponent, a.seed, a.episodes, ["BATTLEFIELD", "FINAL_DESTINATION"])
    result["schema"] = "fox_contact_macro_transfer.v1"
    result["arms"] = ["frozen_duelist_script", "arena_cem_learned"]
    a.out.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(json.dumps({"opponent": a.opponent, "metrics": result["metrics"]}, sort_keys=True))


if __name__ == "__main__": main()
