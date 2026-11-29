#!/usr/bin/env python3
"""Measure 200 simulator/Faynt steps before selecting the local backend."""
import argparse, json, os, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
for p in (ROOT, ROOT / "ops" / "mac"):
    if str(p) not in sys.path: sys.path.insert(0, str(p))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--backend", choices=("cpu", "cuda"), required=True)
    a = ap.parse_args()
    if a.backend == "cpu":
        os.environ["FARM_FAYNT_DEVICE"] = "cpu"; os.environ.setdefault("FARM_FAYNT_THREADS", "8")
        import faynt_backend_override  # noqa: F401
    from research.fox_contact.macro_rl.train_mac import install_macro_brain, evaluate
    from research.fox_contact.macro_rl.macro_policy import MacroParams
    populations = {}; farm = install_macro_brain(populations); farm.TIMER = 200
    t = time.perf_counter()
    out = evaluate(farm, populations, "bench", [MacroParams().vector()], "10M-Base", 771000, 1,
                   ["BATTLEFIELD"])
    if a.backend == "cuda":
        import torch; torch.cuda.synchronize()
    print(json.dumps({"backend": a.backend, "wall_seconds": time.perf_counter() - t,
                      "simulated_frames": out["simulated_frames"]}, sort_keys=True))


if __name__ == "__main__": main()
