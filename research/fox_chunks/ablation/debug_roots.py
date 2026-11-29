#!/usr/bin/env python3
"""Pre-evidence root diagnostic; runs one-frame cells and prints root hashes."""
from pathlib import Path
import argparse
import importlib.util

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("ablation_run", HERE / "run.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

ap = argparse.ArgumentParser()
ap.add_argument("--next", type=Path, required=True)
ap.add_argument("--chunk", type=Path, required=True)
ap.add_argument("--opponent", type=Path, required=True)
a = ap.parse_args()
for weight, decoder in [(w, d) for w in mod.WEIGHTS for d in mod.DECODERS]:
    path = a.next if weight == "next_control" else a.chunk
    row = mod.run_cell(path, a.opponent, weight, decoder, 42700, 31, 0, 1, 612400)
    print(weight, decoder, row["root_frame_sha256"], row["active_frames"], row["metrics"])
