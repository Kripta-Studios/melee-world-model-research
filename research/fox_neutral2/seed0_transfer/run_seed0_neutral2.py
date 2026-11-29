"""Private runner: policy RNG seed 0, game RNG remains the CLI --seed."""
from __future__ import annotations

import os
import sys
from pathlib import Path

RUNTIME = Path(os.environ["SEED0_NEUTRAL2_RUNTIME"])
sys.path.insert(0, str(RUNTIME))

from faynt_neutral2_override import install  # noqa: E402

install()

from farm import run  # noqa: E402

_original_brain = run.brain


def _seed0_brain(kind, spec, seats, seed, check, graph):
    if seed != int(os.environ["SEED0_EXPECTED_GAME_SEED"]):
        raise RuntimeError(f"unexpected incoming farm brain seed {seed}")
    return _original_brain(kind, spec, seats, 0, check, graph)


run.brain = _seed0_brain
run.main()
