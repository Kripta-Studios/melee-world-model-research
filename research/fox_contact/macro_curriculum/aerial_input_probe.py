"""Branch from an airborne Fox and compare A with and without directional drift."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "expert_iteration"))
from trace_v3_native import active, snap, step


def probe(SelfPlay, fox, seed, stage, side):
    env = SelfPlay(1, lambda rng, i: (stage, fox, fox), seed=seed, max_frame=1000, ring=256)
    raw = env.env
    pair = np.zeros(2, dtype=raw.raw_action_view.dtype["players"].base)
    try:
        active(raw, pair)
        for i in range(30):
            pair[side]["buttons"] = 0x0400 if i == 0 else 0
            step(raw, pair)
            if int(raw.current_frame[0]["slots"][side]["action_id"]) in (25, 26):
                break
        else:
            raise ValueError("Natural jump root not reached")
        base = snap(raw.current_frame[0]["slots"][side])
        workspace = raw.checkpoint(0)
        branches = {}
        for label, horizontal in (("neutral", 0), ("forward", 80), ("backward", -80)):
            raw.rollback(0, workspace)
            raw.observe()
            if snap(raw.current_frame[0]["slots"][side]) != base:
                raise ValueError("Root mismatch")
            pair[:] = 0
            pair[side]["buttons"] = 0x0100
            pair[side]["main_x"] = horizontal if base["facing"] else -horizontal
            step(raw, pair)
            branches[label] = int(raw.current_frame[0]["slots"][side]["action_id"])
        return {"seed": seed, "stage": stage, "side": side, "root": base, "actions": branches}
    finally:
        env.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", required=True, type=Path)
    sys.path.insert(0, str(ap.parse_args().source))
    from meleebot.rl.env import SelfPlay
    from meleebot.schema import CHARACTERS
    print(json.dumps([probe(SelfPlay, CHARACTERS.index("FOX"), 113400 + 2 * j + side, stage, side)
                      for j, stage in enumerate((31, 32)) for side in (0, 1)], indent=2))
