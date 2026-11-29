"""Check how long two Dolphin games share observed inputs and fighter states."""

import argparse
import json
from pathlib import Path

import numpy as np
from closeouts import parse_game


GROUPS = {
    "inputs": ("buttons_phys", "raw_x", "raw_y", "raw_cx", "raw_cy",
               "trig_l_phys", "trig_r_phys"),
    "fighters": ("action", "action_frame", "stocks", "percent", "pos_x",
                 "pos_y", "facing", "jumps_left", "shield"),
    "rng": ("rng_seed",),
}


def compare(a, b):
    ids = [game["frame_id"][game["frame_id"] >= 0] for game in (a, b)]
    count = min(map(len, ids))
    if not count or any(not np.array_equal(frames[:count], np.arange(count)) for frames in ids):
        raise ValueError("Expected consecutive frames from zero in both replays")
    starts = [int(np.searchsorted(game["frame_id"], 0)) for game in (a, b)]
    out = {"common_frames_examined": count}
    for name, keys in GROUPS.items():
        differences = {}
        for key in keys:
            x, y = [game[key][i:i + count] for game, i in zip((a, b), starts)]
            mismatch = np.flatnonzero(np.any((x != y).reshape(count, -1), axis=1))
            if len(mismatch):
                differences[key] = int(mismatch[0])
        first = min(differences.values(), default=None)
        out[name] = {"first_difference_frame": first,
                     "fields": [k for k, frame in differences.items() if frame == first]}
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replays", nargs=2, type=Path)
    games = [parse_game(str(path)) for path in parser.parse_args().replays]
    for key in ("ports", "stage"):
        if not np.array_equal(games[0][1][key], games[1][1][key]):
            raise ValueError(f"Replays differ in {key}")
    print(json.dumps(compare(games[0][0], games[1][0]), indent=2))
