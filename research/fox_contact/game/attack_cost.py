"""Compare connected and missed normal-attack sequences across verified matches."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from research.fox_exchanges.analyze import ATTACK_MIN, ATTACK_MAX, extract_misses, parse_game


def fair_inputs(data, own):
    """Read controller inputs on fair entry, and damage only while fair is active."""
    rival = 1 - own
    fair = data["action"][:, own] == 66
    changes = np.diff(np.r_[False, fair, False].astype(int))
    damage = np.r_[0., np.diff(data["percent"][:, rival].astype(float))]
    same_life = np.r_[False, np.diff(data["stocks"][:, rival]) == 0]
    rows = []
    for start, end in zip(np.flatnonzero(changes == 1), np.flatnonzero(changes == -1)):
        previous = max(0, int(start) - 1)
        face = float(data["facing"][previous, own])
        hit = (damage[start:end] > 1e-4) & same_life[start:end]
        fair_hit = hit & (data["last_attack_landed"][start:end, own] == 14)
        rows.append({"frame": int(data["frame_id"][start]),
                     "pressed_a": bool(int(data["buttons_phys"][start, own]) & 256),
                     "facing_relative_stick_x": round(float(data["joy_x"][start, own]) * face, 3),
                     "cstick_x": round(float(data["cstick_x"][start, own]), 3),
                     "rival_x_in_front_before": round(float(data["pos_x"][previous, rival] -
                                                             data["pos_x"][previous, own]) * face, 2),
                     "rival_y_above_before": round(float(data["pos_y"][previous, rival] -
                                                         data["pos_y"][previous, own]), 2),
                     "damage_matching_fair_id": round(float(damage[start:end][fair_hit].sum()), 2)})
    return rows


def measure(data, own, stage):
    action = data["action"][:, own]
    attacking = (action >= ATTACK_MIN) & (action <= ATTACK_MAX) & (data["stocks"][:, own] > 0)
    starts = np.flatnonzero(attacking & ~np.r_[False, attacking[:-1]])
    total = Counter(int(action[i]) for i in starts)
    misses = extract_misses(data, stage, own)
    missed = Counter(r["action_state"] for r in misses)
    punished = Counter(r["action_state"] for r in misses if r["punished"])
    return [{"starting_action": a, "sequences": total[a], "missed": missed[a],
             "damage_received_within_60f_after_miss": punished[a]} for a in sorted(total)]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifests", nargs="+", type=Path)
    rows = []
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "game.slp"
        for manifest in p.parse_args().manifests:
            batch = json.loads(manifest.read_bytes())
            with ZipFile(manifest.parent / batch["archive"]["file"]) as archive:
                for game in batch["games"]:
                    raw = archive.read(game["replay"]["member"])
                    digest = hashlib.sha256(raw).hexdigest()
                    if digest != game["replay"]["sha256"]:
                        raise ValueError(game["id"])
                    path.write_bytes(raw)
                    data, meta = parse_game(str(path))
                    own = list(meta["ports"]).index(game["candidate_port"] - 1)
                    rows.append({"id": game["id"], "sha256": digest,
                                 "attacks": measure(data, own, game["stage"]),
                                 "fair_inputs": fair_inputs(data, own)})
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
