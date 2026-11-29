"""Measure coverage and false alerts for a distance-only shine warning in replays."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from research.fox_contact.arena_exchanges.analyze import candidate_damage_events, parse_game


def measure(data, own, radii=(12, 18, 24, 32)):
    rival = 1 - own
    events = candidate_damage_events(data, rival)
    def shine(e):
        return e["attack_id"] == 21 and data["action"][e["at"], rival] in (360, 365)
    shines = np.array([e["at"] for e in events if shine(e)], dtype=int)
    first = {}
    for e in events:
        first.setdefault(int(data["stocks"][e["at"], own]), e)
    first_shines = [e["at"] for e in first.values() if shine(e)]
    gap = np.hypot(data["pos_x"][:, own] - data["pos_x"][:, rival],
                   data["pos_y"][:, own] - data["pos_y"][:, rival])
    alive = (data["action"] > 13).all(axis=1)
    rows = []
    for radius in radii:
        # Trigger only on a geometric crossing with living players on both frames.
        alerts = np.flatnonzero(alive[:-1] & alive[1:] &
                                (gap[:-1] > radius) & (gap[1:] <= radius)) + 1
        warned = []
        free_warned = []
        free_alerts = 0
        correct = 0
        first_leads = {}
        for alert in alerts:
            hits = shines[(shines > alert) & (shines <= alert + 8)]
            hits = [int(i) for i in hits if
                    np.array_equal(data["stocks"][alert], data["stocks"][i])]
            correct += bool(hits)
            warned.extend(hits)
            for hit in hits:
                if hit in first_shines:
                    first_leads.setdefault(hit, int(hit - alert))
            # WAIT through RUN_BRAKE cover grounded locomotion states 14..23.
            # This conservative subset omits aerial options and other escapes.
            if (14 <= int(data["action"][alert, own]) <= 23 and
                    not data["airborne"][alert, own] and data["hitlag_left"][alert, own] == 0):
                free_alerts += 1
                free_warned.extend(hits)
        rows.append({"radius": radius, "alerts": len(alerts), "alerts_before_shine": correct,
                     "all_shines": len(shines), "distinct_shines_warned": len(set(warned)),
                     "first_shines": len(first_shines),
                     "first_shines_warned": len(set(first_shines) & set(warned)),
                     "first_shine_lead_frames": list(first_leads.values()),
                     "ground_locomotion_alerts": free_alerts,
                     "first_shines_warned_during_ground_locomotion":
                         len(set(first_shines) & set(free_warned))})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifests", nargs="+", type=Path)
    parser.add_argument("--transfer", action="store_true",
                        help="Apply the fixed 18-unit rule to other Faynt games.")
    args = parser.parse_args()
    rows = []
    seen = set()
    with TemporaryDirectory() as tmp:
        p = Path(tmp) / "match.slp"
        for manifest in args.manifests:
            batch = json.loads(manifest.read_bytes())
            with ZipFile(manifest.parent / batch["archive"]["file"]) as z:
                for game in batch["games"]:
                    original = game["arm"] in ("duelist", "duelist_v1") and game["opponent"] == "faynt_arena"
                    faynt = "faynt" in game["opponent"].lower()
                    if (args.transfer and (original or not faynt)) or (not args.transfer and not original):
                        continue
                    key = (game["replay"]["sha256"], game["candidate_port"])
                    if key in seen:
                        continue
                    seen.add(key)
                    raw = z.read(game["replay"]["member"])
                    if sha256(raw).hexdigest() != game["replay"]["sha256"]:
                        raise ValueError(game["id"])
                    p.write_bytes(raw)
                    data, meta = parse_game(str(p))
                    own = list(meta["ports"]).index(game["candidate_port"] - 1)
                    row = {"game": game["id"], "thresholds": measure(data, own, (18,) if args.transfer else (12,18,24,32))}
                    if args.transfer:
                        row.update(opponent=game["opponent"], arm=game["arm"], replay_sha256=key[0])
                    rows.append(row)
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
