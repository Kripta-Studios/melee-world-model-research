"""Identify the first received hit on each candidate life in a verified replay."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from research.fox_contact.arena_exchanges.analyze import attack_label, candidate_damage_events, parse_game


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    manifest = parser.parse_args().manifest
    batch = json.loads(manifest.read_bytes())
    rows = []
    with TemporaryDirectory() as tmp, ZipFile(manifest.parent / batch["archive"]["file"]) as archive:
        path = Path(tmp) / "match.slp"
        for g in batch["games"]:
            raw = archive.read(g["replay"]["member"])
            if sha256(raw).hexdigest() != g["replay"]["sha256"]:
                raise ValueError(g["id"])
            path.write_bytes(raw)
            data, meta = parse_game(str(path))
            own = list(meta["ports"]).index(g["candidate_port"] - 1)
            lives = {}
            for event in candidate_damage_events(data, 1 - own):
                at = event["at"]
                stock = int(data["stocks"][at, own])
                if stock in lives:
                    continue
                before = max(0, at - 1)
                lives[stock] = {"frame": event["frame"], "distance": round(event["distance"], 2),
                                "attack": attack_label(event["attack_id"], event["projectile"]),
                                "rival_action_at_hit": int(data["action"][at, 1-own]),
                                "own_action_before": int(data["action"][before, own]),
                                "rival_action_before": int(data["action"][before, 1-own]),
                                "own_position_before": [round(float(data[k][before, own]), 2)
                                                        for k in ("pos_x", "pos_y")]}
            rows.append({"game": g["id"], "first_damage_received_by_stock": lives})
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
