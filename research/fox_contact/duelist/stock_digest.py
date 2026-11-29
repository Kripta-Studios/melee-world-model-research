"""Extract stock-loss context from a closed Slippi replay."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from melee_llm.runner import replay_states
from melee_llm.state import DEAD

DEAD_NAMES = {x.name for x in DEAD}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--replay", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    prev = {}
    life = {}
    losses = []
    for gs in replay_states(a.replay):
        if gs.frame < 0:
            continue
        for port, p in gs.players.items():
            cur = (int(p.stock), float(p.percent))
            if port not in life:
                life[port] = {"max_percent": cur[1], "last_damage_frame": None}
            if port in prev:
                old_stock, old_percent, old_action, old_x, old_y, old_off = prev[port]
                if cur[0] == old_stock and cur[1] > old_percent + .25:
                    life[port]["last_damage_frame"] = int(gs.frame)
                if p.action not in DEAD:
                    life[port]["max_percent"] = max(life[port]["max_percent"], cur[1])
                if old_action not in DEAD_NAMES:
                    life[port]["max_percent"] = max(life[port]["max_percent"], old_percent)
                if cur[0] < old_stock:
                    max_pct = round(float(life[port]["max_percent"]), 3)
                    last_hit = life[port]["last_damage_frame"]
                    losses.append({
                        "port": int(port), "frame": int(gs.frame),
                        "stock_before": old_stock, "stock_after": cur[0],
                        "percent_before": round(old_percent, 3),
                        "max_percent_life": max_pct,
                        "old_action": old_action, "old_x": round(old_x, 3),
                        "old_y": round(old_y, 3), "old_off_stage": old_off,
                        "last_damage_frame": last_hit,
                        "frames_since_damage": None if last_hit is None else int(gs.frame) - last_hit,
                        "classification": "fall_without_damage" if max_pct < .5 else "stock_lost_after_damage",
                    })
                    # The stock-decrement frame may still carry the dead
                    # character's old percent; the new life starts at respawn.
                    life[port] = {"max_percent": 0.0, "last_damage_frame": None}
            prev[port] = (cur[0], cur[1], p.action.name, float(p.position.x),
                          float(p.position.y), bool(p.off_stage))
    payload = {"schema": "fox_contact_stock_digest.v1", "replay_sha256": sha256(a.replay),
               "losses": losses}
    a.out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps(losses, sort_keys=True))


if __name__ == "__main__":
    main()

