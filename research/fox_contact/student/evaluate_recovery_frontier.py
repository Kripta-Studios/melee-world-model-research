"""Replay-grounded old/new Battlefield recovery aim comparison."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace as S

import melee
from melee import Action as A
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "pilot" / "e0"))
from parse_a6 import parse_game  # noqa: E402
from melee_llm.actions import _aim as upstream_aim  # noqa: E402
from melee_llm.state import ledge_x  # noqa: E402
from research.fox_contact.student.recovery_executor import (  # noqa: E402
    BF_UNDERSIDE_Y, recovery_aim,
)


class Ctx:
    def __init__(self, me, frame):
        self.me, self.stage, self.gs = me, melee.Stage.BATTLEFIELD, S(frame=frame)
    def sign(self, direction):
        return -1 if self.me.position.x > 0 else 1


def crossing(x, y, inp):
    ux, uy = 2 * inp[0] - 1, 2 * inp[1] - 1
    return x + ux * (BF_UNDERSIDE_Y - y) / max(uy, 1e-9), [ux, uy]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("replay", type=Path)
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--start", type=int, required=True)
    p.add_argument("--end", type=int, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    d, meta = parse_game(str(a.replay))
    own = list(meta["ports"]).index(a.port - 1)
    lx = float(ledge_x(melee.Stage.BATTLEFIELD))
    rows = []
    for i in np.flatnonzero((d["frame_id"] >= a.start) & (d["frame_id"] <= a.end)):
        x, y = float(d["pos_x"][i, own]), float(d["pos_y"][i, own])
        action = int(d["action"][i, own])
        # These are exactly the frames on which student_up_b consumes an aim;
        # special-fall frames use inward drift and are not counterfactual aims.
        if not (y < BF_UNDERSIDE_Y and abs(x) < lx - 2
                and action == A.SWORD_DANCE_3_LOW.value):
            continue
        me = S(position=S(x=x, y=y),
               speed_air_x_self=float(d["vel_air_x_self"][i, own]),
               speed_x_attack=float(d["vel_x_attack"][i, own]),
               speed_y_self=float(d["vel_y_self"][i, own]),
               speed_y_attack=float(d["vel_y_attack"][i, own]),
               action=A.SWORD_DANCE_3_LOW)
        frame = int(d["frame_id"][i]); c = Ctx(me, frame)
        old, new = upstream_aim(c, "ledge"), recovery_aim(c, "ledge")
        old_x, old_u = crossing(x, y, old); new_x, new_u = crossing(x, y, new)
        rows.append({"frame": frame, "xy": [x, y],
                     "velocity": [me.speed_air_x_self + me.speed_x_attack,
                                  me.speed_y_self + me.speed_y_attack],
                     "old": {"unit_aim": old_u, "cross_x": old_x,
                             "clears": abs(old_x) >= lx - 1},
                     "new": {"unit_aim": new_u, "cross_x": new_x,
                             "clears": abs(new_x) >= lx - 1}})
    n = len(rows)
    payload = {
        "schema": "fox-contact-recovery-frontier-eval-v1",
        "source_replay_sha256": hashlib.sha256(a.replay.read_bytes()).hexdigest(),
        "frame_range": [a.start, a.end], "native_ledge_x": lx,
        "underside_plane_y": BF_UNDERSIDE_Y,
        "targeted_frames": n,
        "old_clear_rate": sum(r["old"]["clears"] for r in rows) / n if n else None,
        "new_clear_rate": sum(r["new"]["clears"] for r in rows) / n if n else None,
        "rows": rows,
        "interpretation": "Geometric replay regression, not a causal game result.",
    }
    a.out.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps({k: payload[k] for k in ("targeted_frames", "old_clear_rate", "new_clear_rate")}, indent=2))


if __name__ == "__main__":
    main()
