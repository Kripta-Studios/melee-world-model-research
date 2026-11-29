"""Extract sampled offstage trajectories and applied inputs from a replay."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import melee
from melee_llm.runner import replay_states
from melee_llm.state import DEAD, LEDGE


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def controller(p) -> dict:
    c = p.controller_state
    def pair(v):
        try:
            return [round(float(v[0]), 3), round(float(v[1]), 3)]
        except (TypeError, AttributeError):
            return [round(float(v.x), 3), round(float(v.y), 3)]
    pressed = sorted(b.name for b, value in c.button.items() if value)
    return {"main": pair(c.main_stick), "c": pair(c.c_stick),
            "l": round(float(c.l_shoulder), 3), "r": round(float(c.r_shoulder), 3),
            "buttons": pressed}


def point(gs, p) -> dict:
    return {"frame": int(gs.frame), "x": round(float(p.position.x), 3),
            "y": round(float(p.position.y), 3), "action": p.action.name,
            "action_frame": int(p.action_frame), "jumps": int(p.jumps_left),
            "vx_air": round(float(p.speed_air_x_self), 3),
            "vy": round(float(p.speed_y_self), 3), "off_stage": bool(p.off_stage),
            "input": controller(p)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--replay", type=Path, required=True)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    current = None
    segments = []
    prev_stock = None
    last_action = None
    for gs in replay_states(a.replay):
        if gs.frame < 0 or a.port not in gs.players:
            continue
        p = gs.players[a.port]
        stock = int(p.stock)
        if p.off_stage and current is None and p.action not in DEAD:
            current = {"entry_frame": int(gs.frame), "entry_percent": round(float(p.percent), 3),
                       "entry_jumps": int(p.jumps_left), "points": [], "grabbed_ledge": False}
        if current is not None:
            changed = p.action != last_action
            if changed or gs.frame % 5 == 0 or p.action in LEDGE:
                current["points"].append(point(gs, p))
            current["grabbed_ledge"] |= p.action in LEDGE
            if prev_stock is not None and stock < prev_stock:
                current.update({"outcome": "stock_loss", "end_frame": int(gs.frame),
                                "end_percent": round(float(p.percent), 3)})
                segments.append(current)
                current = None
            elif not p.off_stage and p.action not in DEAD and p.action not in LEDGE:
                current.update({"outcome": "returned", "end_frame": int(gs.frame),
                                "end_percent": round(float(p.percent), 3)})
                segments.append(current)
                current = None
        prev_stock, last_action = stock, p.action
    lost = [s for s in segments if s["outcome"] == "stock_loss"]
    for s in lost:
        pts = s["points"]
        s["summary"] = {
            "duration": s["end_frame"] - s["entry_frame"],
            "min_y": min((q["y"] for q in pts), default=None),
            "max_abs_x": max((abs(q["x"]) for q in pts), default=None),
            "actions": sorted({q["action"] for q in pts}),
            "had_jump_at_entry": s["entry_jumps"] > 0,
        }
    payload = {"schema": "fox_contact_recovery_digest.v1",
               "replay_sha256": sha256(a.replay),
               "port": a.port, "lost_recoveries": lost,
               "returned_segments": sum(s["outcome"] == "returned" for s in segments)}
    a.out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"lost": len(lost), "returned": payload["returned_segments"],
                     "summaries": [s["summary"] for s in lost]}, sort_keys=True))


if __name__ == "__main__":
    main()

