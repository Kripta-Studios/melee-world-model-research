"""Bind ledge-guard telemetry to the corresponding frames in a Slippi replay."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from melee_llm.runner import replay_states
from melee_llm.state import LEDGE


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--replay", type=Path, required=True)
    ap.add_argument("--metrics", type=Path, required=True)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    metrics = json.loads(a.metrics.read_text())
    events = metrics["ledge_guard"]["events"]
    wanted = {int(e[k]) for e in events for k in ("detected_frame", "next_frame", "cleared_frame")}
    frames = {}
    for gs in replay_states(a.replay):
        if gs.frame not in wanted:
            continue
        p = gs.players[a.port]
        frames[int(gs.frame)] = {
            "action": p.action.name, "action_frame": int(p.action_frame),
            "x": round(float(p.position.x), 3), "y": round(float(p.position.y), 3),
            "stock": int(p.stock), "percent": round(float(p.percent), 3),
            "on_ledge": p.action in LEDGE,
        }
    rows = []
    for e in events:
        d, n, c = (int(e[k]) for k in ("detected_frame", "next_frame", "cleared_frame"))
        rows.append({**e, "frames_to_clear": c - d,
                     "replay_detected": frames.get(d), "replay_next": frames.get(n),
                     "replay_cleared": frames.get(c),
                     "verified": bool(frames.get(d, {}).get("on_ledge") and
                                      frames.get(n, {}).get("on_ledge") and
                                      not frames.get(c, {}).get("on_ledge"))})
    payload = {
        "schema": "fox_contact_ledge_guard_digest.v1",
        "replay": str(a.replay), "replay_sha256": sha256(a.replay),
        "metrics": str(a.metrics), "metrics_sha256": sha256(a.metrics),
        "port": a.port, "activations": len(rows),
        "all_verified": all(r["verified"] for r in rows), "events": rows,
    }
    a.out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps({k: payload[k] for k in ("activations", "all_verified", "replay_sha256")},
                     sort_keys=True))


if __name__ == "__main__":
    main()

