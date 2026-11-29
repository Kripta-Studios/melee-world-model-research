"""Summarize the frozen four-game guard A/B without publishing local paths."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import statistics

from melee_llm.runner import replay_states


DIRS = (
    ("on_bf", "on", "BATTLEFIELD", "guard_ab_01_on_bf"),
    ("off_bf", "off", "BATTLEFIELD", "guard_ab_02_off_bf"),
    ("on_fd", "on", "FINAL_DESTINATION", "guard_ab_03_on_fd"),
    ("off_fd", "off", "FINAL_DESTINATION", "guard_ab_04_off_fd"),
)
THRESHOLDS = (60, 120, 240)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def stock_losses(replay: Path, port: int) -> list[dict]:
    prev = None
    out = []
    for gs in replay_states(replay):
        if gs.frame < 0:
            continue
        p = gs.players[port]
        cur = (int(p.stock), float(p.percent))
        if prev and cur[0] < prev[0]:
            out.append({"frame": int(gs.frame), "percent_before": round(prev[1], 3)})
        prev = cur
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    cells = []
    for cell_id, condition, stage, dirname in DIRS:
        d = a.root / dirname
        result_path, metrics_path = d / "result.json", d / "candidate_metrics.json"
        replay = next((d / "replays").rglob("*.slp"))
        result, metrics = json.loads(result_path.read_text()), json.loads(metrics_path.read_text())
        port = int(result["candidate_port"])
        losses = stock_losses(replay, port)
        events = metrics["ledge_guard"]["events"]
        durations = [int(e["cleared_frame"]) - int(e["detected_frame"])
                     for e in events if e["cleared_frame"] is not None]
        after = []
        for e in events:
            f = int(e["detected_frame"])
            nxt = next((x for x in losses if x["frame"] >= f), None)
            after.append(None if nxt is None else {**nxt, "delta_from_ledge": nxt["frame"] - f})
        death_counts = {str(t): sum(any(0 <= loss["frame"] - int(e["detected_frame"]) <= t
                                               for e in events) for loss in losses)
                        for t in THRESHOLDS}
        final = result["result"]
        cells.append({
            "cell": cell_id, "condition": condition, "stage": stage,
            "candidate_port": port, "seed": int(result["seed"]),
            "win": int(final["winner"]) == port,
            "stocks": int(final["stocks"][str(port)]),
            "opponent_stocks": int(final["stocks"][str(3 - port)]),
            "activations": len(events), "clear_durations": durations,
            "next_loss_after_each_activation": after,
            "candidate_stock_losses": losses,
            "stock_losses_below_30": sum(x["percent_before"] < 30 for x in losses),
            "stock_losses_within_frames_of_ledge": death_counts,
            "replay_sha256": sha256(replay), "result_sha256": sha256(result_path),
            "metrics_sha256": sha256(metrics_path),
        })
    aggregate = {}
    for condition in ("on", "off"):
        xs = [c for c in cells if c["condition"] == condition]
        ds = [v for c in xs for v in c["clear_durations"]]
        aggregate[condition] = {
            "games": len(xs), "wins": sum(c["win"] for c in xs),
            "activations": sum(c["activations"] for c in xs),
            "median_clear_frames": statistics.median(ds) if ds else None,
            "max_clear_frames": max(ds, default=None),
            "stock_losses_below_30": sum(c["stock_losses_below_30"] for c in xs),
            "stock_losses_within_frames_of_ledge": {
                str(t): sum(c["stock_losses_within_frames_of_ledge"][str(t)] for c in xs)
                for t in THRESHOLDS},
        }
    payload = {"schema": "fox_contact_guard_ab_result.v1",
               "protocol": "guard_ab_protocol.json", "cells": cells,
               "aggregate": aggregate,
               "interpretation_limit": "two games per condition; descriptive paired evidence, not a population estimate"}
    a.out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps(aggregate, sort_keys=True))


if __name__ == "__main__":
    main()

