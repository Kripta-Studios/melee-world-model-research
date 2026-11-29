"""Read-only diagnostics for closed, authorized own-Fox gameplay cells.

Only cells with ``result.json`` are admitted.  Death labels are operational:
``inferred_unassisted_death`` is evidence-compatible shorthand, not a causal
claim about intent or game mechanics.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "pilot" / "e0"))
from parse_a6 import parse_game  # noqa: E402

BUTTONS = {"A": 0x0100, "B": 0x0200, "X": 0x0400, "Y": 0x0800,
           "Z": 0x0010, "L": 0x0040, "R": 0x0020, "D_UP": 0x0008}
STAGE_EDGE_X = {"BATTLEFIELD": 68.4, "FINAL_DESTINATION": 85.5657}
EPS = 1e-4


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def q(values: np.ndarray, ps=(0.5, 0.9, 0.99)) -> dict[str, float]:
    finite = np.asarray(values, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    if not len(finite):
        return {f"p{int(p*100)}": math.nan for p in ps}
    return {f"p{int(p*100)}": round(float(np.quantile(finite, p)), 6) for p in ps}


def stick_zone(x: float, y: float) -> str:
    mag = math.hypot(x, y)
    if mag < 0.2875:
        return "neutral"
    sx = "right" if x > 0.2875 else "left" if x < -0.2875 else ""
    sy = "up" if y > 0.2875 else "down" if y < -0.2875 else ""
    return f"{sy}_{sx}".strip("_") or "neutral"


def controller_summary(arr: dict[str, np.ndarray], col: int, alive: np.ndarray) -> dict:
    idx = np.flatnonzero(alive)
    joy = np.stack([arr["joy_x"][idx, col], arr["joy_y"][idx, col]], axis=1)
    cstick = np.stack([arr["cstick_x"][idx, col], arr["cstick_y"][idx, col]], axis=1)
    buttons = arr["buttons_phys"][idx, col].astype(np.uint16)

    def zones(points: np.ndarray) -> dict[str, float]:
        counts = Counter(stick_zone(float(x), float(y)) for x, y in points)
        return {k: round(v / len(points), 6) for k, v in sorted(counts.items())}

    return {
        "alive_frames": int(len(idx)),
        "main_stick_zone_fraction": zones(joy),
        "cstick_zone_fraction": zones(cstick),
        "main_stick_magnitude": q(np.linalg.norm(joy, axis=1)),
        "cstick_magnitude": q(np.linalg.norm(cstick, axis=1)),
        "button_held_fraction": {name: round(float(np.mean((buttons & bit) != 0)), 6)
                                 for name, bit in BUTTONS.items()},
        "left_trigger_physical": q(arr["trig_l_phys"][idx, col]),
        "right_trigger_physical": q(arr["trig_r_phys"][idx, col]),
    }


def damage_events(percent: np.ndarray, stocks: np.ndarray) -> tuple[np.ndarray, int, float]:
    delta = np.diff(percent.astype(np.float64), prepend=percent[0])
    same_stock = np.r_[False, stocks[1:] == stocks[:-1]]
    positive = (delta > EPS) & same_stock
    starts = positive & ~np.r_[False, positive[:-1]]
    return delta, int(starts.sum()), float(delta[positive].sum())


def analyze_cell(cell_dir: Path) -> dict:
    result_path = cell_dir / "result.json"
    result = json.loads(result_path.read_text(encoding="utf-8"))
    if result.get("schema") != "own_fox_game_cell.v1":
        raise ValueError(f"unexpected result schema: {result_path}")
    candidate_port = int(result["cell"]["candidate_port"])
    replay_path = Path(result["result"]["replay"])
    # On Windows, caller supplies a UNC games root, so trust only the replay below this closed cell.
    candidates = sorted((cell_dir / "replays").rglob("*.slp"))
    if len(candidates) != 1:
        raise ValueError(f"expected exactly one replay for closed cell {cell_dir.name}, got {len(candidates)}")
    replay = candidates[0]
    if replay.name != replay_path.name:
        raise ValueError(f"result/replay mismatch for {cell_dir.name}")

    arr, meta = parse_game(str(replay))
    ports = list(meta["ports"])
    physical_port = candidate_port - 1
    if physical_port not in ports:
        raise ValueError(f"candidate port absent in replay: {candidate_port}")
    col = ports.index(physical_port)
    opp = 1 - col
    frame = arr["frame_id"].astype(np.int64)
    stocks = arr["stocks"][:, col].astype(np.int16)
    opp_stocks = arr["stocks"][:, opp].astype(np.int16)
    percent = arr["percent"][:, col].astype(np.float64)
    opp_percent = arr["percent"][:, opp].astype(np.float64)
    alive = stocks > 0
    edge_x = STAGE_EDGE_X.get(result["cell"]["stage"])
    if edge_x is None:
        raise ValueError(f"no offstage geometry for {result['cell']['stage']}")
    offstage = alive & ((np.abs(arr["pos_x"][:, col]) > edge_x) | (arr["pos_y"][:, col] < 0.0))
    forced = (arr["hitstun_left"][:, col] > EPS) | (arr["hitlag_left"][:, col] > EPS)
    actionable_proxy = alive & ~forced

    recv_delta, recv_hits, damage_received = damage_events(percent, stocks)
    dealt_delta, dealt_hits, damage_dealt = damage_events(opp_percent, opp_stocks)
    death_idx = np.flatnonzero(stocks[1:] < stocks[:-1]) + 1
    previous = 0
    deaths = []
    for ordinal, at in enumerate(death_idx, 1):
        segment = slice(previous, at)
        received = recv_delta[segment]
        damage_since_spawn = float(received[received > EPS].sum())
        pre = at - 1
        last_60 = slice(max(previous, at - 60), at)
        last_120 = slice(max(previous, at - 120), at)
        no_damage = damage_since_spawn <= EPS
        death_at_zero = float(percent[pre]) <= EPS
        offstage_pre = bool(offstage[pre])
        offstage_last_60 = float(np.mean(offstage[last_60])) if at > previous else 0.0
        inferred_unassisted = bool(no_damage and (offstage_pre or offstage_last_60 >= 0.5))
        deaths.append({
            "stock_loss_ordinal": ordinal,
            "frame": int(frame[at]),
            "stocks_before_after": [int(stocks[pre]), int(stocks[at])],
            "percent_last_frame_before_loss": round(float(percent[pre]), 4),
            "death_at_zero_percent": death_at_zero,
            "damage_received_since_spawn": round(damage_since_spawn, 4),
            "no_damage_since_spawn": no_damage,
            "offstage_last_frame": offstage_pre,
            "offstage_fraction_last_60": round(offstage_last_60, 4),
            "offstage_fraction_last_120": round(float(np.mean(offstage[last_120])), 4),
            "last_action_state": int(arr["action"][pre, col]),
            "last_position": [round(float(arr["pos_x"][pre, col]), 4), round(float(arr["pos_y"][pre, col]), 4)],
            "inferred_unassisted_death": inferred_unassisted,
            "inference_rule": "no damage since spawn and offstage on last frame or >=50% of last 60 frames",
        })
        previous = at

    dx = np.diff(arr["pos_x"][:, col].astype(np.float64))
    dy = np.diff(arr["pos_y"][:, col].astype(np.float64))
    speed = np.hypot(dx, dy)
    action_counts = Counter(map(int, arr["action"][alive, col]))
    top_actions = [{"action_state": a, "frames": n, "fraction": round(n / int(alive.sum()), 6)}
                   for a, n in action_counts.most_common(12)]
    return {
        "schema": "own-fox-gameplay-diagnostic-v1",
        "cell": cell_dir.name,
        "result_sha256": sha256(result_path),
        "replay_sha256": sha256(replay),
        "candidate_port": candidate_port,
        "stage": result["cell"]["stage"],
        "opponent": result["cell"]["opponent"],
        "outcome": {"winner": result["result"]["winner"], "candidate_stocks": result["result"]["stocks"][str(candidate_port)]},
        "frames": int(len(frame)),
        "stock_losses": len(deaths),
        "deaths_at_zero_percent": sum(d["death_at_zero_percent"] for d in deaths),
        "deaths_without_damage_since_spawn": sum(d["no_damage_since_spawn"] for d in deaths),
        "inferred_unassisted_deaths": sum(d["inferred_unassisted_death"] for d in deaths),
        "death_details": deaths,
        "combat": {
            "damage_dealt": round(damage_dealt, 4), "damage_received": round(damage_received, 4),
            "damage_event_clusters_dealt": dealt_hits, "damage_event_clusters_received": recv_hits,
            "note": "clusters of consecutive positive percent deltas; proxy for hits, not an engine hit counter",
        },
        "position_and_actionability": {
            "alive_frames": int(alive.sum()),
            "offstage_frames": int(offstage.sum()),
            "offstage_fraction_of_alive": round(float(offstage.sum() / max(1, alive.sum())), 6),
            "actionable_proxy_frames": int(actionable_proxy.sum()),
            "offstage_actionable_proxy_frames": int((offstage & actionable_proxy).sum()),
            "offstage_fraction_of_actionable_proxy": round(float((offstage & actionable_proxy).sum() / max(1, actionable_proxy.sum())), 6),
            "actionable_proxy_definition": "alive and not in measured hitstun/hitlag; not exact engine actionability",
            "offstage_definition": f"alive and (abs(x)>{edge_x} or y<0); stage-specific main ledge x",
            "movement_per_frame": q(speed),
            "total_path_length": round(float(speed.sum()), 4),
            "top_action_states": top_actions,
        },
        "controller": controller_summary(arr, col, alive),
        "caveat": "observational diagnostics; inferred_unassisted_death is not proof of intent or causal attribution",
    }


def aggregate(rows: list[dict]) -> dict:
    alive = sum(r["position_and_actionability"]["alive_frames"] for r in rows)
    actionable = sum(r["position_and_actionability"]["actionable_proxy_frames"] for r in rows)
    button_names = sorted({k for r in rows for k in r["controller"]["button_held_fraction"]})
    zones = sorted({k for r in rows for k in r["controller"]["main_stick_zone_fraction"]})
    cstick_zones = sorted({k for r in rows for k in r["controller"]["cstick_zone_fraction"]})
    return {
        "games": len(rows),
        "frames": sum(r["frames"] for r in rows),
        "stock_losses": sum(r["stock_losses"] for r in rows),
        "deaths_at_zero_percent": sum(r["deaths_at_zero_percent"] for r in rows),
        "deaths_without_damage_since_spawn": sum(r["deaths_without_damage_since_spawn"] for r in rows),
        "inferred_unassisted_deaths": sum(r["inferred_unassisted_deaths"] for r in rows),
        "damage_dealt": round(sum(r["combat"]["damage_dealt"] for r in rows), 4),
        "damage_received": round(sum(r["combat"]["damage_received"] for r in rows), 4),
        "damage_event_clusters_dealt": sum(r["combat"]["damage_event_clusters_dealt"] for r in rows),
        "damage_event_clusters_received": sum(r["combat"]["damage_event_clusters_received"] for r in rows),
        "alive_frames": alive,
        "offstage_frames": sum(r["position_and_actionability"]["offstage_frames"] for r in rows),
        "offstage_fraction_of_alive": round(sum(r["position_and_actionability"]["offstage_frames"] for r in rows) / max(1, alive), 6),
        "actionable_proxy_frames": actionable,
        "offstage_actionable_proxy_frames": sum(r["position_and_actionability"]["offstage_actionable_proxy_frames"] for r in rows),
        "offstage_fraction_of_actionable_proxy": round(sum(r["position_and_actionability"]["offstage_actionable_proxy_frames"] for r in rows) / max(1, actionable), 6),
        "button_held_fraction_alive_weighted": {
            key: round(sum(r["controller"]["button_held_fraction"].get(key, 0) * r["controller"]["alive_frames"] for r in rows) / max(1, alive), 6)
            for key in button_names
        },
        "main_stick_zone_fraction_alive_weighted": {
            key: round(sum(r["controller"]["main_stick_zone_fraction"].get(key, 0) * r["controller"]["alive_frames"] for r in rows) / max(1, alive), 6)
            for key in zones
        },
        "cstick_zone_fraction_alive_weighted": {
            key: round(sum(r["controller"]["cstick_zone_fraction"].get(key, 0) * r["controller"]["alive_frames"] for r in rows) / max(1, alive), 6)
            for key in cstick_zones
        },
        "per_cell_movement_p50_range": [
            min(r["position_and_actionability"]["movement_per_frame"]["p50"] for r in rows),
            max(r["position_and_actionability"]["movement_per_frame"]["p50"] for r in rows),
        ],
        "total_path_length": round(sum(r["position_and_actionability"]["total_path_length"] for r in rows), 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--games-root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cells", nargs="*")
    args = ap.parse_args()
    closed = sorted(p.parent for p in args.games_root.glob("*/result.json"))
    if args.cells:
        wanted = set(args.cells)
        closed = [p for p in closed if p.name in wanted]
        missing = wanted - {p.name for p in closed}
        if missing:
            raise ValueError(f"requested cells are not closed: {sorted(missing)}")
    args.out.mkdir(parents=True, exist_ok=True)
    results = []
    for cell in closed:
        metrics = analyze_cell(cell)
        path = args.out / f"{cell.name}.json"
        path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8", newline="\n")
        results.append(metrics)
        print(json.dumps({"cell": cell.name, "stock_losses": metrics["stock_losses"],
                          "zero": metrics["deaths_at_zero_percent"], "no_damage": metrics["deaths_without_damage_since_spawn"],
                          "inferred_unassisted": metrics["inferred_unassisted_deaths"], "damage_dealt": metrics["combat"]["damage_dealt"]}))
    groups = {"overall": results}
    for field in ("opponent", "stage", "candidate_port"):
        values = sorted({str(r[field]) for r in results})
        for value in values:
            groups[f"{field}={value}"] = [r for r in results if str(r[field]) == value]
    summary = {"schema": "own-fox-gameplay-diagnostic-summary-v1", "closed_cells": len(results),
               "cells": [r["cell"] for r in results],
               "aggregates": {key: aggregate(value) for key, value in groups.items()},
               "metrics": results}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
