#!/usr/bin/env python3
"""Measure descriptive interaction statistics from the eight public Slippi replays."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import statistics
import tempfile
import zipfile


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def percentile(values: list[float], q: float) -> float:
    """Linear interpolation, equivalent to the common inclusive definition."""
    ordered = sorted(values)
    require(bool(ordered), "cannot take percentile of empty values")
    position = (len(ordered) - 1) * q
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] * (upper - position) + ordered[upper] * (position - lower)


def longest_false_run(events: list[bool]) -> int:
    longest = current = 0
    for event in events:
        current = 0 if event else current + 1
        longest = max(longest, current)
    return longest


def opponent_label(game: dict) -> str:
    labels = list(game["ports"].values())
    return "Phillip GM" if "Phillip GM" in labels else "Faynt"


def read_game(peppi_py, replay: Path, expected: dict) -> tuple[dict, dict]:
    parsed = peppi_py.read_slippi(str(replay))
    ids = [int(value) for value in parsed.frames.id]
    indices = [index for index, frame_id in enumerate(ids) if frame_id >= 0]
    require(indices and ids[indices[-1]] == expected["last_frame"],
            f"{expected['id']}: gameplay frame range differs")
    require(int(parsed.start.stage) == expected["stage_id"],
            f"{expected['id']}: stage differs")

    post = [parsed.frames.ports[port].leader.post for port in (0, 1)]
    distances: list[float] = []
    damage_events: list[bool] = []
    previous_percent: tuple[float, float] | None = None
    for index in indices:
        x0, y0 = float(post[0].position.x[index]), float(post[0].position.y[index])
        x1, y1 = float(post[1].position.x[index]), float(post[1].position.y[index])
        if all(math.isfinite(value) for value in (x0, y0, x1, y1)):
            distances.append(math.hypot(x0 - x1, y0 - y1))
        current_percent = (float(post[0].percent[index]), float(post[1].percent[index]))
        damage_events.append(previous_percent is not None and any(
            current_percent[player] > previous_percent[player] + 0.01
            for player in (0, 1)))
        previous_percent = current_percent

    require(len(distances) == len(indices), f"{expected['id']}: non-finite position")
    final_stocks = {
        str(port + 1): int(post[port].stocks[indices[-1]]) for port in (0, 1)
    }
    require(final_stocks == expected["final_stocks"],
            f"{expected['id']}: final stocks differ")
    duration_seconds = expected["last_frame"] / 60.0
    candidate_port = expected["candidate_port"]
    opponent_port = 3 - candidate_port
    starting_stocks = expected["rules"]["starting_stocks"]
    candidate_took = starting_stocks - final_stocks[str(opponent_port)]
    opponent_took = starting_stocks - final_stocks[str(candidate_port)]
    minutes = duration_seconds / 60.0
    metrics = {
        "id": expected["id"],
        "opponent": opponent_label(expected),
        "stage": expected["stage"],
        "candidate_port": candidate_port,
        "end_method": expected["end_method"],
        "gameplay_frames": len(indices),
        "duration_seconds": duration_seconds,
        "distance_mean": statistics.fmean(distances),
        "distance_median": statistics.median(distances),
        "distance_p90": percentile(distances, 0.90),
        "damage_event_frames": sum(damage_events),
        "damage_event_frames_per_minute": sum(damage_events) / minutes,
        "damage_free_frames": len(damage_events) - sum(damage_events),
        "damage_free_fraction": 1.0 - sum(damage_events) / len(damage_events),
        "longest_damage_free_frames": longest_false_run(damage_events),
        "longest_damage_free_seconds": longest_false_run(damage_events) / 60.0,
        "candidate_stocks_taken": candidate_took,
        "opponent_stocks_taken": opponent_took,
        "candidate_stocks_taken_per_minute": candidate_took / minutes,
        "opponent_stocks_taken_per_minute": opponent_took / minutes,
        "combined_stocks_taken_per_minute": (candidate_took + opponent_took) / minutes,
    }
    return metrics, {"distances": distances, "damage_events": damage_events}


def aggregate(games: list[dict], raw: list[dict]) -> dict:
    distances = [value for item in raw for value in item["distances"]]
    events = [value for item in raw for value in item["damage_events"]]
    seconds = sum(game["duration_seconds"] for game in games)
    minutes = seconds / 60.0
    candidate_stocks = sum(game["candidate_stocks_taken"] for game in games)
    opponent_stocks = sum(game["opponent_stocks_taken"] for game in games)
    return {
        "games": len(games),
        "timeouts": sum(game["end_method"] == "TIME" for game in games),
        "duration_seconds": seconds,
        "distance_mean": statistics.fmean(distances),
        "distance_median": statistics.median(distances),
        "distance_p90": percentile(distances, 0.90),
        "damage_event_frames": sum(events),
        "damage_event_frames_per_minute": sum(events) / minutes,
        "damage_free_frames": len(events) - sum(events),
        "damage_free_fraction": 1.0 - sum(events) / len(events),
        "longest_damage_free_seconds": max(
            game["longest_damage_free_seconds"] for game in games),
        "candidate_stocks_taken": candidate_stocks,
        "opponent_stocks_taken": opponent_stocks,
        "candidate_stocks_taken_per_minute": candidate_stocks / minutes,
        "opponent_stocks_taken_per_minute": opponent_stocks / minutes,
        "combined_stocks_taken_per_minute": (candidate_stocks + opponent_stocks) / minutes,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replays", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        import peppi_py
    except ImportError as error:
        raise SystemExit("Install peppi-py==0.8.6 before running") from error
    peppi_version = importlib.metadata.version("peppi-py")
    require(peppi_version == "0.8.6",
            f"expected peppi-py 0.8.6, found {peppi_version}")

    manifest_path = args.replays / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected_archives = {item["file"]: item for item in manifest["archives"]}
    game_metrics: list[dict] = []
    game_raw: list[dict] = []
    with tempfile.TemporaryDirectory(prefix="neutral2-interactions-") as tmp:
        temp = Path(tmp)
        for archive_name, expected_archive in expected_archives.items():
            archive_path = args.replays / archive_name
            archive_bytes = archive_path.read_bytes()
            require(digest(archive_bytes) == expected_archive["sha256"],
                    f"{archive_name}: archive hash differs")
            expected_members = {item["path"]: item for item in expected_archive["members"]}
            with zipfile.ZipFile(archive_path) as bundle:
                require(set(bundle.namelist()) == set(expected_members),
                        f"{archive_name}: member set differs")
                for name, expected_member in expected_members.items():
                    data = bundle.read(name)
                    require(digest(data) == expected_member["sha256"],
                            f"{archive_name}/{name}: replay hash differs")
                    replay = temp / name
                    replay.write_bytes(data)
                    expected_game = next(game for game in manifest["games"]
                                         if game["id"] == expected_member["game"])
                    metrics, raw = read_game(peppi_py, replay, expected_game)
                    game_metrics.append(metrics)
                    game_raw.append(raw)

    scenarios: dict[str, dict] = {}
    for opponent in ("Faynt", "Phillip GM"):
        for stage in ("BATTLEFIELD", "FINAL_DESTINATION"):
            selected = [(game, raw) for game, raw in zip(game_metrics, game_raw)
                        if game["opponent"] == opponent and game["stage"] == stage]
            require(len(selected) == 2, f"{opponent}/{stage}: expected two games")
            key = f"{opponent}|{stage}"
            scenarios[key] = aggregate(
                [item[0] for item in selected], [item[1] for item in selected])

    output = {
        "schema": "fox_neutral2_dolphin_interactions.v1",
        "scope": "descriptive replay telemetry; no causal neutral2 contrast",
        "definitions": {
            "gameplay_frames": "Slippi frames with frame id >= 0",
            "distance": "Euclidean separation of P1/P2 PostFrame x,y in Melee units",
            "damage_event_frame": "either player's PostFrame percent rose by >0.01 from the preceding gameplay frame",
            "damage_free_frame": "gameplay frame that is not a damage-event frame; this does not imply no movement or attack",
            "stocks_taken": "starting stocks minus opponent final stocks",
            "rates": "stock decrements divided by replay duration in minutes",
        },
        "source": {
            "manifest_sha256": digest(manifest_path.read_bytes()),
            "archives_sha256": {name: item["sha256"]
                                  for name, item in expected_archives.items()},
            "peppi_py_version": peppi_version,
        },
        "games": sorted(game_metrics, key=lambda item: item["id"]),
        "scenarios": scenarios,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"games": len(game_metrics), "scenarios": len(scenarios),
                      "out": str(args.out)}, sort_keys=True))


if __name__ == "__main__":
    main()
