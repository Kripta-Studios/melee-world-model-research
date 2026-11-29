"""Validate all 32 assigned rows, retaining technical failures without scores."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import struct

import numpy as np

from validate_campaign import (
    STAGE_IDS, digest, final_postframe, replay_placement_winner, tiebreak_winner,
)


def trajectory_digest(game) -> tuple[str, list[tuple]]:
    """Hash competitive per-frame state+inputs and return coarse 1 Hz samples."""
    h = hashlib.sha256()
    frames = np.asarray(game.frames.id, dtype="<i4")
    h.update(frames.tobytes())
    coarse = []
    for port_data in game.frames.ports:
        post, pre = port_data.leader.post, port_data.leader.pre
        arrays = (
            (post.stocks, "<i2"), (post.percent, "<f4"),
            (post.position.x, "<f4"), (post.position.y, "<f4"),
            (post.state, "<i4"), (pre.buttons, "<u4"),
            (pre.joystick.x, "<f4"), (pre.joystick.y, "<f4"),
            (pre.cstick.x, "<f4"), (pre.cstick.y, "<f4"),
        )
        for values, dtype in arrays:
            a = np.asarray(values, dtype=dtype)
            h.update(struct.pack("<I", len(a)))
            h.update(a.tobytes())
    for index in range(0, len(frames), 60):
        row = []
        for port_data in game.frames.ports:
            post, pre = port_data.leader.post, port_data.leader.pre
            row.extend((int(post.stocks[index]), round(float(post.percent[index]), 1),
                        round(float(post.position.x[index]), 1),
                        round(float(post.position.y[index]), 1), int(post.state[index]),
                        int(pre.buttons[index])))
        coarse.append(tuple(row))
    return h.hexdigest(), coarse


def near_repeat_pairs(samples: dict[str, list[tuple]], threshold: float = 0.90):
    pairs = []
    ids = sorted(samples)
    for i, left in enumerate(ids):
        for right in ids[i + 1:]:
            a, b = samples[left], samples[right]
            denom = max(len(a), len(b))
            similarity = (sum(x == y for x, y in zip(a, b)) / denom) if denom else 1.0
            if similarity >= threshold:
                pairs.append({"game_ids": [left, right], "aligned_coarse_similarity": similarity})
    return pairs


def replay_artifacts(game_root: Path, campaign: Path):
    return [{"path": str(path.relative_to(campaign)), "bytes": path.stat().st_size,
             "sha256": digest(path), "complete": (path.parent.parent / "result.json").is_file()}
            for path in sorted(game_root.glob("attempt_*/replays/**/*.slp"))]


def main() -> None:
    import peppi_py

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    games, exclusions, assigned, all_attempts = [], [], [], []
    trajectory_samples = {}
    for expected in plan["schedule"]:
        game_root = args.root / "games" / expected["id"]
        attempts = json.loads((game_root / "attempts.json").read_text())
        all_attempts.extend({"id": expected["id"], **row} for row in attempts)
        common = {**expected, "opponent": "faynt"}
        accepted_path = game_root / "accepted_attempt.json"
        terminal_path = game_root / "terminal_failure.json"
        if accepted_path.exists() == terminal_path.exists():
            raise ValueError(f"{expected['id']}: expected exactly one terminal status")
        if terminal_path.exists():
            terminal = json.loads(terminal_path.read_text())
            assert terminal["accepted"] is False and terminal["score"] is None
            artifacts = {"replays": replay_artifacts(game_root, args.root)}
            exclusion = {
                **common, "status": "technical_failure", "score": None,
                "attempt": terminal["attempt"], "reason": terminal["reason"],
                "timed_out": terminal.get("timed_out", False), "artifacts": artifacts,
            }
            exclusions.append(exclusion)
            assigned.append(exclusion.copy())
            continue
        accepted = json.loads(accepted_path.read_text())
        attempt = game_root / accepted["directory"]
        replays = list((attempt / "replays").rglob("*.slp"))
        assert len(replays) == 1
        replay = replays[0]
        game = peppi_py.read_slippi(str(replay))
        result = json.loads((attempt / "result.json").read_text())
        metrics = json.loads((attempt / "candidate_metrics.json").read_text())
        assert result["game_id"] == expected["id"]
        assert result["stage"] == expected["stage"]
        assert result["candidate_port"] == expected["candidate_port"]
        assert result["slippi_port"] == expected["slippi_port"]
        assert result["policy_seed"] == 0
        assert all("seed=" not in spec for spec in result["specs"].values())
        assert game.end and game.end.method.name in {"GAME", "TIME"}
        assert game.end.lras_initiator is None
        assert int(game.start.stage) == STAGE_IDS[expected["stage"]]
        assert game.start.timer == 480
        assert all(player.stocks == 4 for player in game.start.players)
        assert metrics["frames"] == result["result"]["frames"] == len(game.frames.id)
        state = final_postframe(game)
        result_stocks = {int(p): int(v) for p, v in result["result"]["stocks"].items()}
        assert {p: row["stocks"] for p, row in state.items()} == result_stocks
        winner = int(result["result"]["winner"])
        assert winner == replay_placement_winner(game)
        assert tiebreak_winner(
            {p: row["stocks"] for p, row in state.items()},
            {p: row["percent"] for p, row in state.items()}) == winner
        if game.end.method.name == "TIME":
            assert int(game.frames.id[-1]) == 28800
        candidate_port = expected["candidate_port"]
        opponent_port = 3 - candidate_port
        trajectory_sha, coarse = trajectory_digest(game)
        trajectory_samples[expected["id"]] = coarse
        artifacts = {
            "replay": {"path": str(replay.relative_to(args.root)),
                       "bytes": replay.stat().st_size, "sha256": digest(replay)},
            "result.json": digest(attempt / "result.json"),
            "candidate_metrics.json": digest(attempt / "candidate_metrics.json"),
            "run.log": digest(attempt / "run.log"),
        }
        row = {
            **common, "status": "eligible_complete", "policy_seed": 0,
            "game_random_seed_replay": int(game.start.random_seed),
            "game_end": game.end.method.name, "last_frame": int(game.frames.id[-1]),
            "rows": len(game.frames.id), "candidate_won": winner == candidate_port,
            "candidate_stocks": state[candidate_port]["stocks"],
            "opponent_stocks": state[opponent_port]["stocks"],
            "candidate_percent": state[candidate_port]["percent"],
            "opponent_percent": state[opponent_port]["percent"],
            "final_postframe": {str(k): v for k, v in state.items()},
            "winner_port": winner, "winner_verified_from_replay_placement": True,
            "timeout_tiebreak_verified": True, "trajectory_sha256": trajectory_sha,
            "selector": metrics, "attempt": accepted, "artifacts": artifacts,
        }
        games.append(row)
        assigned.append({**common, "status": "eligible_complete", "score": None,
                         "attempt": accepted["attempt"], "reason": None,
                         "artifacts": {"replays": [artifacts["replay"]]}})
    assert len(assigned) == 32 and len({row["id"] for row in assigned}) == 32
    assert set(row["id"] for row in games).isdisjoint(row["id"] for row in exclusions)
    counts = Counter((row["stage"], row["candidate_port"]) for row in assigned)
    assert len(counts) == 4 and set(counts.values()) == {8}
    rng_groups = defaultdict(list)
    trajectory_groups = defaultdict(list)
    for game in games:
        rng_groups[game["game_random_seed_replay"]].append(game["id"])
        trajectory_groups[game["trajectory_sha256"]].append(game["id"])
    wins = sum(game["candidate_won"] for game in games)
    timeouts = [game for game in games if game["game_end"] == "TIME"]
    by_trajectory = defaultdict(list)
    for game in games:
        by_trajectory[game["trajectory_sha256"]].append(float(game["candidate_won"]))
    trajectory_scores = [sum(values) / len(values) for values in by_trajectory.values()]
    payload = {
        "schema": "fox_neutral2_faynt32_dolphin_assigned.v2",
        "scope": "32 assigned prospective rows; complete games scored, technical failures retained unscored",
        "assigned_rows": assigned, "games": games, "exclusions": exclusions,
        "attempt_records": all_attempts,
        "rng": {
            "policy_seed": 0, "policy_seed_source": "implicit Faynt default",
            "unique_game_random_seeds": len(rng_groups),
            "duplicate_groups": [{"random_seed": seed, "game_ids": ids, "count": len(ids)}
                                 for seed, ids in sorted(rng_groups.items()) if len(ids) > 1],
            "duplicates_excluded": 0,
        },
        "trajectory": {
            "method": "SHA256 of per-frame ids; both ports stocks, percent, x/y, state, buttons, joystick and cstick",
            "unique_exact_hashes": len(trajectory_groups),
            "exact_duplicate_groups": [{"trajectory_sha256": sha, "game_ids": ids, "count": len(ids)}
                                       for sha, ids in sorted(trajectory_groups.items()) if len(ids) > 1],
            "near_repeat_method": "aligned 60-frame coarse tuples; report threshold >=0.90",
            "near_repeat_pairs": near_repeat_pairs(trajectory_samples),
        },
        "aggregate": {
            "assigned": 32, "eligible": len(games), "technical_failures": len(exclusions),
            "candidate_wins": wins, "candidate_losses": len(games) - wins,
            "candidate_draws": 0, "eligible_score": wins / len(games),
            "internal_timeouts": len(timeouts), "external_timeouts": sum(x["timed_out"] for x in exclusions),
            "candidate_wins_by_end": {
                "GAME": sum(g["candidate_won"] and g["game_end"] == "GAME" for g in games),
                "TIME": sum(g["candidate_won"] and g["game_end"] == "TIME" for g in games),
            },
            "candidate_win_ko_fraction": (
                sum(g["candidate_won"] and g["game_end"] == "GAME" for g in games) / wins
                if wins else None),
            "candidate_win_timeout_fraction": (
                sum(g["candidate_won"] and g["game_end"] == "TIME" for g in games) / wins
                if wins else None),
            "timeout_tiebreak_candidate_win_fraction": (
                sum(g["candidate_won"] for g in timeouts) / len(timeouts)
                if timeouts else None),
            "stock_margin_per_eligible_game": sum(g["candidate_stocks"] - g["opponent_stocks"] for g in games) / len(games),
            "trajectory_sensitivity": {
                "unique_exact_trajectories": len(trajectory_scores),
                "trajectory_weighted_wins": sum(trajectory_scores),
                "trajectory_weighted_losses": len(trajectory_scores) - sum(trajectory_scores),
                "trajectory_weighted_score": sum(trajectory_scores) / len(trajectory_scores),
                "max_exact_trajectory_multiplicity": max(map(len, by_trajectory.values())),
            },
            "local_top1_gate": False,
            "gate_reason": "strict N32 gate fails when any assigned row is technically ineligible",
        },
        "effective_hashes": plan["frozen_hashes"],
    }
    args.out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps(payload["aggregate"], sort_keys=True))


if __name__ == "__main__":
    main()
