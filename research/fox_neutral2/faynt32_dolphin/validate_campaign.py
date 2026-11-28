"""Validate all 32 Dolphin replays from independent PostFrame evidence."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, stdev


STAGE_IDS = {"BATTLEFIELD": 31, "FINAL_DESTINATION": 32}
T_ONE_SIDED_95_DF31 = 1.695518783295184


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rng_duplicate_groups(games):
    groups = defaultdict(list)
    for game in games:
        groups[int(game["game_random_seed_replay"])].append(game["id"])
    return [{"random_seed": seed, "game_ids": sorted(ids), "count": len(ids)}
            for seed, ids in sorted(groups.items()) if len(ids) > 1]


def tiebreak_winner(stocks, percents):
    best_stocks = max(stocks.values())
    ports = [port for port, value in stocks.items() if value == best_stocks]
    if len(ports) == 1:
        return ports[0]
    best_percent = min(percents[port] for port in ports)
    ports = [port for port in ports if percents[port] == best_percent]
    return ports[0] if len(ports) == 1 else None


def strength_gate(lower_95_one_sided, stock_margin, cell_wins):
    return (lower_95_one_sided > 0.5 and stock_margin > 0
            and min(cell_wins.values()) >= 3)


def final_postframe(game):
    return {
        port: {
            "stocks": int(data.leader.post.stocks[-1]),
            "percent": float(data.leader.post.percent[-1]),
        }
        for port, data in enumerate(game.frames.ports, start=1)
    }


def replay_placement_winner(game):
    winners = [int(player.port) + 1 for player in game.end.players if player.placement == 0]
    return winners[0] if len(winners) == 1 else None


def main() -> None:
    import peppi_py

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    games = []
    for expected in plan["schedule"]:
        game_root = args.root / "games" / expected["id"]
        accepted = json.loads((game_root / "accepted_attempt.json").read_text())
        attempt = game_root / accepted["directory"]
        replays = list((attempt / "replays").rglob("*.slp"))
        if len(replays) != 1:
            raise ValueError(f"{expected['id']}: expected one replay, got {replays}")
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
        assert all(player.ucf.dash_back.name == "UCF"
                   and player.ucf.shield_drop.name == "UCF" for player in game.start.players)
        assert metrics["frames"] == result["result"]["frames"] == len(game.frames.id)
        state = final_postframe(game)
        result_stocks = {int(port): int(value)
                         for port, value in result["result"]["stocks"].items()}
        assert {port: row["stocks"] for port, row in state.items()} == result_stocks
        result_winner = int(result["result"]["winner"])
        placement_winner = replay_placement_winner(game)
        assert result_winner == placement_winner
        if game.end.method.name == "TIME":
            assert int(game.frames.id[-1]) == 28800
            assert tiebreak_winner(
                {p: s["stocks"] for p, s in state.items()},
                {p: s["percent"] for p, s in state.items()}) == result_winner
        else:
            assert int(game.frames.id[-1]) <= 28800
            assert tiebreak_winner(
                {p: s["stocks"] for p, s in state.items()},
                {p: s["percent"] for p, s in state.items()}) == result_winner
        candidate_port = expected["candidate_port"]
        opponent_port = 3 - candidate_port
        games.append({
            "id": expected["id"], "repetition": expected["repetition"],
            "stage": expected["stage"], "candidate_port": candidate_port,
            "slippi_port": expected["slippi_port"], "policy_seed": 0,
            "game_random_seed_replay": int(game.start.random_seed),
            "game_end": game.end.method.name,
            "last_frame": int(game.frames.id[-1]), "rows": len(game.frames.id),
            "candidate_won": result_winner == candidate_port,
            "candidate_stocks": state[candidate_port]["stocks"],
            "opponent_stocks": state[opponent_port]["stocks"],
            "candidate_percent": state[candidate_port]["percent"],
            "opponent_percent": state[opponent_port]["percent"],
            "final_postframe": {str(k): v for k, v in state.items()},
            "winner_port": result_winner,
            "winner_verified_from_replay_placement": result_winner == placement_winner,
            "timeout_tiebreak_verified": game.end.method.name != "TIME" or
                                        tiebreak_winner(
                                            {p: s["stocks"] for p, s in state.items()},
                                            {p: s["percent"] for p, s in state.items()}) == result_winner,
            "selector": metrics,
            "attempt": accepted,
            "artifacts": {
                "replay": {"path": str(replay.relative_to(args.root)),
                           "bytes": replay.stat().st_size, "sha256": digest(replay)},
                "result.json": digest(attempt / "result.json"),
                "candidate_metrics.json": digest(attempt / "candidate_metrics.json"),
                "run.log": digest(attempt / "run.log"),
            },
        })

    if len(games) != 32:
        raise ValueError(f"expected 32 accepted games, got {len(games)}")
    cell_counts = Counter((g["stage"], g["candidate_port"]) for g in games)
    assert set(cell_counts.values()) == {8} and len(cell_counts) == 4
    scores = [float(g["candidate_won"]) for g in games]
    score = mean(scores)
    se = stdev(scores) / math.sqrt(len(scores))
    lower = score - T_ONE_SIDED_95_DF31 * se
    margin = mean(g["candidate_stocks"] - g["opponent_stocks"] for g in games)
    cell_wins = {f"{stage}/P{port}": sum(g["candidate_won"] for g in games
                 if (g["stage"], g["candidate_port"]) == (stage, port))
                 for stage, port in sorted(cell_counts)}
    duplicate_groups = rng_duplicate_groups(games)
    attempts = [json.loads(path.read_text()) for path in sorted(
        (args.root / "games").glob("*/attempts.json"))]
    payload = {
        "schema": "fox_neutral2_faynt32_dolphin_manifest.v1",
        "scope": "prospective local #1 confirmation; all complete games included",
        "games": games,
        "attempt_records": attempts,
        "rng": {
            "policy_seed": 0,
            "policy_seed_source": "implicit Faynt default",
            "unique_game_random_seeds": len({g["game_random_seed_replay"] for g in games}),
            "duplicate_groups": duplicate_groups,
            "duplicates_excluded": 0,
        },
        "aggregate": {
            "games": 32, "candidate_wins": sum(scores),
            "candidate_losses": 32 - sum(scores), "score": score,
            "lower_95_one_sided_t": lower, "stock_margin_per_game": margin,
            "timeouts": sum(g["game_end"] == "TIME" for g in games),
            "cell_wins": cell_wins,
            "selector_frames": sum(g["selector"]["frames"] for g in games),
            "selector_selected": sum(g["selector"]["selected"] for g in games),
            "local_top1_gate": strength_gate(lower, margin, cell_wins),
        },
        "effective_hashes": plan["frozen_hashes"],
    }
    args.out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps(payload["aggregate"], sort_keys=True))


if __name__ == "__main__":
    main()

