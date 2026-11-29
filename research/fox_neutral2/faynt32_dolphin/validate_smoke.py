"""Independently validate one accepted game before resuming the cohort."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import peppi_py

from validate_campaign import (
    STAGE_IDS,
    digest,
    final_postframe,
    replay_placement_winner,
    tiebreak_winner,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--game-id", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    expected = next(row for row in plan["schedule"] if row["id"] == args.game_id)
    game_root = args.root / "games" / expected["id"]
    accepted = json.loads((game_root / "accepted_attempt.json").read_text())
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
    result_stocks = {int(port): int(value)
                     for port, value in result["result"]["stocks"].items()}
    assert {port: row["stocks"] for port, row in state.items()} == result_stocks
    winner = int(result["result"]["winner"])
    assert winner == replay_placement_winner(game)
    assert tiebreak_winner(
        {port: row["stocks"] for port, row in state.items()},
        {port: row["percent"] for port, row in state.items()},
    ) == winner
    payload = {
        "accepted_attempt": accepted["attempt"],
        "candidate_won": winner == expected["candidate_port"],
        "score": 1.0 if winner == expected["candidate_port"] else 0.0,
        "final_postframe": {str(port): row for port, row in state.items()},
        "game_end": game.end.method.name,
        "game_id": expected["id"],
        "game_random_seed_replay": int(game.start.random_seed),
        "last_frame": int(game.frames.id[-1]),
        "policy_seed": 0,
        "replay_bytes": replay.stat().st_size,
        "replay_sha256": digest(replay),
        "rows": len(game.frames.id),
        "winner_port": winner,
        "winner_verified_from_replay_placement": True,
    }
    args.out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps(payload, sort_keys=True))


if __name__ == "__main__":
    main()
