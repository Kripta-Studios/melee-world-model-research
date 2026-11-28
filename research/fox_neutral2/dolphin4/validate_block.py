"""Validate the frozen four-game block from replay evidence and emit a manifest."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

CELLS = {
    "bf_p1": (31, 1, 20261201, 52020),
    "bf_p2": (31, 2, 20261202, 52021),
    "fd_p1": (32, 1, 20261203, 52022),
    "fd_p2": (32, 2, 20261204, 52023),
}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def final_postframe_stocks(game) -> dict[int, int]:
    """Read P1/P2 stocks from the last replay PostFrame, independently of runner output."""
    return {port: int(data.leader.post.stocks[-1])
            for port, data in enumerate(game.frames.ports, start=1)}


def unique_stock_winner(stocks: dict[int, int]) -> int | None:
    """Return the sole maximum-stock port, or None when stocks do not decide."""
    best = max(stocks.values())
    ports = [port for port, value in stocks.items() if value == best]
    return ports[0] if len(ports) == 1 else None


def main() -> None:
    import peppi_py

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    games = []
    for cell, (stage, candidate_port, policy_seed, slippi_port) in CELLS.items():
        root = args.root / "games" / cell
        replays = list((root / "replays").rglob("*.slp"))
        if len(replays) != 1:
            raise ValueError(f"{cell}: expected one replay, got {replays}")
        replay = replays[0]
        game = peppi_py.read_slippi(str(replay))
        result = json.loads((root / "result.json").read_text())
        metrics = json.loads((root / "candidate_metrics.json").read_text())
        assert game.end and game.end.method.name in {"GAME", "TIME"}
        assert game.end.lras_initiator is None
        assert int(game.start.stage) == stage and game.start.timer == 480
        assert all(player.stocks == 4 for player in game.start.players)
        assert all(player.ucf.dash_back.name == "UCF"
                   and player.ucf.shield_drop.name == "UCF" for player in game.start.players)
        assert result["candidate_port"] == candidate_port
        assert result["seed"] == policy_seed and result["slippi_port"] == slippi_port
        assert metrics["frames"] == result["result"]["frames"] == len(game.frames.id)
        result_stocks = {int(port): int(value)
                         for port, value in result["result"]["stocks"].items()}
        postframe_stocks = final_postframe_stocks(game)
        assert postframe_stocks == result_stocks, (
            f"{cell}: final PostFrame stocks {postframe_stocks} != result {result_stocks}")
        winner = int(result["result"]["winner"])
        stock_winner = unique_stock_winner(postframe_stocks)
        if stock_winner is not None:
            assert winner == stock_winner, (
                f"{cell}: unique stock winner P{stock_winner} != result winner P{winner}")
        candidate_stocks = postframe_stocks[candidate_port]
        opponent_stocks = postframe_stocks[3 - candidate_port]
        games.append({
            "cell": cell,
            "stage": "BATTLEFIELD" if stage == 31 else "FINAL_DESTINATION",
            "candidate_port": candidate_port,
            "policy_seed_faynt": policy_seed,
            "game_random_seed_replay": int(game.start.random_seed),
            "slippi_port": slippi_port,
            "game_end": game.end.method.name,
            "timeout": game.end.method.name == "TIME",
            "last_frame": int(game.frames.id[-1]),
            "rows": len(game.frames.id),
            "candidate_stocks": candidate_stocks,
            "opponent_stocks": opponent_stocks,
            "candidate_won": winner == candidate_port,
            "final_postframe_stocks": {str(port): value
                                       for port, value in postframe_stocks.items()},
            "winner_verified_from_unique_stocks": stock_winner == winner,
            "wall_seconds": result["result"]["seconds"],
            "selector": metrics,
            "rules_from_replay": {
                "stocks": [player.stocks for player in game.start.players],
                "timer_seconds": game.start.timer,
                "ucf": [
                    {"dash_back": player.ucf.dash_back.name,
                     "shield_drop": player.ucf.shield_drop.name}
                    for player in game.start.players
                ],
                "stage_id": int(game.start.stage),
                "lras_initiator": None,
            },
            "artifacts": {
                "replay": {"path": str(replay), "bytes": replay.stat().st_size,
                           "sha256": digest(replay)},
                "result.json": digest(root / "result.json"),
                "candidate_metrics.json": digest(root / "candidate_metrics.json"),
                "run.log": digest(args.root / "games" / f"{cell}.log"),
            },
        })

    parity = args.root / "technical_parity.json"
    runtime = args.root / "runtime"
    payload = {
        "schema": "fox_neutral2_dolphin4_manifest.v1",
        "scope": "local bounded Dolphin evidence; not official rating",
        "games": games,
        "aggregate": {
            "candidate_wins": sum(game["candidate_won"] for game in games),
            "candidate_losses": sum(not game["candidate_won"] for game in games),
            "candidate_stocks": sum(game["candidate_stocks"] for game in games),
            "opponent_stocks": sum(game["opponent_stocks"] for game in games),
            "stock_margin_per_game": sum(
                game["candidate_stocks"] - game["opponent_stocks"] for game in games) / 4,
            "timeouts": sum(game["timeout"] for game in games),
            "selector_frames": sum(game["selector"]["frames"] for game in games),
            "selector_selected": sum(game["selector"]["selected"] for game in games),
        },
        "effective_hashes": {
            "melee_llm_revision": "ef8ff4ac180722a63bc623c90b3e0f57395bb0d6",
            "runtime_bots_init.py": digest(runtime / "melee_llm/bots/__init__.py"),
            "runtime_bot_faynt.py": digest(runtime / "melee_llm/bots/bot_faynt.py"),
            "technical_parity.json": digest(parity),
            "selector": digest(args.repo / "ops/mac/faynt_neutral2_override.py"),
            "installer": digest(args.repo / "ops/mac/install_faynt_dolphin_neutral2.py"),
            "run_game.py": digest(args.repo / "research/fox_neutral2/dolphin4/run_game.py"),
            "validate_block.py": digest(
                args.repo / "research/fox_neutral2/dolphin4/validate_block.py"),
            "model.safetensors": digest(
                Path("/home/alvaro/projects/ai/melee-llm/vendor/Faynt-Tournament/weights/"
                     "Faynt-10M-Arena/model.safetensors")),
        },
        "technical_parity": json.loads(parity.read_text()),
    }
    args.out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps(payload["aggregate"], sort_keys=True))


if __name__ == "__main__":
    main()
