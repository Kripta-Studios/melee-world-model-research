"""Validate the preregistered Phillip GM four-game block from raw replays."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


CELLS = {
    "bf_p1": ("bf_p1", 31, "BATTLEFIELD", 1, 52024),
    "bf_p2": ("bf_p2_retry3", 31, "BATTLEFIELD", 2, 52025),
    "fd_p1": ("fd_p1", 32, "FINAL_DESTINATION", 1, 52026),
    "fd_p2": ("fd_p2", 32, "FINAL_DESTINATION", 2, 52027),
}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def final_postframe_stocks(game) -> dict[int, int]:
    return {
        port: int(data.leader.post.stocks[-1])
        for port, data in enumerate(game.frames.ports, start=1)
    }


def unique_stock_winner(stocks: dict[int, int]) -> int | None:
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
    for cell, (directory, stage_id, stage, candidate_port, slippi_port) in CELLS.items():
        root = args.root / "games" / directory
        replays = list((root / "replays").rglob("*.slp"))
        if len(replays) != 1:
            raise ValueError(f"{cell}: expected exactly one replay, got {replays}")
        replay = replays[0]
        game = peppi_py.read_slippi(str(replay))
        result_path = root / "result.json"
        metrics_path = root / "candidate_metrics.json"
        result = json.loads(result_path.read_text())
        metrics = json.loads(metrics_path.read_text())

        assert game.end and game.end.method.name in {"GAME", "TIME"}
        assert game.end.lras_initiator is None
        assert int(game.start.stage) == stage_id and game.start.timer == 480
        assert all(player.stocks == 4 for player in game.start.players)
        assert all(
            player.ucf.dash_back.name == "UCF"
            and player.ucf.shield_drop.name == "UCF"
            for player in game.start.players
        )
        assert result["schema"] == "fox_neutral2_official_phillip_gm_game.v1"
        assert result["stage"] == (
            "BATTLEFIELD" if stage_id == 31 else "FINAL_DESTINATION"
        )
        assert result["candidate_port"] == candidate_port
        assert result["slippi_port"] == slippi_port
        assert result["policy_seed_faynt"] == 0
        assert result["mode"] == "fast"
        assert result["board_track"] == "realtime"
        assert result["game_track"] == "shared"
        assert all(stats["errors"] == 0 for stats in result["bot_stats"].values())
        assert metrics["frames"] == result["result"]["frames"] == len(game.frames.id)

        result_stocks = {
            int(port): int(value)
            for port, value in result["result"]["stocks"].items()
        }
        replay_stocks = final_postframe_stocks(game)
        assert replay_stocks == result_stocks, (
            f"{cell}: replay stocks {replay_stocks} != result {result_stocks}"
        )
        winner = int(result["result"]["winner"])
        stock_winner = unique_stock_winner(replay_stocks)
        if stock_winner is not None:
            assert winner == stock_winner, (
                f"{cell}: replay stock winner P{stock_winner} != result P{winner}"
            )

        candidate_won = winner == candidate_port
        candidate_stats = result["bot_stats"][str(candidate_port)]
        opponent_stats = result["bot_stats"][str(3 - candidate_port)]
        assert candidate_stats["info"]["neutral2"] is True
        assert candidate_stats["info"]["device"] == "cpu"
        assert opponent_stats["info"]["providers"] == ["CPUExecutionProvider"]
        assert opponent_stats["info"]["delay_frames"] == 21
        wall_seconds = float(result["result"]["seconds"])
        assert 0 < wall_seconds < 1500

        games.append({
            "id": f"neutral2_phillip_gm4_{cell}",
            "cell": cell,
            "opponent": "phillip:gm",
            "score": 1.0 if candidate_won else 0.0,
            "candidate_won": candidate_won,
            "stage": stage,
            "stage_short": "BF" if stage_id == 31 else "FD",
            "stage_name": result["stage"],
            "candidate_port": candidate_port,
            "policy_seed_faynt": 0,
            "slippi_port": slippi_port,
            "wall_seconds": wall_seconds,
            "process_timeout_seconds": 1500,
            "within_process_timeout": True,
            "game_end": game.end.method.name,
            "winner_verified": stock_winner == winner,
            "technical_failure": False,
            "last_frame": int(game.frames.id[-1]),
            "rows": len(game.frames.id),
            "candidate_stocks": replay_stocks[candidate_port],
            "opponent_stocks": replay_stocks[3 - candidate_port],
            "final_postframe_stocks": {
                str(port): value for port, value in replay_stocks.items()
            },
            "selector": metrics,
            "latency": {
                "candidate": candidate_stats["latency"],
                "opponent": opponent_stats["latency"],
            },
            "rules_from_replay": {
                "starting_stocks": [player.stocks for player in game.start.players],
                "timer_seconds": game.start.timer,
                "stage_id": int(game.start.stage),
                "random_seed": int(game.start.random_seed),
                "ucf": [
                    {
                        "dash_back": player.ucf.dash_back.name,
                        "shield_drop": player.ucf.shield_drop.name,
                    }
                    for player in game.start.players
                ],
                "lras_initiator": None,
            },
            "artifacts": {
                "replay": {
                    "path": str(replay),
                    "bytes": replay.stat().st_size,
                    "sha256": digest(replay),
                },
                "result.json": digest(result_path),
                "candidate_metrics.json": digest(metrics_path),
                "run.log": digest(args.root / "games" / f"{directory}.log"),
            },
        })

    parity = args.root / "technical_parity.json"
    runtime = args.root / "runtime"
    technical_attempts = []
    for name, cause in (
        ("bf_p2", "WSL disk-full/EIO incident; no replay or result produced"),
        ("bf_p2_retry1", "launch configuration error: runtime absent from PYTHONPATH"),
        ("bf_p2_retry2", "launch configuration error: DISPLAY not inherited"),
    ):
        log = args.root / "games" / f"{name}.log"
        technical_attempts.append({
            "id": f"neutral2_phillip_gm4_{name}_technical",
            "cell": "bf_p2",
            "technical_failure": True,
            "counted": False,
            "cause": cause,
            "replay_present": (args.root / "games" / name / "replays").exists(),
            "result_present": (args.root / "games" / name / "result.json").exists(),
            "log": {
                "path": str(log),
                "bytes": log.stat().st_size,
                "sha256": digest(log),
            },
        })

    payload = {
        "schema": "fox_neutral2_official_phillip_gm4_manifest.v1",
        "scope": "local official-compatible evidence; not registration or publication",
        "opponent": "phillip:gm",
        "games": games,
        "aggregate": {
            "candidate_wins": sum(game["candidate_won"] for game in games),
            "candidate_losses": sum(not game["candidate_won"] for game in games),
            "candidate_stocks": sum(game["candidate_stocks"] for game in games),
            "opponent_stocks": sum(game["opponent_stocks"] for game in games),
            "timeouts": sum(game["game_end"] == "TIME" for game in games),
            "all_within_1500_seconds": all(
                game["within_process_timeout"] for game in games
            ),
            "selector_frames": sum(game["selector"]["frames"] for game in games),
            "selector_selected": sum(game["selector"]["selected"] for game in games),
        },
        "technical_attempts_excluded": technical_attempts,
        "effective_hashes": {
            "melee_llm_revision": "ef8ff4ac180722a63bc623c90b3e0f57395bb0d6",
            "runtime_bots_init.py": digest(runtime / "melee_llm/bots/__init__.py"),
            "runtime_bot_faynt.py": digest(runtime / "melee_llm/bots/bot_faynt.py"),
            "technical_parity.json": digest(parity),
            "selector": digest(args.repo / "ops/mac/faynt_neutral2_override.py"),
            "installer": digest(
                args.repo / "ops/mac/install_faynt_dolphin_neutral2.py"
            ),
            "run_game.py": digest(
                args.repo / "research/fox_neutral2/official_phillip_gm4/run_game.py"
            ),
            "validate_block.py": digest(
                args.repo
                / "research/fox_neutral2/official_phillip_gm4/validate_block.py"
            ),
            "phillip_gm.onnx": digest(
                Path("/home/alvaro/projects/ai/weights/phillip/gm.onnx")
            ),
            "model.safetensors": digest(
                Path(
                    "/home/alvaro/projects/ai/melee-llm/vendor/Faynt-Tournament/"
                    "weights/Faynt-10M-Arena/model.safetensors"
                )
            ),
        },
        "technical_parity": json.loads(parity.read_text()),
    }
    args.out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps(payload["aggregate"], sort_keys=True))


if __name__ == "__main__":
    main()
