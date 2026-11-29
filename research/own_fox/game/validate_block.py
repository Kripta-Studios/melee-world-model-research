"""Validate all preregistered games from Slippi and emit the scored manifest."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def final_stocks(game) -> dict[int, int]:
    return {port: int(data.leader.post.stocks[-1])
            for port, data in enumerate(game.frames.ports, start=1)}


def final_percents(game) -> dict[int, float]:
    return {port: float(data.leader.post.percent[-1])
            for port, data in enumerate(game.frames.ports, start=1)}


def placement_winner(game) -> int | None:
    winners = [int(player.port) + 1 for player in game.end.players
               if player.placement == 0]
    return winners[0] if len(winners) == 1 else None


def postframe_winner(stocks: dict[int, int], percents: dict[int, float]) -> int | None:
    best_stocks = max(stocks.values())
    ports = [port for port, value in stocks.items() if value == best_stocks]
    best_percent = min(percents[port] for port in ports)
    ports = [port for port in ports if percents[port] == best_percent]
    return ports[0] if len(ports) == 1 else None


def main() -> None:
    import peppi_py

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--prereg", type=Path, required=True)
    ap.add_argument("--preflight", type=Path, required=True)
    ap.add_argument("--smoke", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    prereg = json.loads(args.prereg.read_text())
    checkpoint_sha = json.loads(args.preflight.read_text())["checkpoint"]["sha256"]
    attempts = [json.loads(x) for x in (args.root / "attempts.jsonl").read_text().splitlines() if x]
    if len(attempts) != len(prereg["cells"]) or any(x["status"] != "complete" for x in attempts):
        raise ValueError("attempt ledger is not eight complete, non-rerolled cells")
    if [x["cell"] for x in attempts] != [x["id"] for x in prereg["cells"]]:
        raise ValueError("attempt order differs from preregistration")

    rows = []
    for cell in prereg["cells"]:
        root = args.root / "games" / cell["id"]
        replays = list((root / "replays").rglob("*.slp"))
        if len(replays) != 1:
            raise ValueError(f"{cell['id']}: expected one replay, got {replays}")
        replay = replays[0]
        game = peppi_py.read_slippi(str(replay))
        result = json.loads((root / "result.json").read_text())
        if result["checkpoint_sha256"] != checkpoint_sha:
            raise ValueError(f"{cell['id']}: checkpoint hash changed")
        if result["effective_checkpoint"]["sha256"] != checkpoint_sha or not result["effective_checkpoint"]["samefile_as_argument"]:
            raise ValueError(f"{cell['id']}: runtime did not load the pinned checkpoint")
        if not game.end or game.end.method.name not in {"GAME", "TIME"}:
            raise ValueError(f"{cell['id']}: replay is incomplete")
        if game.end.lras_initiator is not None:
            raise ValueError(f"{cell['id']}: LRAS is ineligible")
        stage_id = 31 if cell["stage"] == "BATTLEFIELD" else 32
        if int(game.start.stage) != stage_id or game.start.timer != 480:
            raise ValueError(f"{cell['id']}: wrong stage/timer")
        if not all(p.stocks == 4 for p in game.start.players):
            raise ValueError(f"{cell['id']}: wrong starting stocks")
        if len(game.start.players) != 2:
            raise ValueError(f"{cell['id']}: expected exactly two players")
        replay_ports = {int(player.port) + 1 for player in game.start.players}
        if replay_ports != {1, 2}:
            raise ValueError(f"{cell['id']}: unexpected replay ports {replay_ports}")
        if not all(int(player.character) == 2 for player in game.start.players):
            raise ValueError(f"{cell['id']}: both players must be Fox")
        if not all(p.ucf.dash_back.name == "UCF" and p.ucf.shield_drop.name == "UCF"
                   for p in game.start.players):
            raise ValueError(f"{cell['id']}: UCF disabled")
        stocks = final_stocks(game)
        percents = final_percents(game)
        recorded = {int(k): int(v) for k, v in result["result"]["stocks"].items()}
        if stocks != recorded:
            raise ValueError(f"{cell['id']}: replay stocks {stocks} != runner {recorded}")
        candidate = cell["candidate_port"]
        runner_winner = result["result"]["winner"]
        runner_winner = None if runner_winner is None else int(runner_winner)
        replay_winner = placement_winner(game)
        frame_winner = postframe_winner(stocks, percents)
        if replay_winner != frame_winner:
            raise ValueError(f"{cell['id']}: placement winner {replay_winner} != PostFrame winner {frame_winner}")
        if runner_winner != replay_winner:
            raise ValueError(f"{cell['id']}: runner winner {runner_winner} != replay winner {replay_winner}")
        score = 0.5 if replay_winner is None else float(replay_winner == candidate)
        wall = float(result["result"]["seconds"])
        frames = int(result["result"]["frames"])
        rows.append({
            "cell": cell["id"], "opponent": cell["opponent"], "stage": cell["stage"],
            "candidate_port": candidate, "candidate_seed": cell["candidate_seed"],
            "opponent_seed": cell["opponent_seed"], "slippi_port": cell["slippi_port"],
            "score": score, "candidate_stocks": stocks[candidate],
            "opponent_stocks": stocks[3 - candidate], "game_end": game.end.method.name,
            "winner_port": replay_winner,
            "winner_verified_from_replay_placement": True,
            "winner_verified_from_final_postframe": True,
            "frames": frames, "wall_seconds": wall,
            "game_frames_per_second": round(frames / wall, 3),
            "candidate_latency": result["candidate_latency"],
            "candidate_errors": result["candidate_errors"],
            "effective_checkpoint": {
                "sha256": result["effective_checkpoint"]["sha256"],
                "samefile_as_pinned_argument": result["effective_checkpoint"]["samefile_as_argument"],
            },
            "bot_runtime": "existing local WSL Python 3.12 environment with Torch/libmelee; path withheld",
            "iso_sha256": result["iso_sha256"],
            "runtime_sha256": result["runtime_sha256"],
            "faynt_artifacts": result["faynt_artifacts"],
            "last_postframe_stocks": {str(k): v for k, v in stocks.items()},
            "last_postframe_percents": {str(k): v for k, v in percents.items()},
            "replay": {"path": replay.relative_to(args.root).as_posix(), "bytes": replay.stat().st_size,
                       "sha256": digest(replay)},
            "result_sha256": digest(root / "result.json"),
            "rules": {"stage_id": stage_id, "timer_seconds": 480, "stocks": 4,
                      "ucf": True, "lras_initiator": None},
        })

    by_opponent = {}
    for opponent in dict.fromkeys(x["opponent"] for x in rows):
        r = [x for x in rows if x["opponent"] == opponent]
        by_opponent[opponent] = {
            "games": len(r), "score": sum(x["score"] for x in r),
            "wins": sum(x["score"] == 1 for x in r),
            "draws": sum(x["score"] == .5 for x in r),
            "losses": sum(x["score"] == 0 for x in r),
            "candidate_stocks": sum(x["candidate_stocks"] for x in r),
            "opponent_stocks": sum(x["opponent_stocks"] for x in r),
            "mean_stock_margin": sum(x["candidate_stocks"] - x["opponent_stocks"] for x in r) / len(r),
        }
    payload = {
        "schema": "own_fox_game_manifest.v1",
        "scope": prereg["scope"],
        "checkpoint_sha256": checkpoint_sha,
        "prereg_sha256": digest(args.prereg),
        "preflight_sha256": digest(args.preflight),
        "smoke_sha256": digest(args.smoke),
        "attempts_sha256": digest(args.root / "attempts.jsonl"),
        "games": rows,
        "aggregate": by_opponent,
        "limitations": [
            "four games per opponent are descriptive and do not estimate stable strength",
            "Dolphin fast uses blocking input, so slow inference reduces wall-clock throughput instead of dropping decisions",
            "the policy observes raw Slippi fields and both players' prior controller states; it has no future-state or rollback access",
            "CPU 9 is deterministic enough for repeated trajectories to be possible; cells differ by stage, port and policy seed",
            "this is not an official Melee Bench rating"
        ],
    }
    args.out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps(payload["aggregate"], sort_keys=True))


if __name__ == "__main__":
    main()
