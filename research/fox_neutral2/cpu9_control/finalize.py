"""Validate, sanitize and deterministically package the CPU9 control block."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import tempfile
import zipfile

STAGE_IDS = {"BATTLEFIELD": 31, "FINAL_DESTINATION": 32}
ZIP_TIME = (1980, 1, 1, 0, 0, 0)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stocks(game) -> dict[str, int]:
    return {str(port): int(data.leader.post.stocks[-1])
            for port, data in enumerate(game.frames.ports, start=1)}


def percents(game) -> dict[str, float]:
    return {str(port): float(data.leader.post.percent[-1])
            for port, data in enumerate(game.frames.ports, start=1)}


def winner(game) -> int | None:
    ports = [int(player.port) + 1 for player in game.end.players if player.placement == 0]
    return ports[0] if len(ports) == 1 else None


def frame_winner(final_stocks: dict[str, int], final_percents: dict[str, float]) -> int | None:
    best_stock = max(final_stocks.values())
    ports = [port for port, value in final_stocks.items() if value == best_stock]
    best_percent = min(final_percents[port] for port in ports)
    ports = [port for port in ports if final_percents[port] == best_percent]
    return int(ports[0]) if len(ports) == 1 else None


def validate_identity(game, cell: str) -> None:
    if len(game.start.players) != 2:
        raise ValueError(f"{cell}: expected two players")
    for player in game.start.players:
        if int(player.character) != 2:
            raise ValueError(f"{cell}: non-Fox player")
        if player.name_tag or player.netplay.name or player.netplay.code or player.netplay.suid:
            raise ValueError(f"{cell}: replay has player identity")
    for player in game.metadata.get("players", {}).values():
        if player.get("names", {}):
            raise ValueError(f"{cell}: metadata has player identity")


def zip_info(name: str) -> zipfile.ZipInfo:
    info = zipfile.ZipInfo(name, ZIP_TIME)
    info.compress_type = zipfile.ZIP_DEFLATED
    info.create_system = 3
    info.external_attr = 0o100644 << 16
    return info


def main() -> None:
    import peppi_py

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--prereg", type=Path, required=True)
    parser.add_argument("--prelaunch", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    prereg = json.loads(args.prereg.read_text())
    prelaunch = json.loads(args.prelaunch.read_text())
    if sha(args.prereg) != prelaunch["sha256"]["prereg.json"]:
        raise ValueError("prereg hash differs from prelaunch record")
    args.out_dir.mkdir(parents=True, exist_ok=False)

    rows: list[tuple[dict, Path]] = []
    for cell in prereg["cells"]:
        root = args.raw_root / "games" / cell["id"]
        replay_files = list((root / "replays").rglob("*.slp"))
        if len(replay_files) != 1:
            raise ValueError(f"{cell['id']}: expected one replay, got {len(replay_files)}")
        replay = replay_files[0]
        game = peppi_py.read_slippi(str(replay))
        result = json.loads((root / "result.json").read_text())
        metrics = json.loads((root / "candidate_metrics.json").read_text())
        if not game.end or game.end.method.name not in {"GAME", "TIME"}:
            raise ValueError(f"{cell['id']}: incomplete replay")
        if game.end.lras_initiator is not None:
            raise ValueError(f"{cell['id']}: LRAS replay")
        if int(game.start.stage) != STAGE_IDS[cell["stage"]] or game.start.timer != 480:
            raise ValueError(f"{cell['id']}: stage/timer differs")
        if not all(player.stocks == 4 for player in game.start.players):
            raise ValueError(f"{cell['id']}: stocks differ")
        if not all(player.ucf.dash_back.name == "UCF" and player.ucf.shield_drop.name == "UCF"
                   for player in game.start.players):
            raise ValueError(f"{cell['id']}: UCF differs")
        validate_identity(game, cell["id"])
        if (result["stage"] != cell["stage"] or
                result["candidate_port"] != cell["candidate_port"] or
                result["policy_seed"] != cell["policy_seed"] or
                result["slippi_port"] != cell["slippi_port"]):
            raise ValueError(f"{cell['id']}: result identity differs")
        if result["specs"][str(3 - cell["candidate_port"])] != "cpu:9":
            raise ValueError(f"{cell['id']}: opponent is not CPU9")
        if int(metrics.get("selected", 0)) < 1:
            raise ValueError(f"{cell['id']}: selector never acted")
        if int(metrics["frames"]) != len(game.frames.id) or int(result["result"]["frames"]) != len(game.frames.id):
            raise ValueError(f"{cell['id']}: frame counts differ")
        final_stocks, final_percents = stocks(game), percents(game)
        recorded = {str(port): int(value) for port, value in result["result"]["stocks"].items()}
        if final_stocks != recorded:
            raise ValueError(f"{cell['id']}: runner/replay stocks differ")
        replay_winner = winner(game)
        if replay_winner != frame_winner(final_stocks, final_percents):
            raise ValueError(f"{cell['id']}: placement/PostFrame winner differs")
        runner_winner = result["result"]["winner"]
        runner_winner = None if runner_winner is None else int(runner_winner)
        if runner_winner != replay_winner:
            raise ValueError(f"{cell['id']}: runner/replay winner differs")
        candidate_port = int(cell["candidate_port"])
        score = 0.5 if replay_winner is None else float(replay_winner == candidate_port)
        public = {
            "id": cell["id"], "stage": cell["stage"], "stage_id": STAGE_IDS[cell["stage"]],
            "candidate_port": candidate_port, "policy_seed": cell["policy_seed"],
            "ports": {str(candidate_port): "Faynt-10M-Arena + neutral2",
                      str(3 - candidate_port): "in-game CPU9"},
            "end_method": game.end.method.name, "lras_initiator": None,
            "frame_rows": len(game.frames.id), "last_frame": int(game.frames.id[-1]),
            "final_stocks": final_stocks, "final_percents": final_percents,
            "winner_port": replay_winner, "score": score,
            "game_random_seed_replay": int(game.start.random_seed),
            "selector": metrics,
            "rules": {"starting_stocks": 4, "timer_seconds": 480, "ucf": True},
            "source_sha256": {"result.json": sha(root / "result.json"),
                              "candidate_metrics.json": sha(root / "candidate_metrics.json")},
            "replay": {"member": f"neutral2_cpu9/{cell['id']}.slp",
                       "bytes": replay.stat().st_size, "sha256": sha(replay)},
        }
        rows.append((public, replay))

    attempt_replays = list((args.raw_root / "attempts").rglob("*.slp"))
    if attempt_replays:
        raise ValueError("pre-frame technical attempt unexpectedly has a replay")
    bundle = args.out_dir / "neutral2_vs_cpu9_dolphin.zip"
    with zipfile.ZipFile(bundle, "x", compression=zipfile.ZIP_DEFLATED,
                         compresslevel=9, strict_timestamps=True) as archive:
        for row, replay in sorted(rows, key=lambda item: item[0]["id"]):
            archive.writestr(zip_info(row["replay"]["member"]), replay.read_bytes(), compresslevel=9)
    manifest = {
        "schema": "fox_neutral2_cpu9_public_manifest.v1",
        "scope": "four descriptive control-positive Dolphin games; not a rating",
        "archive": {"file": bundle.name, "bytes": bundle.stat().st_size, "sha256": sha(bundle)},
        "source": {"prereg_sha256": sha(args.prereg), "prelaunch_hashes_sha256": sha(args.prelaunch)},
        "technical_attempts_excluded": [{"cell": "bf_p1", "type": "display_unavailable_before_connect",
                                          "in_game_frames": 0, "replay": False}],
        "games": [row for row, _ in sorted(rows, key=lambda item: item[0]["id"])],
        "aggregate": {
            "games": 4,
            "score": sum(row["score"] for row, _ in rows),
            "wins": sum(row["score"] == 1.0 for row, _ in rows),
            "draws": sum(row["score"] == 0.5 for row, _ in rows),
            "losses": sum(row["score"] == 0.0 for row, _ in rows),
            "candidate_stocks": sum(row["final_stocks"][str(row["candidate_port"])] for row, _ in rows),
            "opponent_stocks": sum(row["final_stocks"][str(3 - row["candidate_port"])] for row, _ in rows)
        },
        "privacy": "PASS: empty replay player identity fields; archive contains Slippi files only"
    }
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    with tempfile.TemporaryDirectory(prefix="neutral2-cpu9-verify-") as tmp:
        with zipfile.ZipFile(bundle) as archive:
            if set(archive.namelist()) != {row["replay"]["member"] for row, _ in rows}:
                raise ValueError("archive members differ")
            archive.extractall(tmp)
        for row, _ in rows:
            extracted = Path(tmp) / row["replay"]["member"]
            if sha(extracted) != row["replay"]["sha256"]:
                raise ValueError(f"{row['id']}: packaged replay differs")
            validate_identity(peppi_py.read_slippi(str(extracted)), row["id"])
    print(json.dumps(manifest["aggregate"], sort_keys=True))


if __name__ == "__main__":
    main()
