#!/usr/bin/env python3
"""Verify published replay archives, with optional semantic Slippi checks."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import tempfile
import zipfile


HERE = Path(__file__).resolve().parent


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def verify_bytes(manifest: dict, base_dir: Path = HERE) -> dict[tuple[str, str], bytes]:
    payloads: dict[tuple[str, str], bytes] = {}
    declared_games = {game["id"] for game in manifest["games"]}
    require(len(declared_games) == len(manifest["games"]), "duplicate game ids")
    member_games: set[str] = set()
    for archive in manifest["archives"]:
        archive_path = base_dir / archive["file"]
        raw = archive_path.read_bytes()
        require(len(raw) == archive["bytes"], f"{archive_path}: byte count differs")
        require(sha256(raw) == archive["sha256"], f"{archive_path}: SHA-256 differs")
        source = archive.get("source_manifest")
        if source and source.get("path"):
            source_path = base_dir / source["path"]
            require(sha256(source_path.read_bytes()) == source["sha256"],
                    f"{source_path}: source manifest SHA-256 differs")
        expected = {member["path"]: member for member in archive["members"]}
        require(len(expected) == len(archive["members"]),
                f"{archive_path}: duplicate declared members")
        with zipfile.ZipFile(archive_path) as bundle:
            names = bundle.namelist()
            require(len(names) == len(set(names)), f"{archive_path}: duplicate members")
            require(set(names) == set(expected), f"{archive_path}: unexpected member set")
            for name in names:
                posix = PurePosixPath(name)
                require(not posix.is_absolute() and ".." not in posix.parts,
                        f"{archive_path}: unsafe member {name!r}")
                data = bundle.read(name)
                item = expected[name]
                require(len(data) == item["bytes"], f"{name}: byte count differs")
                require(sha256(data) == item["sha256"], f"{name}: SHA-256 differs")
                payloads[(archive["file"], name)] = data
                member_games.add(item["game"])
    require(member_games == declared_games, "archive/game manifest mapping differs")
    require({(game["archive"], game["member"]) for game in manifest["games"]}
            == set(payloads), "game entries do not map exactly to archive members")
    return payloads


def final_stocks(game) -> dict[str, int]:
    return {str(port): int(data.leader.post.stocks[-1])
            for port, data in enumerate(game.frames.ports, start=1)}


def final_percents(game) -> dict[str, float]:
    return {str(port): float(data.leader.post.percent[-1])
            for port, data in enumerate(game.frames.ports, start=1)}


def placement_winner(game) -> int | None:
    winners = [int(player.port) + 1 for player in game.end.players
               if player.placement == 0]
    return winners[0] if len(winners) == 1 else None


def postframe_winner(stocks: dict[str, int], percents: dict[str, float]) -> int | None:
    best_stocks = max(stocks.values())
    ports = [port for port, value in stocks.items() if value == best_stocks]
    best_percent = min(percents[port] for port in ports)
    ports = [port for port in ports if percents[port] == best_percent]
    return int(ports[0]) if len(ports) == 1 else None


def verify_semantics(manifest: dict, payloads: dict[tuple[str, str], bytes]) -> None:
    try:
        import peppi_py
    except ImportError as error:
        raise RuntimeError("semantic verification requires `pip install peppi-py`") from error

    with tempfile.TemporaryDirectory(prefix="fox-neutral2-replays-") as tmp:
        tmp_root = Path(tmp)
        for expected in manifest["games"]:
            data = payloads[(expected["archive"], expected["member"])]
            replay_path = tmp_root / expected["member"]
            replay_path.parent.mkdir(parents=True, exist_ok=True)
            replay_path.write_bytes(data)
            game = peppi_py.read_slippi(str(replay_path))

            require(game.end is not None, f"{expected['id']}: missing Game End")
            require(game.end.method.name == expected["end_method"],
                    f"{expected['id']}: end method differs")
            require(game.end.lras_initiator is expected["lras_initiator"],
                    f"{expected['id']}: LRAS differs")
            require(int(game.start.stage) == expected["stage_id"],
                    f"{expected['id']}: stage differs")
            require(game.start.timer == expected["rules"]["timer_seconds"],
                    f"{expected['id']}: timer differs")
            require(len(game.frames.id) == expected["frame_rows"],
                    f"{expected['id']}: frame count differs")
            require(int(game.frames.id[-1]) == expected["last_frame"],
                    f"{expected['id']}: last frame differs")
            require(final_stocks(game) == expected["final_stocks"],
                    f"{expected['id']}: final stocks differ")
            if "final_percents" in expected:
                actual_percents = final_percents(game)
                require(all(abs(actual_percents[port] - float(value)) <= 1e-6
                            for port, value in expected["final_percents"].items()),
                        f"{expected['id']}: final percents differ")
            if "winner_port" in expected:
                require(placement_winner(game) == expected["winner_port"],
                        f"{expected['id']}: replay placement winner differs")
                require(postframe_winner(final_stocks(game), final_percents(game))
                        == expected["winner_port"],
                        f"{expected['id']}: post-frame winner/draw differs")

            players = game.start.players
            require(len(players) == 2, f"{expected['id']}: expected two players")
            for player in players:
                require(player.stocks == expected["rules"]["starting_stocks"],
                        f"{expected['id']}: starting stocks differ")
                require(int(player.character) == 2, f"{expected['id']}: player is not Fox")
                require(player.ucf.dash_back.name == "UCF"
                        and player.ucf.shield_drop.name == "UCF",
                        f"{expected['id']}: UCF differs")
                require(player.name_tag == "", f"{expected['id']}: non-empty name tag")
                require(player.netplay.name == "" and player.netplay.code == ""
                        and player.netplay.suid == "",
                        f"{expected['id']}: replay contains a player identifier")
            for player in game.metadata.get("players", {}).values():
                require(player.get("names", {}) == {},
                        f"{expected['id']}: metadata contains a player identifier")

            stocks = expected["final_stocks"]
            candidate = stocks[str(expected["candidate_port"])]
            opponent = stocks[str(3 - expected["candidate_port"])]
            if "score" in expected:
                winner = expected.get("winner_port")
                derived = (0.5 if winner is None else
                           1.0 if winner == expected["candidate_port"] else 0.0)
                require(float(expected["score"]) == derived,
                        f"{expected['id']}: candidate score differs")
            else:
                require((candidate > opponent) == expected["candidate_won"],
                        f"{expected['id']}: candidate outcome differs")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=HERE / "manifest.json")
    parser.add_argument("--semantic", action="store_true",
                        help="also parse each replay with peppi-py")
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    payloads = verify_bytes(manifest, args.manifest.resolve().parent)
    if args.semantic:
        verify_semantics(manifest, payloads)
    print(json.dumps({
        "archives": len(manifest["archives"]),
        "games": len(manifest["games"]),
        "hashes": "PASS",
        "semantic": "PASS" if args.semantic else "NOT_REQUESTED",
    }, sort_keys=True))


if __name__ == "__main__":
    main()
