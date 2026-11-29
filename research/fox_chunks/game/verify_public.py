"""Verify a public Dolphin manifest/ZIP from a clean clone (no ISO or raw data)."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import tempfile
import zipfile


def sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def winner(game):
    ports = [int(player.port) + 1 for player in game.end.players if player.placement == 0]
    return ports[0] if len(ports) == 1 else None


def main() -> None:
    import peppi_py
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=Path, required=True)
    args = ap.parse_args()
    manifest = json.loads(args.manifest.read_text())
    archive_path = args.manifest.parent / manifest["archive"]["file"]
    raw = archive_path.read_bytes()
    if len(raw) != manifest["archive"]["bytes"] or sha_bytes(raw) != manifest["archive"]["sha256"]:
        raise ValueError("archive bytes/hash differ")
    expected = {game["replay"]["member"]: game for game in manifest["games"]}
    if len(expected) != len(manifest["games"]):
        raise ValueError("duplicate replay member")
    with tempfile.TemporaryDirectory(prefix="dolphin-public-verify-") as tmp:
        tmp_root = Path(tmp)
        with zipfile.ZipFile(archive_path) as archive:
            if set(archive.namelist()) != set(expected):
                raise ValueError("archive member set differs")
            for name in archive.namelist():
                posix = PurePosixPath(name)
                if posix.is_absolute() or ".." in posix.parts:
                    raise ValueError(f"unsafe member {name}")
                data = archive.read(name)
                row = expected[name]
                if len(data) != row["replay"]["bytes"] or sha_bytes(data) != row["replay"]["sha256"]:
                    raise ValueError(f"{name}: member bytes/hash differ")
                path = tmp_root / Path(*posix.parts)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
                game = peppi_py.read_slippi(str(path))
                if not game.end or game.end.method.name != row["end_method"] or game.end.lras_initiator is not None:
                    raise ValueError(f"{name}: end semantics differ")
                if int(game.start.stage) != row["stage_id"] or game.start.timer != row["rules"]["timer_seconds"]:
                    raise ValueError(f"{name}: stage/timer differ")
                if len(game.frames.id) != row["frame_rows"] or int(game.frames.id[-1]) != row["last_frame"]:
                    raise ValueError(f"{name}: frame extent differs")
                stocks = {str(port): int(data.leader.post.stocks[-1])
                          for port, data in enumerate(game.frames.ports, 1)}
                percents = {str(port): float(data.leader.post.percent[-1])
                            for port, data in enumerate(game.frames.ports, 1)}
                if stocks != row["final_stocks"] or any(abs(percents[p] - row["final_percents"][p]) > 1e-6 for p in percents):
                    raise ValueError(f"{name}: final PostFrame differs")
                if winner(game) != row["winner_port"]:
                    raise ValueError(f"{name}: placement winner differs")
                for player in game.start.players:
                    if (player.stocks != row["rules"]["starting_stocks"] or int(player.character) != 2 or
                            player.ucf.dash_back.name != "UCF" or player.ucf.shield_drop.name != "UCF" or
                            player.name_tag or player.netplay.name or player.netplay.code or player.netplay.suid):
                        raise ValueError(f"{name}: rules/character/privacy differ")
                if any(player.get("names", {}) for player in game.metadata.get("players", {}).values()):
                    raise ValueError(f"{name}: metadata identity present")
    print(json.dumps({"archive_sha256": manifest["archive"]["sha256"],
                      "games": len(expected), "hashes": "PASS", "semantic": "PASS",
                      "privacy": "PASS"}, sort_keys=True))


if __name__ == "__main__":
    main()
