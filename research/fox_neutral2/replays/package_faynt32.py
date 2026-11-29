#!/usr/bin/env python3
"""Validate and deterministically package the completed Faynt N32 campaign."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import math
import tempfile
import zipfile

from verify import final_percents, final_stocks, placement_winner, postframe_winner, require
from verify import verify_bytes, verify_semantics


ARCHIVE_NAME = "neutral2_vs_faynt_n32_dolphin.zip"
EXPECTED_ASSIGNED_ROWS = 32
MAX_ARCHIVE_BYTES = 100_000_000
STAGE_IDS = {"BATTLEFIELD": 31, "FINAL_DESTINATION": 32}
ZIP_TIME = (1980, 1, 1, 0, 0, 0)


def digest_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def digest_path(path: Path) -> str:
    return digest_bytes(path.read_bytes())


def safe_source(root: Path, relative: str) -> Path:
    posix = PurePosixPath(relative)
    require(not posix.is_absolute() and ".." not in posix.parts,
            f"unsafe replay path in campaign manifest: {relative!r}")
    root = root.resolve()
    path = (root / Path(*posix.parts)).resolve()
    require(path.is_relative_to(root), f"replay escapes campaign root: {relative!r}")
    return path


def expected_score(winner: int | None, candidate_port: int) -> float:
    return 0.5 if winner is None else 1.0 if winner == candidate_port else 0.0


def campaign_partition(campaign: dict) -> tuple[list[dict], list[dict], list[dict]]:
    assigned = campaign.get("assigned_rows", [])
    games = campaign.get("games", [])
    exclusions = campaign.get("exclusions", [])
    require(len(assigned) == EXPECTED_ASSIGNED_ROWS,
            f"expected {EXPECTED_ASSIGNED_ROWS} assigned rows, got {len(assigned)}")
    assigned_ids = [row["id"] for row in assigned]
    require(len(set(assigned_ids)) == EXPECTED_ASSIGNED_ROWS,
            "duplicate assigned row ids")
    require(all(row.get("status") in {"eligible_complete", "technical_failure"}
                for row in assigned), "invalid assigned row status")
    eligible_ids = {row["id"] for row in assigned
                    if row["status"] == "eligible_complete"}
    failure_ids = {row["id"] for row in assigned
                   if row["status"] == "technical_failure"}
    require(all(isinstance(row.get("score"), (int, float))
                and not isinstance(row.get("score"), bool)
                and math.isfinite(float(row["score"]))
                and float(row["score"]) in {0.0, 0.5, 1.0}
                for row in assigned if row["status"] == "eligible_complete"),
            "eligible assigned row has invalid score")
    require(all(row.get("score") is None for row in assigned
                if row["status"] == "technical_failure"),
            "technical failure must have null score")
    game_ids = [game["id"] for game in games]
    require(len(game_ids) == len(set(game_ids)), "duplicate eligible game ids")
    require(set(game_ids) == eligible_ids,
            "eligible games do not match eligible assigned rows")
    assigned_by_id = {row["id"]: row for row in assigned}
    for game in games:
        row = assigned_by_id[game["id"]]
        require(game["stage"] == row["stage"]
                and int(game["candidate_port"]) == int(row["candidate_port"]),
                f"{game['id']}: game differs from assigned row")
        require(float(game["score"]) == float(row["score"]),
                f"{game['id']}: game score differs from assigned row")
    exclusion_ids = {row["id"] for row in exclusions}
    require(exclusion_ids == failure_ids,
            "exclusions do not enumerate every technical failure exactly by row id")
    require(all(isinstance(row.get("reason"), str) and row["reason"].strip()
                for row in exclusions), "exclusion reason is missing")
    aggregate = campaign.get("aggregate", {})
    require(int(aggregate.get("assigned", -1)) == EXPECTED_ASSIGNED_ROWS,
            "aggregate assigned count differs")
    require(int(aggregate.get("eligible", -1)) == len(eligible_ids),
            "aggregate eligible count differs")
    require(int(aggregate.get("technical_failures", -1)) == len(failure_ids),
            "aggregate technical failure count differs")
    if failure_ids:
        require(aggregate.get("local_top1_gate") is False,
                "gate must be false when fewer than 32 games are eligible")
    return assigned, games, exclusions


def raw_replay_artifacts(value) -> list[dict]:
    found: dict[tuple[str, int], dict] = {}

    def visit(item) -> None:
        if isinstance(item, dict):
            path = item.get("path")
            sha = item.get("sha256")
            size = item.get("bytes")
            if (isinstance(path, str) and path.lower().endswith(".slp")
                    and isinstance(sha, str) and len(sha) == 64
                    and isinstance(size, int)):
                posix = PurePosixPath(path)
                require(not posix.is_absolute() and ".." not in posix.parts,
                        "excluded replay artifact path must be safe and relative")
                found[(sha, size)] = item
            for nested in item.values():
                visit(nested)
        elif isinstance(item, list):
            for nested in item:
                visit(nested)

    visit(value)
    return [found[key] for key in sorted(found)]


def replay_artifacts(value) -> list[dict]:
    found: dict[tuple[str, int], dict] = {}
    for item in raw_replay_artifacts(value):
        found[(item["sha256"], item["bytes"])] = {
            "source_name": PurePosixPath(item["path"]).name,
            "bytes": item["bytes"],
            "sha256": item["sha256"],
        }
    return [found[key] for key in sorted(found)]


def verify_excluded_artifacts(assigned: list[dict], exclusions: list[dict],
                              campaign_root: Path) -> None:
    rows = {row["id"]: row for row in assigned}
    for exclusion in exclusions:
        evidence = {"assigned": rows[exclusion["id"]].get("artifacts", {}),
                    "exclusion": exclusion}
        for artifact in raw_replay_artifacts(evidence):
            path = safe_source(campaign_root, artifact["path"])
            require(path.is_file(), f"excluded replay artifact is missing: {artifact['path']}")
            require(path.stat().st_size == artifact["bytes"],
                    f"excluded replay artifact size differs: {artifact['path']}")
            require(digest_path(path) == artifact["sha256"],
                    f"excluded replay artifact hash differs: {artifact['path']}")


def public_exclusions(assigned: list[dict], exclusions: list[dict]) -> list[dict]:
    rows = {row["id"]: row for row in assigned}
    output = []
    for exclusion in sorted(exclusions, key=lambda row: (row["id"], row.get("attempt", 0))):
        assigned_row = rows[exclusion["id"]]
        artifacts = replay_artifacts({
            "assigned": assigned_row.get("artifacts", {}),
            "exclusion": exclusion,
        })
        output.append({
            "id": exclusion["id"],
            "attempt": exclusion.get("attempt"),
            "stage": assigned_row["stage"],
            "candidate_port": assigned_row["candidate_port"],
            "reason": exclusion.get("reason", assigned_row.get("exclusion_reason")),
            "score": None,
            "replay_artifacts_not_packaged": artifacts,
        })
    return output


def verify_identity(game, game_id: str) -> None:
    require(len(game.start.players) == 2, f"{game_id}: expected two players")
    for player in game.start.players:
        require(int(player.character) == 2, f"{game_id}: player is not Fox")
        require(player.name_tag == "", f"{game_id}: non-empty name tag")
        require(player.netplay.name == "" and player.netplay.code == ""
                and player.netplay.suid == "",
                f"{game_id}: replay contains a player identifier")
    for player in game.metadata.get("players", {}).values():
        require(player.get("names", {}) == {},
                f"{game_id}: metadata contains a player identifier")


def validate_game(source: dict, campaign_root: Path) -> tuple[dict, Path]:
    import peppi_py

    game_id = source["id"]
    artifact = source["artifacts"]["replay"]
    replay = safe_source(campaign_root, artifact["path"])
    require(replay.is_file(), f"{game_id}: replay is missing")
    raw = replay.read_bytes()
    require(len(raw) == int(artifact["bytes"]), f"{game_id}: replay size differs")
    require(digest_bytes(raw) == artifact["sha256"], f"{game_id}: replay hash differs")

    game = peppi_py.read_slippi(str(replay))
    require(game.end is not None, f"{game_id}: missing Game End")
    require(game.end.method.name in {"GAME", "TIME"}, f"{game_id}: invalid end method")
    require(game.end.method.name == source["game_end"], f"{game_id}: end method differs")
    require(game.end.lras_initiator is None, f"{game_id}: LRAS is not publishable")
    require(int(game.start.stage) == STAGE_IDS[source["stage"]],
            f"{game_id}: stage differs")
    require(game.start.timer == 480, f"{game_id}: timer differs")
    require(all(player.stocks == 4 for player in game.start.players),
            f"{game_id}: starting stocks differ")
    require(all(player.ucf.dash_back.name == "UCF"
                and player.ucf.shield_drop.name == "UCF"
                for player in game.start.players), f"{game_id}: UCF differs")
    require(len(game.frames.id) == int(source["rows"]), f"{game_id}: rows differ")
    require(int(game.frames.id[-1]) == int(source["last_frame"]),
            f"{game_id}: last frame differs")
    require(int(game.start.random_seed) == int(source["game_random_seed_replay"]),
            f"{game_id}: game random seed differs")
    verify_identity(game, game_id)

    stocks = final_stocks(game)
    percents = final_percents(game)
    recorded = source["final_postframe"]
    require(stocks == {port: int(row["stocks"]) for port, row in recorded.items()},
            f"{game_id}: final stocks differ")
    require(all(abs(percents[port] - float(row["percent"])) <= 1e-6
                for port, row in recorded.items()), f"{game_id}: final percents differ")
    winner = placement_winner(game)
    require(winner == source.get("winner_port"), f"{game_id}: winner differs")
    require(postframe_winner(stocks, percents) == winner,
            f"{game_id}: post-frame winner/draw differs")
    candidate_port = int(source["candidate_port"])
    score = expected_score(winner, candidate_port)
    require(float(source["score"]) == score, f"{game_id}: score differs")
    if "candidate_won" in source:
        require(bool(source["candidate_won"]) == (score == 1.0),
                f"{game_id}: candidate_won differs")
    require(bool(source.get("winner_verified_from_replay_placement")),
            f"{game_id}: campaign winner was not replay-verified")

    member = f"faynt32/{game_id}.slp"
    public = {
        "id": game_id,
        "archive": ARCHIVE_NAME,
        "member": member,
        "stage": source["stage"],
        "stage_id": STAGE_IDS[source["stage"]],
        "candidate_port": candidate_port,
        "ports": {
            str(candidate_port): "Faynt-10M-Arena + neutral2",
            str(3 - candidate_port): "Faynt-10M-Arena",
        },
        "end_method": game.end.method.name,
        "lras_initiator": None,
        "frame_rows": len(game.frames.id),
        "last_frame": int(game.frames.id[-1]),
        "final_stocks": stocks,
        "final_percents": percents,
        "winner_port": winner,
        "score": score,
        "draw": winner is None,
        "rules": {"starting_stocks": 4, "timer_seconds": 480, "ucf": True},
        "game_random_seed_replay": int(game.start.random_seed),
        "source_data_sha256": {
            "result.json": source["artifacts"]["result.json"],
            "candidate_metrics.json": source["artifacts"]["candidate_metrics.json"],
        },
    }
    return public, replay


def zip_info(name: str) -> zipfile.ZipInfo:
    info = zipfile.ZipInfo(name, ZIP_TIME)
    info.compress_type = zipfile.ZIP_DEFLATED
    info.create_system = 3
    info.external_attr = 0o100644 << 16
    return info


def write_deterministic_zip(path: Path, rows: list[tuple[dict, Path]]) -> None:
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED,
                         compresslevel=9, strict_timestamps=True) as bundle:
        for public, replay in sorted(rows, key=lambda row: row[0]["id"]):
            bundle.writestr(zip_info(public["member"]), replay.read_bytes(), compresslevel=9)


def relative_manifest_path(source: Path, public_dir: Path) -> str | None:
    if not source.resolve().is_relative_to(public_dir.resolve().parent):
        return None
    try:
        relative = os.path.relpath(source.resolve(), public_dir.resolve())
    except ValueError as error:
        raise ValueError("campaign manifest must be on the same filesystem") from error
    posix = Path(relative).as_posix()
    require(not Path(relative).is_absolute(), "campaign manifest path is not portable")
    return posix


def build_public_manifest(current: dict, campaign: dict, campaign_path: Path,
                          public_dir: Path, archive: dict, games: list[dict],
                          exclusions: list[dict]) -> dict:
    updated = copy.deepcopy(current)
    updated["archives"] = [row for row in updated["archives"]
                           if row["file"] != ARCHIVE_NAME]
    updated["games"] = [row for row in updated["games"]
                        if row["archive"] != ARCHIVE_NAME]
    source = {
        "sha256": digest_path(campaign_path),
        "schema": campaign["schema"],
    }
    source_path = relative_manifest_path(campaign_path, public_dir)
    if source_path is not None:
        source["path"] = source_path
    else:
        source["availability"] = (
            "external manifest verified during packaging; hash retained without local path"
        )
    archive["source_manifest"] = source
    archive["campaign_rows"] = {
        "assigned": EXPECTED_ASSIGNED_ROWS,
        "eligible_complete_replays": len(games),
        "technical_failures_excluded": len({row["id"] for row in exclusions}),
    }
    archive["exclusions"] = exclusions
    updated["archives"].append(archive)
    updated["games"].extend(games)
    return updated


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign-root", type=Path, required=True)
    parser.add_argument("--campaign-manifest", type=Path, required=True)
    parser.add_argument("--public-manifest", type=Path,
                        default=Path(__file__).resolve().parent / "manifest.json")
    args = parser.parse_args()

    campaign_path = args.campaign_manifest.resolve()
    public_path = args.public_manifest.resolve()
    campaign = json.loads(campaign_path.read_text(encoding="utf-8"))
    current_raw = public_path.read_bytes()
    current = json.loads(current_raw)
    require("faynt32" in campaign.get("schema", "").lower(),
            "campaign manifest is not Faynt N32")
    assigned, eligible_games, exclusions = campaign_partition(campaign)
    verify_excluded_artifacts(assigned, exclusions, args.campaign_root)

    rows = [validate_game(game, args.campaign_root) for game in eligible_games]
    games = [public for public, _ in rows]
    public_dir = public_path.parent
    public_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="faynt32-package-", dir=public_dir) as tmp:
        staged_zip = Path(tmp) / ARCHIVE_NAME
        write_deterministic_zip(staged_zip, rows)
        zip_raw = staged_zip.read_bytes()
        require(len(zip_raw) < MAX_ARCHIVE_BYTES,
                f"archive is {len(zip_raw)} bytes; split before publication")
        members = [{
            "game": public["id"],
            "path": public["member"],
            "bytes": replay.stat().st_size,
            "sha256": digest_path(replay),
        } for public, replay in sorted(rows, key=lambda row: row[0]["id"])]
        archive = {
            "file": ARCHIVE_NAME,
            "bytes": len(zip_raw),
            "sha256": digest_bytes(zip_raw),
            "format": "ZIP/Deflate deterministic-v1",
            "members": members,
        }
        updated = build_public_manifest(current, campaign, campaign_path,
                                        public_dir, archive, games,
                                        public_exclusions(assigned, exclusions))

        staged_manifest = Path(tmp) / "manifest.json"
        staged_manifest.write_text(json.dumps(updated, indent=2, sort_keys=True) + "\n",
                                   encoding="utf-8", newline="\n")
        check_archive = copy.deepcopy(archive)
        check_manifest = {"archives": [check_archive], "games": games}
        payloads = verify_bytes(check_manifest, Path(tmp))
        verify_semantics(check_manifest, payloads)

        require(public_path.read_bytes() == current_raw,
                "public manifest changed concurrently; refusing to overwrite")
        os.replace(staged_zip, public_dir / ARCHIVE_NAME)
        os.replace(staged_manifest, public_path)

    final = json.loads(public_path.read_text(encoding="utf-8"))
    payloads = verify_bytes(final, public_dir)
    verify_semantics(final, payloads)
    print(json.dumps({
        "archive": ARCHIVE_NAME,
        "bytes": archive["bytes"],
        "assigned_rows": EXPECTED_ASSIGNED_ROWS,
        "eligible_complete_replays": len(games),
        "technical_failures_excluded": len({row["id"] for row in exclusions}),
        "manifest_sha256": digest_path(public_path),
        "sha256": archive["sha256"],
        "status": "PASS",
    }, sort_keys=True))


if __name__ == "__main__":
    main()
