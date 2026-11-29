"""Project the private campaign ledger into one public, rating-safe manifest.

The projection omits commands, host paths, attempt history and logs. It proves
equivalence to the published replay manifest before writing anything.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


ARCHIVE = "neutral2_vs_faynt_n32_dolphin.zip"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def project(source: dict, public: dict, source_sha: str, public_sha: str) -> dict:
    archive = next(row for row in public["archives"] if row["file"] == ARCHIVE)
    public_games = {row["id"]: row for row in public["games"] if row.get("archive") == ARCHIVE}
    public_members = {row["game"]: row for row in archive["members"]}
    source_games = {row["id"]: row for row in source["games"]}
    if set(public_games) != set(source_games) or set(public_members) != set(source_games):
        raise ValueError("published and source eligible game ids differ")

    games = []
    for src in source["games"]:
        game_id = src["id"]
        pub, member = public_games[game_id], public_members[game_id]
        replay = src["artifacts"]["replay"]
        if not all((float(src["score"]) == float(pub["score"]),
                    src["stage"] == pub["stage"],
                    src["candidate_port"] == pub["candidate_port"],
                    src["winner_port"] == pub["winner_port"],
                    replay["sha256"] == member["sha256"],
                    replay["bytes"] == member["bytes"])):
            raise ValueError(f"{game_id}: published replay row differs from source")
        games.append({
            "id": game_id, "opponent": "faynt", "score": float(src["score"]),
            "stage": src["stage"], "candidate_port": src["candidate_port"],
            "game_end": src["game_end"], "wall_seconds": src["attempt"]["wall_seconds"],
            "winner_port": src["winner_port"],
            "winner_verified_from_replay_placement": bool(src["winner_verified_from_replay_placement"]),
            "candidate_won": bool(src["candidate_won"]),
            "trajectory_sha256": src["trajectory_sha256"],
            "game_random_seed_replay": src["game_random_seed_replay"],
            "replay_sha256": replay["sha256"],
        })

    source_exclusions = {row["id"]: row for row in source["exclusions"]}
    public_exclusions = {row["id"]: row for row in archive["exclusions"]}
    if set(source_exclusions) != set(public_exclusions):
        raise ValueError("published and source exclusion ids differ")
    exclusions = []
    for src in source["exclusions"]:
        game_id = src["id"]
        pub = public_exclusions[game_id]
        src_artifacts = src.get("artifacts", {}).get("replays", [])
        pub_artifacts = pub.get("replay_artifacts_not_packaged", [])
        if [(x["bytes"], x["sha256"]) for x in src_artifacts] != [
                (x["bytes"], x["sha256"]) for x in pub_artifacts]:
            raise ValueError(f"{game_id}: excluded replay hashes differ")
        if src["score"] is not None or pub["score"] is not None:
            raise ValueError(f"{game_id}: technical exclusion has a score")
        exclusions.append({
            "id": game_id, "opponent": "faynt", "score": None,
            "stage": src["stage"], "candidate_port": src["candidate_port"],
            "reason": src["reason"], "attempt": src["attempt"],
            "timed_out": bool(src.get("timed_out")),
        })

    assigned_by_id = {row["id"]: row for row in source["assigned_rows"]}
    if set(assigned_by_id) != set(source_games) | set(source_exclusions):
        raise ValueError("source assigned rows are not partitioned exactly")
    assigned = [{
        "id": row["id"], "opponent": "faynt", "score": row["score"],
        "stage": row["stage"], "candidate_port": row["candidate_port"],
    } for row in source["assigned_rows"]]
    return {
        "schema": "fox_neutral2_faynt32_rating_projection.v1",
        "scope": "sanitized projection for the local rating overlay and trajectory sensitivity",
        "provenance": {
            "private_source_manifest_sha256": source_sha,
            "published_replay_manifest_sha256": public_sha,
            "published_replay_archive_sha256": archive["sha256"],
            "equivalence": "ids, scores, stage, port, winner and every complete/partial replay hash verified",
        },
        "assigned_rows": assigned, "games": games, "exclusions": exclusions,
        "aggregate": source["aggregate"], "rng": source["rng"],
        "trajectory": source["trajectory"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--public-replays", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    payload = project(json.loads(args.source.read_text(encoding="utf-8")),
                      json.loads(args.public_replays.read_text(encoding="utf-8")),
                      sha256(args.source), sha256(args.public_replays))
    args.out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"out": str(args.out), "sha256": sha256(args.out),
                      "assigned": len(payload["assigned_rows"]), "games": len(payload["games"]),
                      "exclusions": len(payload["exclusions"])}, sort_keys=True))


if __name__ == "__main__":
    main()
