"""Create an ingestion companion manifest with explicit numeric game scores."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def add_scores(payload: dict) -> dict:
    scores = {}
    for game in payload["games"]:
        if not game.get("winner_verified_from_replay_placement"):
            raise ValueError(f"{game.get('id')}: winner is not replay-verified")
        winner = game.get("winner_port")
        candidate = game.get("candidate_port")
        if winner is None:
            score = 0.5
        elif winner == candidate:
            score = 1.0
        elif winner in (1, 2) and candidate in (1, 2):
            score = 0.0
        else:
            raise ValueError(f"{game.get('id')}: invalid winner/candidate ports")
        if bool(game["candidate_won"]) != (score == 1.0):
            raise ValueError(f"{game.get('id')}: candidate_won conflicts with score")
        game["score"] = score
        scores[game["id"]] = score
    if "assigned_rows" in payload:
        for row in payload["assigned_rows"]:
            if row["status"] == "eligible_complete":
                row["score"] = scores[row["id"]]
            elif row["status"] == "technical_failure":
                if row.get("score") is not None:
                    raise ValueError(f"{row['id']}: technical failure must be unscored")
            else:
                raise ValueError(f"{row['id']}: invalid assigned status")
    payload["schema"] = "fox_neutral2_faynt32_dolphin_ingestion.v1"
    payload["score_derivation"] = {
        "draw": 0.5,
        "loss": 0.0,
        "source": "replay-verified winner_port crossed with candidate_port",
        "win": 1.0,
    }
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    payload = add_scores(json.loads(args.input.read_text()))
    args.out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"games": len(payload["games"]), "out": str(args.out)}))


if __name__ == "__main__":
    main()
