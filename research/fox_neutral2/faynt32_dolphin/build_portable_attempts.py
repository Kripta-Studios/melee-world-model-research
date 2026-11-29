"""Project raw runner attempts to a path- and command-free audit artifact."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    raw = json.loads(args.manifest.read_text())
    rows = []
    eligible = {game["id"]: int(game["attempt"]["attempt"]) for game in raw["games"]}
    for attempt in raw["attempt_records"]:
        if attempt.get("accepted"):
            kind = "complete_game"
        elif attempt.get("returncode") == 124:
            kind = "external_timeout_partial_replay"
        else:
            kind = "startup_failure_no_replay"
        rows.append({
            "id": attempt["id"],
            "attempt": int(attempt["attempt"]),
            "returncode": attempt.get("returncode"),
            "type": kind,
            "outcomeExists": eligible.get(attempt["id"]) == int(attempt["attempt"]),
            "wall_seconds": attempt.get("wall_seconds"),
        })
    rows.sort(key=lambda row: (row["id"], row["attempt"]))
    assert len(rows) == 137
    assert sum(row["outcomeExists"] for row in rows) == 29
    payload = {
        "schema": "fox_neutral2_faynt32_portable_attempts.v1",
        "source_manifest_sha256": "f16a38b8d791d041c989ee3a56c86e4ee8a4460255a65016c45eb75e3cb765e0",
        "counts": {
            "attempts": len(rows),
            "complete_game": sum(row["type"] == "complete_game" for row in rows),
            "external_timeout_partial_replay": sum(
                row["type"] == "external_timeout_partial_replay" for row in rows),
            "startup_failure_no_replay": sum(
                row["type"] == "startup_failure_no_replay" for row in rows),
        },
        "attempts": rows,
    }
    args.out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps(payload["counts"], sort_keys=True))


if __name__ == "__main__":
    main()
