"""Append records for preserved launch artifacts missing from attempts.json.

This is deliberately conservative: an orphan with any replay is rejected for
manual review instead of being relabelled or relaunched.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re


ATTEMPT_RE = re.compile(r"attempt_(\d+)(?:\.run\.log)?$")


def write_json_atomic(path: Path, value) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def reconcile(game_root: Path) -> list[int]:
    attempts_path = game_root / "attempts.json"
    attempts = json.loads(attempts_path.read_text()) if attempts_path.exists() else []
    recorded = {int(row["attempt"]) for row in attempts}
    artifact_numbers = {
        int(match.group(1))
        for path in game_root.glob("attempt_*")
        if (match := ATTEMPT_RE.fullmatch(path.name))
    }
    appended = []
    for number in sorted(artifact_numbers - recorded):
        directory = game_root / f"attempt_{number}"
        external_log = game_root / f"attempt_{number}.run.log"
        replays = list(directory.rglob("*.slp")) if directory.is_dir() else []
        if replays:
            raise RuntimeError(
                f"orphan attempt {number} has a replay; requires manual adjudication"
            )
        logs = [path for path in (external_log, directory / "run.log") if path.is_file()]
        attempts.append({
            "accepted": False,
            "attempt": number,
            "classification": "startup_failure_no_replay",
            "directory": directory.name if directory.exists() else None,
            "log": str(logs[0].relative_to(game_root)) if logs else None,
            "observed": {
                "attempt_directory_exists": directory.is_dir(),
                "log_exists": bool(logs),
                "replay_count": 0,
                "result_json_exists": (directory / "result.json").is_file(),
            },
            "returncode": None,
            "wall_seconds": None,
            "note": (
                "Preserved orphan launch artifact reconciled after audit; no replay "
                "or result proves that a game began. No score assigned."
            ),
        })
        appended.append(number)
    if appended:
        write_json_atomic(attempts_path, attempts)
    return appended


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("game_root", type=Path)
    args = parser.parse_args()
    print(json.dumps({"appended": reconcile(args.game_root)}))


if __name__ == "__main__":
    main()
