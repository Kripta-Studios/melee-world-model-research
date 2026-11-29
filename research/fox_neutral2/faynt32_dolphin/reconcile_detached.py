"""Append records for games allowed to finish after stopping only their scheduler."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import time

from orchestrate import PROCESS_TIMEOUT_SECONDS, attempt_acceptable, _write_json


def option(command: list[str], name: str) -> str:
    return command[command.index(name) + 1]


def reconcile(snapshot_path: Path, campaign: Path) -> list[dict]:
    snapshots = json.loads(snapshot_path.read_text())["detached_active"]
    records = []
    for snapshot in snapshots:
        pid = int(snapshot["pid_at_snapshot"])
        if Path(f"/proc/{pid}").exists():
            raise RuntimeError(f"PID {pid} is still active")
        child_command = snapshot["command"]
        game_id = option(child_command, "--game-id")
        attempt = Path(option(child_command, "--out"))
        game_root = campaign / "games" / game_id
        attempt_number = int(attempt.name.removeprefix("attempt_"))
        attempts_path = game_root / "attempts.json"
        attempts = json.loads(attempts_path.read_text()) if attempts_path.exists() else []
        if any(int(row["attempt"]) == attempt_number for row in attempts):
            raise RuntimeError(f"{game_id} attempt {attempt_number} already recorded")
        external_log = game_root / f"attempt_{attempt_number}.run.log"
        internal_log = attempt / "run.log"
        if external_log.exists():
            if internal_log.exists():
                raise RuntimeError(f"refusing to overwrite {internal_log}")
            shutil.move(str(external_log), str(internal_log))
        accepted = attempt_acceptable(attempt, 0)
        if accepted:
            result_mtime = (attempt / "result.json").stat().st_mtime
            wall_seconds = max(0.0, result_mtime - float(snapshot["start_epoch"]))
            returncode = 0
            classification = "completed_game_reconciled_after_scheduler_detach"
        else:
            wall_seconds = float(PROCESS_TIMEOUT_SECONDS)
            returncode = 124
            classification = "external_timeout_no_complete_game"
        core_set = f"{min(snapshot['affinity'])}-{max(snapshot['affinity'])}"
        record = {
            "accepted": accepted,
            "attempt": attempt_number,
            "classification": classification,
            "command": ["taskset", "-c", core_set, "nice", "-n", "15"] + child_command,
            "directory": attempt.name,
            "load_at_launch": None,
            "log": str(internal_log.relative_to(game_root)),
            "process_timeout_seconds": PROCESS_TIMEOUT_SECONDS,
            "returncode": returncode,
            "scheduler_detached_without_stopping_game": True,
            "timed_out": returncode == 124,
            "wall_seconds": wall_seconds,
        }
        attempts.append(record)
        _write_json(attempts_path, attempts)
        if accepted:
            accepted_path = game_root / "accepted_attempt.json"
            if accepted_path.exists():
                raise RuntimeError(f"refusing to overwrite {accepted_path}")
            _write_json(accepted_path, record)
        records.append({"game_id": game_id, **record})
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--campaign", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(reconcile(args.snapshot, args.campaign), sort_keys=True))


if __name__ == "__main__":
    main()
