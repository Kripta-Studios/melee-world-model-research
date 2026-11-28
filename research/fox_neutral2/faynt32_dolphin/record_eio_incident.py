"""Preserve observed EIO attempts and separately record scheduler inference."""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path


def write_json(path: Path, value) -> None:
    temporary = path.with_suffix(path.suffix + ".repair-tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    args = parser.parse_args()
    spec = importlib.util.spec_from_file_location("faynt32_protocol", args.protocol)
    protocol = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(protocol)
    first_eleven = protocol.build_schedule()[:11]
    traceback_observed = {"r03_bf_p1"}
    if list((args.campaign / "games").glob("*/accepted_attempt.json")):
        raise RuntimeError("refusing incident repair after an accepted game")
    observed, inferred = [], []
    for row in first_eleven:
        root = args.campaign / "games" / row["id"]
        attempts = root / "attempts.json"
        visible_log = root / "attempt_1.run.log"
        has_observed_artifact = (attempts.exists() or visible_log.exists()
                                 or row["id"] in traceback_observed)
        if not has_observed_artifact:
            inferred.append({
                "game_id": row["id"],
                "inference": "scheduler order passed this row before traceback-observed r03_bf_p1",
                "treatment": "not counted as an attempt; receives fresh attempt_1 on resume",
            })
            continue
        root.mkdir(parents=True, exist_ok=True)
        preserved = None
        if attempts.exists() and attempts.stat().st_size:
            current = json.loads(attempts.read_text())
            if (len(current) != 1 or
                    current[0].get("failure_kind") != "wsl_eio_before_persisted_game_evidence"):
                raise RuntimeError(f"unexpected non-empty attempt record: {attempts}")
            observed.append({"game_id": row["id"], **current[0]})
            continue
        if attempts.exists():
            preserved = root / "attempts.eio-original-zero"
            attempts.replace(preserved)
        record = {
            "attempt": 1,
            "directory": "attempt_1",
            "accepted": False,
            "returncode": None,
            "timed_out": False,
            "wall_seconds": None,
            "process_timeout_seconds": 1500,
            "failure_kind": "wsl_eio_before_persisted_game_evidence",
            "failure_evidence": ("orchestrator traceback named this attempts.json write; no persisted game evidence"
                                 if row["id"] in traceback_observed else
                                 "zero-byte orchestration artifact; no replay/result/metrics/accepted marker"),
            "zero_byte_log_preserved": visible_log.exists() and visible_log.stat().st_size == 0,
            "zero_byte_attempt_record_preserved": preserved is not None,
            "eligible_for_score": False,
        }
        write_json(attempts, [record])
        observed.append({"game_id": row["id"], **record})
    incident = {
        "schema": "fox_neutral2_faynt32_wsl_eio_incident.v1",
        "occurred": "2026-11-29T00:22+01:00",
        "root_cause": "Windows C: exhausted; WSL returned getpwnam/getpwuid and EIO",
        "accepted_games_before_failure": 0,
        "complete_games_excluded": 0,
        "observed_failed_attempts": len(observed),
        "scheduler_inferences_without_start_evidence": len(inferred),
        "resume_policy": "observed failures consume attempt 1; inferred-only rows do not",
        "service_recovery": "C: freed to about 11 GiB; WSL restarted; fsync probe passed",
        "observed": observed,
        "inferred_only": inferred,
    }
    write_json(args.campaign / "metadata" / "wsl_eio_incident.json", incident)
    print(json.dumps({"observed": len(observed), "inferred_only": len(inferred),
                      "accepted": 0}, sort_keys=True))


if __name__ == "__main__":
    main()

