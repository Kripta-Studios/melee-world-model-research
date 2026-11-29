"""Run the frozen Dolphin schedule with bounded parallelism and retained retries."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
import shutil
import subprocess
import time


PROCESS_TIMEOUT_SECONDS = 1500
MAX_ATTEMPTS = 6


def attempt_acceptable(attempt: Path, returncode: int) -> bool:
    return (returncode == 0 and (attempt / "result.json").is_file()
            and (attempt / "candidate_metrics.json").is_file()
            and len(list((attempt / "replays").rglob("*.slp"))) == 1)


def child_env(runtime: Path, source=None):
    env = dict(os.environ if source is None else source)
    existing = env.get("PYTHONPATH")
    env["PYTHONPATH"] = runtime.as_posix() + ((":" + existing) if existing else "")
    env.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1",
               MELEE_HEADLESS_DISPLAY=":0", APPIMAGE_EXTRACT_AND_RUN="1",
               CUDA_VISIBLE_DEVICES="")
    env.setdefault("DISPLAY", ":0")
    env.setdefault("WAYLAND_DISPLAY", "wayland-0")
    env.setdefault("XDG_RUNTIME_DIR", "/run/user/1000/")
    return env


def next_attempt_number(game_root: Path, attempts) -> int:
    numbers = {int(row["attempt"]) for row in attempts}
    for path in game_root.glob("attempt_*"):
        suffix = path.name.removeprefix("attempt_").removesuffix(".run.log")
        if suffix.isdigit():
            numbers.add(int(suffix))
    return max(numbers, default=0) + 1


def next_core_is_free(pending, running) -> bool:
    if not pending:
        return False
    occupied = {item["row"]["core_set"] for item in running.values()}
    return pending[0]["core_set"] not in occupied


def cleanup_process_group(process_group: int) -> dict:
    """Remove descendants which survived timeout's direct-child cleanup."""
    report = {"process_group": process_group, "term_sent": False,
              "kill_sent": False}
    try:
        os.killpg(process_group, signal.SIGTERM)
        report["term_sent"] = True
    except ProcessLookupError:
        return report
    time.sleep(2)
    try:
        os.killpg(process_group, 0)
    except ProcessLookupError:
        return report
    os.killpg(process_group, signal.SIGKILL)
    report["kill_sent"] = True
    return report


def _write_json(path: Path, value) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--python", type=Path, required=True)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--run-game", type=Path, required=True)
    parser.add_argument("--iso", type=Path, required=True)
    parser.add_argument("--selector", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-parallel", type=int, default=2)
    parser.add_argument("--load-threshold", type=float, default=12.0)
    parser.add_argument("--launch-limit", type=int)
    args = parser.parse_args()
    if args.max_parallel not in (1, 2):
        raise ValueError("max parallelism must be 1 or 2")
    plan = json.loads(args.plan.read_text())
    args.out.mkdir(parents=True, exist_ok=True)
    env = child_env(args.runtime)
    preflight = subprocess.run([
        str(args.python), "-c",
        "from melee_llm.players import make; "
        "a=make('faynt:10M-Arena,neutral2=1,device=cpu,threads=1','FOX'); "
        "b=make('faynt:10M-Arena,device=cpu,threads=1','FOX'); "
        "assert a.config.get('seed',0)==b.config.get('seed',0)==0; "
        "print(a.config); print(b.config)",
    ], cwd=args.runtime, env=env, capture_output=True, text=True)
    preflight_path = args.out / "metadata" / "preflight_import.json"
    _write_json(preflight_path, {
        "returncode": preflight.returncode, "stdout": preflight.stdout,
        "stderr": preflight.stderr, "pythonpath": env["PYTHONPATH"],
        "runtime": str(args.runtime),
    })
    if preflight.returncode:
        raise RuntimeError(f"runtime import preflight failed: {preflight.stderr}")
    pending = []
    for row in plan["schedule"]:
        game_root = args.out / "games" / row["id"]
        if ((game_root / "accepted_attempt.json").is_file()
                or (game_root / "terminal_failure.json").is_file()):
            continue
        pending.append(row)
    if args.launch_limit is not None:
        if args.launch_limit <= 0:
            raise ValueError("launch limit must be positive")
        pending = pending[:args.launch_limit]
    planned_this_run = len(pending)
    target_processed = (
        len(list((args.out / "games").glob("*/accepted_attempt.json")))
        + len(list((args.out / "games").glob("*/terminal_failure.json")))
        + len(pending)
    )

    running = {}
    failures = []
    while pending or running:
        capacity = 1 if os.getloadavg()[0] >= args.load_threshold else args.max_parallel
        while pending and len(running) < capacity and next_core_is_free(pending, running):
            row = pending.pop(0)
            game_root = args.out / "games" / row["id"]
            game_root.mkdir(parents=True, exist_ok=True)
            attempts_path = game_root / "attempts.json"
            attempts = json.loads(attempts_path.read_text()) if attempts_path.is_file() else []
            attempt_number = next_attempt_number(game_root, attempts)
            if attempt_number > MAX_ATTEMPTS:
                failures.append(row["id"])
                continue
            attempt = game_root / f"attempt_{attempt_number}"
            external_log = game_root / f"attempt_{attempt_number}.run.log"
            if attempt.exists() or external_log.exists():
                raise RuntimeError(f"refusing to overwrite attempt {attempt_number}: {game_root}")
            command = [
                "taskset", "-c", row["core_set"], "nice", "-n", "15",
                "timeout", "--signal=TERM", "--kill-after=30s",
                f"{PROCESS_TIMEOUT_SECONDS}s", str(args.python), str(args.run_game),
                "--iso", str(args.iso), "--stage", row["stage"],
                "--candidate-port", str(row["candidate_port"]),
                "--slippi-port", str(row["slippi_port"]),
                "--game-id", row["id"], "--repetition", str(row["repetition"]),
                "--out", str(attempt), "--selector", str(args.selector),
            ]
            log = external_log.open("wb")
            process = subprocess.Popen(command, cwd=args.runtime, env=env,
                                       stdout=log, stderr=subprocess.STDOUT,
                                       start_new_session=True)
            running[process.pid] = {
                "process": process, "log": log, "row": row, "attempt": attempt,
                "external_log": external_log, "started": time.time(),
                "attempt_number": attempt_number, "command": command,
                "load_at_launch": os.getloadavg(),
            }
        if not running:
            break
        time.sleep(2)
        for pid, item in list(running.items()):
            returncode = item["process"].poll()
            if returncode is None:
                continue
            item["log"].close()
            cleanup = cleanup_process_group(item["process"].pid)
            attempt = item["attempt"]
            if attempt.is_dir():
                shutil.move(str(item["external_log"]), str(attempt / "run.log"))
                log_path = attempt / "run.log"
            else:
                log_path = item["external_log"]
            accepted = attempt_acceptable(attempt, returncode)
            game_root = args.out / "games" / item["row"]["id"]
            attempts_path = game_root / "attempts.json"
            attempts = json.loads(attempts_path.read_text()) if attempts_path.is_file() else []
            record = {
                "attempt": item["attempt_number"], "directory": attempt.name,
                "returncode": returncode, "accepted": accepted,
                "process_timeout_seconds": PROCESS_TIMEOUT_SECONDS,
                "timed_out": returncode == 124,
                "wall_seconds": time.time() - item["started"],
                "load_at_launch": item["load_at_launch"],
                "command": item["command"], "log": str(log_path.relative_to(game_root)),
                "post_exit_cleanup": cleanup,
            }
            attempts.append(record)
            _write_json(attempts_path, attempts)
            startup_failure = not attempt.is_dir()
            if accepted:
                _write_json(game_root / "accepted_attempt.json", record)
            elif startup_failure:
                for other in running.values():
                    if other["process"].pid != pid and other["process"].poll() is None:
                        other["process"].terminate()
                raise RuntimeError(
                    f"startup breaker: {item['row']['id']} failed before output directory")
            else:
                _write_json(game_root / "terminal_failure.json", {
                    **record,
                    "reason": "external_timeout" if returncode == 124
                              else "incomplete_runtime_failure",
                    "score": None,
                    "retry": False,
                })
                failures.append(item["row"]["id"])
            del running[pid]
    if failures:
        raise RuntimeError(f"games exhausted retry policy: {sorted(failures)}")
    accepted = len(list((args.out / "games").glob("*/accepted_attempt.json")))
    terminal = len(list((args.out / "games").glob("*/terminal_failure.json")))
    if accepted + terminal != target_processed:
        raise RuntimeError(
            f"processed {accepted + terminal}/{target_processed} targeted rows")
    print(json.dumps({"accepted_games_total": accepted,
                      "rows_planned_this_run": planned_this_run,
                      "terminal_failures_total": terminal,
                      "campaign_complete": accepted + terminal == len(plan["schedule"]),
                      "failures": failures}, sort_keys=True))


if __name__ == "__main__":
    main()

