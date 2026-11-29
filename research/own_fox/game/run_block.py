"""Gate and run the frozen eight-cell block sequentially; never reroll automatically."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--iso", required=True)
    ap.add_argument("--prereg", type=Path, required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--preflight", type=Path, required=True)
    ap.add_argument("--smoke", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--wall-timeout", type=int, default=3600)
    args = ap.parse_args()

    preflight = json.loads(args.preflight.read_text())
    smoke = json.loads(args.smoke.read_text())
    if not preflight.get("passed") or not smoke.get("passed"):
        raise SystemExit("preflight and transport smoke must pass before scored play")
    checkpoint_sha = preflight["checkpoint"]["sha256"]
    if smoke["checkpoint_sha256"] != checkpoint_sha:
        raise SystemExit("preflight and smoke used different checkpoints")
    prereg = json.loads(args.prereg.read_text())
    args.out.mkdir(parents=True, exist_ok=True)
    attempts = args.out / "attempts.jsonl"
    script = Path(__file__).with_name("run_game.py")
    env = {**os.environ, "DISPLAY": ":0", "MELEE_HEADLESS_DISPLAY": ":0",
           "APPIMAGE_EXTRACT_AND_RUN": "1", "OMP_NUM_THREADS": "2",
           "MKL_NUM_THREADS": "2"}

    for cell in prereg["cells"]:
        cell_out = args.out / "games" / cell["id"]
        if cell_out.exists():
            raise SystemExit(f"{cell['id']}: output already exists; no automatic reroll/overwrite")
        cmd = ["taskset", "-c", "28-31", "nice", "-n", "15", sys.executable,
               str(script), "--iso", args.iso, "--prereg", str(args.prereg),
               "--cell", cell["id"], "--run", args.run,
               "--checkpoint", str(args.checkpoint),
               "--checkpoint-sha256", checkpoint_sha, "--out", str(cell_out)]
        started = time.time()
        status, returncode, error = "technical_failure", None, None
        try:
            proc = subprocess.run(cmd, env=env, text=True, capture_output=True,
                                  timeout=args.wall_timeout)
            returncode = proc.returncode
            (args.out / "games").mkdir(parents=True, exist_ok=True)
            (args.out / "games" / f"{cell['id']}.stdout.log").write_text(proc.stdout)
            (args.out / "games" / f"{cell['id']}.stderr.log").write_text(proc.stderr)
            status = "complete" if proc.returncode == 0 else "technical_failure"
            if proc.returncode:
                error = f"exit {proc.returncode}"
        except subprocess.TimeoutExpired as exc:
            error = f"external wall timeout after {args.wall_timeout}s"
            (args.out / "games").mkdir(parents=True, exist_ok=True)
            (args.out / "games" / f"{cell['id']}.stdout.log").write_text(exc.stdout or "")
            (args.out / "games" / f"{cell['id']}.stderr.log").write_text(exc.stderr or "")
        record = {"cell": cell["id"], "started_at": started, "ended_at": time.time(),
                  "status": status, "returncode": returncode, "error": error, "cmd": cmd}
        with attempts.open("a") as fh:
            fh.write(json.dumps(record, sort_keys=True) + "\n")
        if status != "complete":
            raise SystemExit(f"{cell['id']}: {error}; stopped, no automatic reroll")


if __name__ == "__main__":
    main()
