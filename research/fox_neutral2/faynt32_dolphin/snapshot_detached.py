"""Snapshot exact Linux start times for in-flight games detached from scheduler."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


def process_snapshot(pid: int) -> dict:
    stat = Path(f"/proc/{pid}/stat").read_text().split()
    boot = int(next(line.split()[1] for line in Path("/proc/stat").read_text().splitlines()
                    if line.startswith("btime ")))
    ticks = os.sysconf(os.sysconf_names["SC_CLK_TCK"])
    command = Path(f"/proc/{pid}/cmdline").read_bytes().rstrip(b"\0").split(b"\0")
    return {
        "affinity": sorted(os.sched_getaffinity(pid)),
        "command": [item.decode() for item in command],
        "pid_at_snapshot": pid,
        "start_epoch": boot + int(stat[21]) / ticks,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("pids", nargs="+", type=int)
    args = parser.parse_args()
    payload = {"detached_active": [process_snapshot(pid) for pid in args.pids]}
    args.out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps(payload, sort_keys=True))


if __name__ == "__main__":
    main()
