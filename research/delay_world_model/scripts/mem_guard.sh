#!/usr/bin/env bash
# Resource checks are repeated before spawning work, including a resumed run.
set -euo pipefail
jobs=1
mode=profile
while [[ $# -gt 0 ]]; do
    case "$1" in
      --provisional) [[ ${2:-} == 3 ]] || exit 2; mode=provisional; shift 2 ;;
      --auto) mode=auto; shift ;;
      --jobs) jobs=$2; shift 2 ;;
      *) exit 2 ;;
    esac
done
[[ $jobs =~ ^[1-9][0-9]*$ ]] || exit 2
"$PY" - "$jobs" "$mode" <<'PY'
import hashlib, json, os, shutil, sys
from pathlib import Path
from dwm.farm.profile import EXP, MARKER, PROFILES, WSL_PROFILE, marker_bytes, validate_local
from dwm.registry.records import canonical

jobs, mode = int(sys.argv[1]), sys.argv[2]
root = Path(os.environ["DWM_EXP"])
marker = root / "F0" / MARKER
if marker.parent.is_symlink() or marker.is_symlink():
    raise SystemExit("linked resource profile")
if marker.exists() and not marker.is_file():
    raise SystemExit("invalid WSL profile marker")

profiles = {}
for exp in (EXP, WSL_PROFILE):
    profile = root / exp / "profile.json"
    seal = profile.with_suffix(".sha256")
    if profile.parent.is_symlink() or profile.is_symlink() or seal.is_symlink():
        raise SystemExit("linked resource profile")
    if profile.exists() or seal.exists():
        if not profile.is_file() or not seal.is_file():
            raise SystemExit("incomplete resource profile")
        profiles[exp] = profile, seal
if len(profiles) > 1:
    raise SystemExit("conflicting resource profiles")
if marker.exists() and WSL_PROFILE not in profiles:
    raise SystemExit("published WSL resource profile missing")

if profiles:
    if mode == "provisional":
        raise SystemExit("provisional memory not permitted with profile")
    exp, (profile, seal) = next(iter(profiles.items()))
    raw = profile.read_bytes()
    checksum = hashlib.sha256(raw).hexdigest()
    if seal.read_bytes() != (checksum + "  profile.json\n").encode():
        raise SystemExit("changed resource profile")
    p = json.loads(raw)
    if p.get("exp_id", EXP) != exp or p["smoke"].get("exp_id", PROFILES[exp]) != PROFILES[exp]:
        raise SystemExit("wrong resource profile cohort")
    if exp == WSL_PROFILE:
        if not marker.is_file() or marker.read_bytes() != marker_bytes(checksum):
            raise SystemExit("missing or changed WSL profile marker")
        if raw != canonical(p):
            raise SystemExit("noncanonical WSL profile")
        try:
            validate_local(p)
        except (KeyError, TypeError, ValueError) as error:
            raise SystemExit("invalid WSL resource profile") from error
    rss = p["max_rss_bytes"]
    if (p["schema"] != "dwm-profile/1" or type(rss) is not int or rss < 1
            or type(p["jobs"]) is not int or jobs > p["jobs"] or p["jobs"] != 1
            or p["games"] != 336 or p["smoke"]["games"] != 8 or len(p["cells"]) != 7
            or not all(c["n"] == 48 and type(c["resources"]["rss_budget_bytes"]) is int
                       and c["resources"]["rss_budget_bytes"] > 0 for c in p["cells"])
            or rss != max(c["resources"]["rss_budget_bytes"] for c in p["cells"])
            or p["reserve_bytes"] != 2 * 1024**3
            or p["memory_budget_bytes"] != p["jobs"] * rss + p["reserve_bytes"]):
        raise SystemExit("invalid RSS or jobs above profiled capacity")
elif mode in ("provisional", "auto"):
    registry = Path(os.environ.get("DWM_REG", root.parent / "registry"))
    task_log = registry / "task_log.jsonl"
    if registry.is_symlink() or task_log.is_symlink():
        raise SystemExit("linked task log")
    if task_log.exists():
        with task_log.open(encoding="utf-8") as source:
            for line in source:
                if line.strip():
                    event = json.loads(line)
                    if event["task"] == "T-F0-12" and event["estado"] == "DONE":
                        raise SystemExit("completed T-F0-12 requires a sealed resource profile")
    rss = 3 * 1024**3
else:
    raise SystemExit("profile missing, use --provisional 3")
ram = next(int(line.split()[1]) * 1024 for line in Path("/proc/meminfo").read_text().splitlines()
           if line.startswith("MemAvailable:"))
disk = shutil.disk_usage("/mnt/c").free
needed = rss * jobs + 2 * 1024**3
print(f"RAM {ram/2**30:.2f} GiB, required {needed/2**30:.2f} GiB, C: {disk/2**30:.2f} GiB free")
if ram < needed or disk < 20 * 1024**3:
    raise SystemExit("insufficient memory or disk")
PY
