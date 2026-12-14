"""Physical resource guards for a single T12 worker in its pinned workspace."""
import hashlib
import json
import os
from pathlib import Path
import re
import shutil


ROOT = Path("/workspace/session")
_MEMINFO = Path("/proc/meminfo")
_CGROUP = Path("/sys/fs/cgroup")
_GIB = 1024**3


def _directory(path):
    if not path.is_dir() or path.resolve(strict=True) != path:
        raise ValueError("unverified cloud directory")


def _layout():
    if os.environ.get("DWM_CLOUD_WORKER") != "session":
        raise ValueError("unrecognized cloud worker")
    farm = ROOT / "farm"
    project = farm / "w/research/delay_world_model"
    locations = dict(G=farm, DWM=farm / "dwm-code", MD=farm / "melee-llm-dwm",
                     MELEE_LLM_LIVE=farm / "melee-llm-dwm", DWM_REG=project / "registry",
                     DWM_EXP=project / "experiments", DWM_DATA=farm / "dwm-data",
                     DWM_RUNS=farm / "dwm-runs", TMPDIR=ROOT / "tmp")
    for key, name in (("DWM_CKPT", "dwm-ckpt"), ("DWM_SIMLOG_DIR", "dwm-simlog")):
        if key in os.environ:
            locations[key] = farm / name
    for key, directory in locations.items():
        if os.environ.get(key) != str(directory):
            raise ValueError("unverified cloud location: " + key)
        _directory(directory)
    code = locations["DWM"]
    source = code / "dwm/cloud/resources.py"
    script = code / "scripts/check_env.sh"
    if (Path(__file__).resolve(strict=True) != source or not source.is_file()
            or not script.is_file() or script.resolve(strict=True) != script):
        raise ValueError("unverified cloud guard source")
    return locations


def _memory():
    lines = [line for line in _MEMINFO.read_text(encoding="ascii").splitlines()
             if line.startswith("MemAvailable:")]
    if len(lines) != 1 or not (match := re.fullmatch(r"MemAvailable:\s+([0-9]+)\s+kB", lines[0])):
        raise ValueError("missing or invalid MemAvailable")
    free = int(match[1]) * 1024
    found = False
    for limit_name, used_name in (("memory.max", "memory.current"),
                                  ("memory/memory.limit_in_bytes", "memory/memory.usage_in_bytes")):
        limit, used = _CGROUP / limit_name, _CGROUP / used_name
        if not limit.exists() and not used.exists():
            continue
        if not limit.is_file() or not used.is_file():
            raise ValueError("incomplete cgroup memory counters")
        ceiling = limit.read_text(encoding="ascii").strip()
        current = used.read_text(encoding="ascii").strip()
        if not current.isdecimal() or not (ceiling.isdecimal() or limit_name == "memory.max" and ceiling == "max"):
            raise ValueError("invalid cgroup memory counters")
        if ceiling != "max":
            free = min(free, max(0, int(ceiling) - int(current)))
        found = True
    if not found:
        raise ValueError("missing cgroup memory counters")
    return free


def available():
    """Conservative available bytes across host, container and all worker disks."""
    locations = _layout()
    paths = (ROOT.parent, locations["TMPDIR"], Path("/tmp"), locations["DWM_RUNS"])
    for path in paths:
        _directory(path)
    return _memory(), min(shutil.disk_usage(path).free for path in paths)


def _budget(profile):
    digest = os.environ.get("DWM_VERIFIED_PROFILE_SHA")
    paths = [profile / name for name in ("profile.json", "profile.sha256")]
    if profile.is_symlink() or any(p.is_symlink() for p in paths):
        raise ValueError("linked profile cannot be used with provisional memory")
    if not digest:
        if any(p.exists() for p in paths):
            raise ValueError("provisional memory not permitted with profile")
        return 5 * _GIB
    raw = paths[0].read_bytes()
    if (digest != hashlib.sha256(raw).hexdigest()
            or paths[1].read_bytes() != f"{digest}  profile.json\n".encode()):
        raise ValueError("changed physical resource profile")
    doc = json.loads(raw)
    rss = doc["max_rss_bytes"]
    if (doc["schema"] != "dwm-profile/1" or type(rss) is not int or rss < 1
            or type(doc["jobs"]) is not int or doc["jobs"] != 1
            or doc["games"] != 336 or doc["smoke"]["games"] != 8 or len(doc["cells"]) != 7
            or not all(c["n"] == 48 for c in doc["cells"])
            or rss != max(c["resources"]["rss_budget_bytes"] for c in doc["cells"])
            or doc["reserve_bytes"] != 2 * _GIB or doc["memory_budget_bytes"] != rss + 2 * _GIB):
        raise ValueError("invalid physical resource profile")
    return doc["memory_budget_bytes"]


def preflight(jobs=1):
    """Conservative provisional or verified profile limit for the actual host."""
    if type(jobs) is not int or jobs != 1:
        raise ValueError("T12 requires one worker")
    ram, disk = available()
    profile = Path(os.environ["DWM_EXP"]) / "F0-profile"
    if ram < _budget(profile) or disk < 20 * _GIB:
        raise RuntimeError("insufficient cloud memory or disk")
    return ram, disk
