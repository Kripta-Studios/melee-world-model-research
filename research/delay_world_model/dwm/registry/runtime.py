"""Read-only preflight for local launch. Unknown status blocks a launch."""
import os
from pathlib import Path
import subprocess
import sys


def external_jobs(*, owned_root=None):
    result = subprocess.run(["pgrep", "-af", r"(^|[[:space:]])farm[.]run([[:space:]]|$)"],
                            capture_output=True, text=True)
    if result.returncode == 1:
        return []
    if result.returncode != 0:
        raise RuntimeError(f"unknown farm status (pgrep {result.returncode})")
    foreign = []
    for line in result.stdout.splitlines():
        pid, sep, body = line.partition(" ")
        if not sep or not pid.isdigit():
            raise RuntimeError("unrecognized process status")
        if owned_root is not None and owns_process(int(pid), owned_root):
            continue
        foreign.append(int(pid))
    if not result.stdout.strip():
        raise RuntimeError("pgrep returned ambiguous success")
    return foreign


def owns_process(pid, directory):
    if not isinstance(pid, int) or pid <= 0:
        return False
    try:
        args = (Path("/proc") / str(pid) / "cmdline").read_bytes().split(b"\0")
        idx = args.index(b"--out")
        return b"farm.run" in args and Path(os.fsdecode(args[idx + 1])).resolve().is_relative_to(
            Path(directory).resolve(strict=True))
    except (OSError, ValueError, IndexError):
        return False


def sweep_active():
    """Block even between cells. Never inspect the sweep directory."""
    status = subprocess.run(["pgrep", "-f", r"(^|[[:space:]/])[s]weep[.]py([[:space:]]|$)"],
                            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=10)
    if status.returncode not in (0, 1):
        raise RuntimeError(f"unknown supervisor status (pgrep {status.returncode})")
    return status.returncode == 0


def preflight(jobs=1, *, owned_root=None):
    ids = external_jobs(owned_root=owned_root)
    if ids:
        raise RuntimeError(f"{len(ids)} foreign farm processes, launch blocked")
    if sweep_active():
        raise RuntimeError("foreign sweep supervisor remains active")
    if os.environ.get("DWM_CLOUD_WORKER"):
        from dwm.cloud import resources
        resources.preflight(jobs)
        subprocess.run(["bash", Path(os.environ["DWM"]) / "scripts/check_env.sh"],
                       check=True, stdout=sys.stderr)
        return
    scripts = Path(os.environ["DWM"]) / "scripts"
    for command in (["bash", scripts / "check_env.sh"],
                    ["bash", scripts / "mem_guard.sh", "--auto", "--jobs", str(jobs)]):
        subprocess.run(command, check=True, stdout=sys.stderr)


if __name__ == "__main__":
    preflight()
