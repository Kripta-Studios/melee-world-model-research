"""Passive SIM campaign monitoring (08 §8, 06 §6).

08 §8: «MemAvailable < 2 GB; C: < 15 GB; celda sin filas nuevas en 45 min;
tasa de error > 2 % en un brazo». Use GiB, as in mem_guard.sh.
06 §6: «Proceso muerto / celda incompleta» is an error of one cell attempt.
For each arm divide such errors by archived attempts, including retries, never
by games. A zero-exit failure with the full row count and a final summary is
an integrity rejection (void). An ok game using fallback remains ok. The
separate reliability gate on wm_fail and fallback_frames belongs to analysis.

The campaign's ALERT is an append-only, hash-linked log. Its separate
ALERT.sha256 witness is persisted first under the same lock. An interruption
between writes, deletion of either file or a lost suffix blocks admission.
Only a resolution bound to the current digest can release an intact hold.
Active workers always finish.
"""
from collections import Counter
from contextlib import contextmanager
import fcntl
import os
from pathlib import Path
import shutil
import subprocess
from time import monotonic

from dwm.farm.integrity import cell_id, safe_run_path, strict_json, valid_id
from dwm.registry.records import append, canonical, publication, sha, utc


POLL_SECONDS = 5
STALL_SECONDS = 45 * 60
RAM_MIN = 2 * 1024**3
DISK_MIN = 15 * 1024**3


def _campaign(root):
    root = safe_run_path(root)
    if root.parent != Path(os.environ["DWM_RUNS"]) or not root.is_dir():
        raise ValueError("expected an isolated campaign directory")
    valid_id(root.name)
    return root


def _file(path):
    path = safe_run_path(path)
    if path.exists() and (not path.is_file() or path.stat().st_nlink != 1):
        raise ValueError("unsafe monitor file")
    return path


@contextmanager
def _locked(root, name="monitor.lock", *, blocking=True):
    with _file(root / name).open("ab") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
        yield


def _witness(index, event):
    return dict(sequence=index, sha256=event["sha256"])


def _history(root):
    path = _file(root / "ALERT")
    witness = _file(root / "ALERT.sha256")
    if not path.exists() and not witness.exists():
        return []
    if not path.exists() or not witness.exists():
        raise ValueError("incomplete ALERT publication or missing witness")
    events = []
    with path.open("rb") as source:
        for line in source:
            record = strict_json(line)
            if not isinstance(record, dict) or line != canonical(record) + b"\n":
                raise ValueError("invalid ALERT record")
            body = {k: v for k, v in record.items() if k != "sha256"}
            if (set(body) != {"schema", "exp_id", "utc", "event", "reason", "details", "previous_sha256"}
                    or record.get("sha256") != sha(body) or body.get("schema") != "dwm-alert/1"
                    or body.get("exp_id") != root.name
                    or body.get("previous_sha256") != (events[-1]["sha256"] if events else None)
                    or body.get("event") != ("RESOLVED" if len(events) % 2 else "ALERT")
                    or not isinstance(body.get("details"), dict) or not body.get("reason")):
                raise ValueError("invalid ALERT chain")
            if body["event"] == "RESOLVED":
                if body["reason"] != events[-1]["reason"]:
                    raise ValueError("wrong ALERT resolution")
                _review(body["details"].get("review"), body["details"].get("remediation"))
            events.append(record)
    if not events:
        raise ValueError("empty ALERT")
    expected = b"".join(canonical(_witness(i, event)) + b"\n" for i, event in enumerate(events, 1))
    if witness.read_bytes() != expected:
        raise ValueError("ALERT witness mismatch or interrupted publication")
    return events


def _record(root, history, event, reason, **details):
    path = _file(root / "ALERT")
    witness = _file(root / "ALERT.sha256")
    row = dict(schema="dwm-alert/1", exp_id=root.name, utc=utc(), event=event,
               reason=reason, details=details,
               previous_sha256=history[-1]["sha256"] if history else None)
    row["sha256"] = sha(row)
    evidence = _witness(len(history) + 1, row)
    if history:
        append(witness, evidence)
        append(path, row)
    else:
        # Ensure the directory entry for the witness survives an interruption
        # before the first ALERT can appear. Subsequent appends fsync each file.
        fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            publication(witness, canonical(evidence) + b"\n")
            os.fsync(fd)
            publication(path, canonical(row) + b"\n")
            os.fsync(fd)
        finally:
            os.close(fd)
    history.append(row)


def _review(review, remediation):
    if not all(isinstance(v, str) and v.strip() for v in (review, remediation)):
        raise ValueError("council review and remediation required")


def resolve(root, alert_sha256, *, review, remediation):
    """Record a reviewed intervention between runs. Never remove prior alerts."""
    root = _campaign(root)
    _review(review, remediation)
    with _locked(root, "supervisor.lock", blocking=False), _locked(root):
        history = _history(root)
        if (not history or history[-1]["event"] != "ALERT"
                or history[-1]["sha256"] != alert_sha256):
            raise ValueError("no matching unresolved ALERT")
        if _resource_alarm():
            raise RuntimeError("resource alarm still active")
        _record(root, history, "RESOLVED", history[-1]["reason"],
                review=review, remediation=remediation)


def _resources():
    if os.environ.get("DWM_CLOUD_WORKER"):
        from dwm.cloud import resources
        return resources.available()
    with Path("/proc/meminfo").open(encoding="ascii") as source:
        for line in source:
            if line.startswith("MemAvailable:"):
                _, kb, unit = line.split()
                if unit == "kB" and kb.isdecimal():
                    return int(kb) * 1024, shutil.disk_usage("/mnt/c").free
                break
    raise ValueError("missing or invalid MemAvailable")


def _resource_alarm():
    try:
        ram, disk = _resources()
    except (OSError, ValueError) as exc:
        return "resource_probe", dict(error=type(exc).__name__)
    if ram < RAM_MIN or disk < DISK_MIN:
        return ("mem_available" if ram < RAM_MIN else "disk_free",
                dict(mem_available_bytes=ram, c_free_bytes=disk))
    return None


def _rows(path):
    """Only count delimiters. Never deserialize, retain or publish game data."""
    results = _file(path / "results.jsonl")
    if not results.exists():
        return 0
    with results.open("rb") as src:
        return sum(block.count(b"\n") for block in iter(lambda: src.read(65536), b""))


def _check_errors(root, history):
    archive = _file(root / "attempts.jsonl")
    if not archive.exists():
        return
    manifest = strict_json(_file(root / "manifest.json").read_bytes())
    contract = manifest["contract"]
    if manifest["sha256"] != sha(contract) or contract["exp_id"] != root.name:
        raise ValueError("invalid monitor campaign manifest")
    counts, failures, seen = Counter(), Counter(), set()
    with archive.open("rb") as source:
        fcntl.flock(source, fcntl.LOCK_SH)
        for line in source:
            if not line.endswith(b"\n"):
                raise ValueError("incomplete attempt log")
            entry = strict_json(line)
            key, attempt = entry["cell_id"], entry["attempt_id"]
            cell = contract["cells"][key]
            if (entry["exp_id"] != root.name or cell["exp_id"] != root.name or key != cell_id(cell)
                    or type(attempt) is not int or attempt not in (1, 2) or (key, attempt) in seen
                    or entry["status"] not in ("COMPLETE", "FAILED") or type(entry["exit_code"]) is not int):
                raise ValueError("invalid monitor attempt")
            seen.add((key, attempt))
            arm = cell["arm"]
            counts[arm] += 1
            if entry["status"] == "FAILED":
                path = safe_run_path(root / key / f"attempt-{attempt}")
                if (entry["exit_code"] != 0 or _rows(path) < cell["games"]
                        or not _file(path / "summary.json").is_file()):
                    failures[arm] += 1
    # Keep cumulative rates. A reviewed incident cannot trip the same hold
    # again without a new error, including after a supervisor restart.
    reviewed = {r["details"]["arm"]: r["details"]["errors"]
                for r in history if r["event"] == "ALERT" and r["reason"] == "error_rate"}
    for arm, errors in failures.items():
        if errors * 50 > counts[arm] and errors > reviewed.get(arm, 0):
            _record(root, history, "ALERT", "error_rate", arm=arm,
                    errors=errors, attempts=counts[arm])
            break


def inspect_errors(root):
    """Call after archiving a real attempt, including an interrupted attempt."""
    root = _campaign(root)
    with _locked(root):
        history = _history(root)
        if not history or history[-1]["event"] != "ALERT":
            _check_errors(root, history)


@contextmanager
def launch_slot(root):
    """Serialize the last guard and Popen with publication of any ALERT."""
    root = _campaign(root)
    with _locked(root):
        history = _history(root)
        if _file(root / "STOP").exists():
            raise RuntimeError("campaign STOP")
        if not history or history[-1]["event"] != "ALERT":
            alarm = _resource_alarm()
            if alarm:
                _record(root, history, "ALERT", alarm[0], **alarm[1])
            else:
                _check_errors(root, history)
        if history and history[-1]["event"] == "ALERT":
            raise RuntimeError("campaign ALERT " + history[-1]["reason"])
        yield


def assert_launchable(root):
    """Early guard before preflight. Use launch_slot again at Popen."""
    with launch_slot(root):
        pass


def wait_worker(proc, path, cell) -> int:
    """Observe an already-started worker, with no deadline on its lifetime."""
    last_progress, completed = monotonic(), 0
    try:
        path = safe_run_path(path)
        root = _campaign(path.parent.parent)
        if (cell["exp_id"] != root.name or path.parent.name != cell_id(cell)
                or path.name not in ("attempt-1", "attempt-2")
                or int(_file(path / "worker.pid").read_text()) != proc.pid):
            raise ValueError("worker identity mismatch")
        while True:
            with _locked(root):
                history = _history(root)
                if not history or history[-1]["event"] != "ALERT":
                    alarm = _resource_alarm()
                    if not alarm:
                        try:
                            rows = _rows(path)
                        except (OSError, ValueError) as exc:
                            alarm = "progress_probe", dict(error=type(exc).__name__)
                        else:
                            now = monotonic()
                            if rows > completed:
                                last_progress, completed = now, rows
                            if now - last_progress >= STALL_SECONDS:
                                alarm = "stalled", dict(rows=completed, idle_seconds=int(now - last_progress))
                    if alarm:
                        _record(root, history, "ALERT", alarm[0], cell_id=path.parent.name,
                                attempt_id=int(path.name[-1]), **alarm[1])
            try:
                return proc.wait(timeout=POLL_SECONDS)
            except subprocess.TimeoutExpired:
                continue
    except Exception:
        # A broken monitoring path must never return control to the supervisor
        # while it could still archive or retry a living worker's directory.
        proc.wait()
        raise
