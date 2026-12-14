"""Restartable cell supervisor. Retain every attempt, disclose progress only."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

from dwm.farm import campaign, monitor, sites, thermal
from dwm.farm.integrity import safe_run_path, complete, read_rows, strict_json, cell_id, valid_id
from dwm.registry import access, gates, runtime
from dwm.registry.records import records, append, canonical, utc, file_sha, publication, sha

THERMAL_CAMPAIGNS = {*sites.TECHNICAL, "F0a", "F0b", "F0c"}


def run_root(exp):
    return safe_run_path(Path(os.environ["DWM_RUNS"]) / valid_id(exp))


def atomic(path, payload):
    path = safe_run_path(path)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{time.monotonic_ns()}")
    publication(tmp, payload)
    os.replace(tmp, path)


def immutable(path, payload):
    safe_run_path(path)
    if path.exists():
        if path.read_bytes() != payload:
            raise ValueError(f"archive conflict {path.name}")
    else:
        publication(path, payload)


def alive(pid):
    try:
        return int(pid) > 0 and not (Path("/proc") / str(int(pid)) / "stat").read_text().split(") ", 1)[1].startswith("Z")
    except (OSError, ValueError, IndexError):
        return False


def write_state(root, state):
    atomic(root / "state.json", canonical(dict(state=state, utc=utc(), pid=os.getpid())))


def _in_use(path):
    """Observe the lock without creating a file or trusting a reused PID."""
    path = safe_run_path(path)
    if not path.exists():
        return False
    with path.open("rb") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        return False


def state_of(root):
    root = safe_run_path(root)
    # launch_bg holds fd 9 through preflight. At that point state.json may
    # still say "interrupted" from the previous invocation.
    launcher, supervisor = root / "launch.lock", root / "supervisor.lock"
    if _in_use(launcher) or _in_use(supervisor):
        return "running"
    path = safe_run_path(root / "state.json")
    if path.is_file():
        state = strict_json(path.read_text())
        if state["state"] != "running":
            return state["state"]
        if not supervisor.exists() and alive(state["pid"]):
            return "running"
    pidfile = safe_run_path(root / "supervisor.pid")
    if not launcher.exists() and pidfile.is_file() and alive(pidfile.read_text().strip()):
        return "running"
    return "interrupted" if path.is_file() else "new"


def gpu_summary():
    cmd = ["nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.free", "--format=csv,noheader"]
    try:
        return subprocess.check_output(cmd, text=True, timeout=15, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.SubprocessError):
        return "not available"


def _local_gpu_summary():
    summary = gpu_summary()
    fields = [v.strip() for v in summary.split(",")]
    if (len(summary.splitlines()) != 1 or len(fields) != 4 or not all(fields)
            or fields[0] != sites.WSL_GPU):
        raise RuntimeError("expected one verified WSL profiling GPU")
    return summary


def _last_es(cell):
    # The remote Es launch already consumed the first logical attempt.
    return cell["exp_id"] == sites.WSL_PROFILE and cell["arm"] == "Es"


def execute(path, cell, attempt, *, manifest):
    cmd = [os.environ["PY"], "-m", "farm.run", cell["a"], cell["b"], "--dwm", "--no-graph",
           "--games", str(cell["games"]), "--lanes", str(cell["lanes"]), "--workers", "1",
           "--campaign-seed", str(cell["campaign_seed"]), "--seed", str(cell["seed0"]),
           "--out", str(path), "--meta", str(path / "manifest.json")]
    if cell["telemetry"]:
        cmd.append("--telemetry")
    with monitor.launch_slot(path.parent.parent):
        if cell["exp_id"] in sites.LOCAL_TECHNICAL:
            sites.require_local(cell["exp_id"])
            if type(manifest["jobs"]) is not int or manifest["jobs"] != 1:
                raise ValueError("one job required for technical campaigns")
            if _last_es(cell) and (attempt != 1 or path.name != "attempt-1"
                                   or any(a["cell_id"] == cell_id(cell) for a in attempts(path.parent.parent))):
                raise RuntimeError("local Es attempt already consumed")
            # Refresh after the thermal wait, before reserving this attempt.
            manifest = dict(manifest, env_info=dict(manifest["env_info"], nvidia_smi=_local_gpu_summary()))
        path.mkdir()
        publication(path / "manifest.json", canonical(manifest))
        with (path / "worker.log").open("xb") as log:
            proc = subprocess.Popen(cmd, cwd=Path(os.environ["MD"]) / "train", stdin=subprocess.DEVNULL,
                                    stdout=log, stderr=subprocess.STDOUT, close_fds=True)
            try:
                publication(path / "worker.pid", f"{proc.pid}\n".encode())
            except BaseException:
                proc.wait()
                raise
    return monitor.wait_worker(proc, path, cell)


def fingerprint(path):
    names = ("manifest.json", "results.jsonl", "summary.json", "worker.log", "worker.pid",
             "thermal.json", "worker.exit")
    names += tuple(p.name for p in sorted(path.glob("telemetry-*.json.gz")))
    return {f: file_sha(path / f) for f in names if safe_run_path(path / f).is_file()}


def save_thermal(path, code, measurement):
    """Make the exit observation durable before publishing the exit code."""
    data = dict(manifest_sha256=file_sha(safe_run_path(path / "manifest.json")),
                exit_code=code, thermal=measurement)
    publication(safe_run_path(path / "thermal.json"), canonical(dict(data=data, sha256=sha(data))))


def stored_thermal(path):
    """The launch interval cannot be sampled again on resumption."""
    raw = safe_run_path(path / "thermal.json").read_bytes()
    data = strict_json(raw)["data"]
    if (canonical(dict(data=data, sha256=sha(data))) != raw or type(data["exit_code"]) is not int
            or not isinstance(data["thermal"], dict)
            or file_sha(safe_run_path(path / "manifest.json")) != data["manifest_sha256"]):
        raise ValueError("thermal record changed or does not belong to this attempt")
    return data["exit_code"], data["thermal"]


@contextmanager
def locked(path):
    with safe_run_path(path).open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def attempts(root):
    log = safe_run_path(root / "attempts.jsonl")
    return records(log) if log.is_file() else []


def attempt_path(root, key, attempt):
    if len(key) != 64 or set(key) - set("0123456789abcdef") or attempt not in (1, 2):
        raise ValueError("unrecognized attempt")
    return safe_run_path(root / key / f"attempt-{attempt}")


def finished(root, key, cell, entries=None):
    if key != cell_id(cell):
        raise ValueError("contract id mismatch")
    relevant = [e for e in (entries if entries is not None else attempts(root)) if e["cell_id"] == key]
    if _last_es(cell) and (len(relevant) > 1 or any(type(e["attempt_id"]) is not int
                                                   or e["attempt_id"] != 1 for e in relevant)
                           or attempt_path(root, key, 2).exists()):
        raise ValueError("unexpected second local Es attempt")
    if not relevant or relevant[-1]["status"] != "COMPLETE":
        return None
    last = relevant[-1]
    path = attempt_path(root, key, last["attempt_id"])
    if fingerprint(path) != last["hashes"] or not complete(path, cell):
        raise ValueError("closed cell changed")
    if "thermal" in last or "thermal.json" in last["hashes"]:
        code, reading = stored_thermal(path)
        if code != 0 or canonical(last.get("thermal")) != canonical(reading):
            raise ValueError("thermal record differs from attempt log")
    return path


def _cloud(runner, exp, jobs):
    if exp in sites.LOCAL_TECHNICAL:
        sites.require_local(exp)
        return None
    if runner is execute and "DWM_CLOUD_QUEUE" in os.environ:
        from dwm.cloud import bridge
        bridge.validate(exp, jobs)
        return bridge
    return None


def maybe_archive(root, key, cell, jobs, runner, info):
    """Retry a whole cell at most once. Never alter an earlier attempt."""
    cloud = _cloud(runner, cell["exp_id"], jobs)
    key_dir = safe_run_path(root / key)
    key_dir.mkdir(parents=True, exist_ok=True)
    with locked(key_dir / "cell.lock"):
        if finished(root, key, cell):
            return True
        previous = {e["attempt_id"]: e for e in attempts(root) if e["cell_id"] == key}
        for attempt in ((1,) if _last_es(cell) else (1, 2)):
            path = attempt_path(root, key, attempt)
            temperature = None
            exit_path = safe_run_path(path / "worker.exit")
            measured = safe_run_path(path / "thermal.json")
            monitored = runner is execute and cell["exp_id"] in THERMAL_CAMPAIGNS
            if attempt in previous:
                continue
            if cloud:
                cloud.recover(path, cell, attempt)
            if path.exists():
                pidfile = safe_run_path(path / "worker.pid")
                if pidfile.is_file() and runtime.owns_process(int(pidfile.read_text()), path):
                    raise RuntimeError("live worker owns an unclosed attempt")
                code, reason = -1, "interrupted"
                if measured.is_file():
                    code, _ = stored_thermal(path)
                    immutable(exit_path, f"{code}\n".encode())
                    reason = "worker exited before archival"
                elif exit_path.is_file() and exit_path.read_bytes() == b"0\n":
                    code, reason = 0, "worker exited before archival"
            else:
                if runner is execute:
                    monitor.assert_launchable(root)
                    if monitored and not cloud:
                        temperature = thermal.before_launch(lambda: monitor.assert_launchable(root))
                    runtime.preflight(1, owned_root=root)
                manifest = dict(cell=cell, cell_id=key, attempt_id=attempt, jobs=jobs, utc=utc(),
                                host="remote" if cloud else socket.gethostname(), env_info=info,
                                exec_mode=cell["exec_mode"],
                                code_rev=cell["code_rev"], adapter_rev=cell["adapter_rev"],
                                data_sha=cell["data_sha"], rival_sha=cell["rival_sha"], rng=cell["rng"],
                                sim_rev=cell["sim_rev"], module_sha=cell["module_sha"])
                try:
                    if cloud:
                        code = cloud.execute(path, cell, attempt, manifest=manifest)
                    elif runner is execute:
                        code = runner(path, cell, attempt, manifest=manifest)
                    else:
                        path.mkdir()
                        publication(path / "manifest.json", canonical(manifest))
                        code = runner(path, cell, attempt)
                    reason = "completed process"
                except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
                    if cloud:
                        # A transport fault is not evidence of a worker exit.
                        # Preserve the claim for recovery without dispatching again.
                        raise
                    if not path.exists():
                        raise  # the final guard denied launch, no attempt was consumed
                    code, reason = -1, type(error).__name__
                if temperature is not None:
                    save_thermal(path, code, thermal.after_exit(temperature))
                publication(exit_path, f"{code}\n".encode())
            reading = None
            if measured.is_file():
                recorded_code, reading = stored_thermal(path)
                if recorded_code != code:
                    raise ValueError("thermal record differs from worker exit")
            if code == 0 and monitored and reading is None:
                raise ValueError("worker exit missing thermal record")
            passed = code == 0 and complete(path, cell)
            if passed:
                summary = strict_json((path / "summary.json").read_text())
                passed = summary["attempt_id"] == attempt
            entry = dict(utc=utc(), exp_id=cell["exp_id"], cell_id=key, attempt_id=attempt,
                         status="COMPLETE" if passed else "FAILED", reason=reason, exit_code=code,
                         hashes=fingerprint(path))
            if reading is not None:
                entry["thermal"] = reading
            append(root / "attempts.jsonl", entry)
            if runner is execute:
                monitor.inspect_errors(root)
            if passed:
                return True
        return False


def run_cells(root, contract, jobs, runner=execute):
    root = safe_run_path(root)
    if type(jobs) != int or jobs < 1:
        raise ValueError("invalid jobs")
    if contract["exp_id"] in sites.TECHNICAL and jobs != 1:
        raise ValueError("one job required for technical campaigns")
    cloud = _cloud(runner, contract["exp_id"], jobs)
    root.mkdir(parents=True, exist_ok=True)
    with locked(root / "supervisor.lock"):
        cells = list(contract["cells"].items())
        immutable(root / "manifest.json", canonical(dict(contract=contract, sha256=sha(contract), jobs=jobs)))
        write_state(root, "running")
        try:
            gpu = "remote" if cloud else gpu_summary() if runner is execute else "synthetic"
            info = dict(nvidia_smi=gpu,
                        python=sys.version.split()[0], jobs=jobs, workers=1)
            def process(item):
                return maybe_archive(root, *item, jobs, runner, info)
            if contract["exp_id"] == "SIMTRAJ" and runner is execute:
                if not process(cells[0]):
                    raise RuntimeError("first collection block failed")
                from dwm.data.simlog import project_storage
                project_storage(root, contract)
                cells = cells[1:]
            if contract["exp_id"] == sites.WSL_PROFILE:
                # With a one-worker pool, queued cells could still start after Es failed.
                if any(a["status"] == "FAILED" and _last_es(contract["cells"][a["cell_id"]])
                       for a in attempts(root)) or not all(process(item) for item in cells):
                    raise RuntimeError("campaña incompleta")
            else:
                with ThreadPoolExecutor(max_workers=jobs) as pool:
                    results = list(pool.map(process, cells))
                if not all(results):
                    raise RuntimeError("campaña incompleta")
            verify(root, contract)
        except BaseException:
            exhausted = any(e["status"] == "FAILED" and
                            (e["attempt_id"] == 2 or _last_es(contract["cells"][e["cell_id"]]))
                            for e in attempts(root))
            state = "failed" if exhausted else "interrupted"
            write_state(root, state)
            raise
        write_state(root, "complete")


def verify(root, contract):
    entries = attempts(root)
    if not contract["cells"] or any(finished(root, key, cell, entries) is None for key, cell in contract["cells"].items()):
        raise RuntimeError("campaña incompleta")
    return True


def collect(root, contract, out, *, normalize=None):
    out = safe_run_path(out)
    if out.parent != root:
        raise ValueError("output must be inside this campaign")
    if normalize is None:
        from dwm.farm.normalize import normalize
    if state_of(root) == "running":
        raise RuntimeError("cannot collect a running campaign")
    if contract["exp_id"].startswith("F6"):
        verify(root, contract)
    entries, lines = attempts(root), []
    for key, cell in contract["cells"].items():
        path = finished(root, key, cell, entries)
        if path is None:
            continue
        manifest = strict_json((path / "manifest.json").read_text())
        if manifest["cell"] != cell or manifest["cell_id"] != key:
            raise ValueError("attempt contract mismatch")
        lines.extend(canonical(normalize(row, manifest)) + b"\n" for row in read_rows(path, cell))
    atomic(out, b"".join(lines))
    return len(lines)


def status(root, contract):
    summary = {"state": state_of(root), "progress": {}}
    for key, cell in contract["cells"].items():
        completed = 0
        for i in (2, 1):
            candidate = safe_run_path(attempt_path(root, key, i) / "results.jsonl")
            if candidate.exists():
                with candidate.open("rb") as f:
                    completed = sum(1 for line in f if line.endswith(b"\n"))
                break
        summary["progress"][key] = dict(finished=completed, total=cell["games"])
    return summary


def wait(root):
    while True:
        state = state_of(root)
        if state == "complete":
            return
        if state != "running":
            raise RuntimeError(f"campaña incompleta ({state})")
        time.sleep(10)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["run", "wait", "status", "verify", "collect"])
    parser.add_argument("--exp", choices=campaign.IDS, required=True)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--state-only", action="store_true")
    args = parser.parse_args()
    root = run_root(args.exp)
    access.check_phase(args.exp, check_contract=False)
    contract = campaign.load_contract(args.exp)
    campaign.check_resources(contract, record=args.command in ("run", "verify", "collect"),
                             revalidate=args.command == "run")
    if args.command == "status":
        print(state_of(root) if args.state_only else json.dumps(status(root, contract)))
    elif args.command == "wait":
        wait(root)
    elif args.command == "run":
        from dwm.eval.prereg import verify as check_prereg
        check_prereg(args.exp)
        gates.check(args.exp)
        runtime.preflight(args.jobs)
        run_cells(root, contract, args.jobs)
    elif args.command == "verify":
        verify(root, contract)
        print("verified", len(contract["cells"]), "cells")
    else:
        if not args.out:
            parser.error("--out required")
        print("collected", collect(root, contract, args.out), "rows")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, RuntimeError, OSError) as exc:
        raise SystemExit(f"campaña incompleta · {exc}")
