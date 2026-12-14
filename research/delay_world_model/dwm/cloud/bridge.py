"""One local supervisor, one controller and one remote cell at a time.

The controller owns an exclusive queue for the lifetime of camp.sh. The
detached supervisor binds a request to the sealed cell's ID and reserves
that attempt before the controller may dispatch it. Only the supervisor can
publish an attempt under DWM_RUNS. Recovery reuses the verified response.
"""
from contextlib import contextmanager
import fcntl
import os
from pathlib import Path
import re
import shutil
import tempfile
import time

from dwm.farm import monitor
from dwm.farm.integrity import cell_id, safe_run_path, strict_json
from dwm.registry.records import canonical, file_sha, publication, sha, utc


_EXPERIMENTS = ("F0-smoke", "F0-profile", "F0a", "F0b", "F0c")
_MIRRORED = ("exec_mode", "code_rev", "adapter_rev", "data_sha", "rival_sha", "rng",
             "sim_rev", "module_sha")
_WORKER = {"manifest.json", "worker.pid", "worker.log", "thermal.json"}
_RESULTS = {"results.jsonl", "summary.json"}
_POLL = 0.2
_START_SECONDS = 30


def _reason(reason):
    if type(reason) is not str or not reason.strip() or not reason.isprintable():
        raise ValueError("the lease refusal requires a reason")
    return reason


class NotDispatched(RuntimeError):
    """Only invoke may attest that a local lease check prevented any send."""

    def __init__(self, reason):
        self.reason = _reason(reason)
        super().__init__(reason)


def _base():
    base = Path(os.environ["G"]) / "dwm-data"
    if base != Path(os.environ["DWM_DATA"]) or not base.is_absolute():
        raise ValueError("foreign cloud transport root")
    return base / "technical"


def _directory(path):
    base = _base()
    if (path == base or not path.is_relative_to(base) or path.resolve(strict=True) != path
            or not path.is_dir()):
        raise ValueError("expected an isolated technical directory")
    return path


def _queue():
    return _directory(Path(os.environ["DWM_CLOUD_QUEUE"]))


def validate(exp, jobs):
    if exp not in _EXPERIMENTS or type(jobs) is not int or jobs != 1:
        raise ValueError("cloud transport requires an approved F0 campaign and one job")
    _queue()


def _file(path):
    if path.is_symlink() or not path.is_file() or path.stat().st_nlink != 1:
        raise ValueError("missing, linked or nonregular transport artifact")
    return path


@contextmanager
def _locked(directory):
    """Keep control files invisible to readers until their exclusive write is durable."""
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield fd
    finally:
        os.close(fd)


def _publish(path, value):
    with _locked(path.parent) as fd:
        publication(path, canonical(value))
        os.fsync(fd)


def _read(path):
    with _locked(path.parent):
        data = _file(path).read_bytes()
    value = strict_json(data)
    if not isinstance(value, dict) or canonical(value) != data:
        raise ValueError("invalid transport record")
    return value


def _active(queue):
    # camp.sh uses setsid. The worker's parent PID does not identify the
    # controller. A process-owned lock is released even after SIGKILL.
    with _file(queue / "driver.lock").open("rb") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        return False


def _identity(manifest, cell, attempt):
    if type(attempt) is not int or attempt not in (1, 2):
        raise ValueError("invalid cloud attempt")
    validate(cell["exp_id"], manifest["jobs"])
    expected = dict(cell=cell, cell_id=cell_id(cell), attempt_id=attempt, jobs=1,
                    **{k: cell[k] for k in _MIRRORED})
    actual = {k: v for k, v in manifest.items() if k not in ("utc", "host", "env_info")}
    if (canonical(actual) != canonical(expected) or not isinstance(manifest.get("env_info"), dict)
            or any(not isinstance(manifest.get(k), str) or not manifest[k] for k in ("host", "utc"))):
        raise ValueError("cloud attempt manifest mismatch")
    return expected["cell_id"] + "-" + str(attempt)


def _reservation(queue, payload, previous):
    return dict(queue=queue.relative_to(_base()).as_posix(), request_sha256=sha(payload),
                previous_refusal_sha256=previous)


def _refusal(queue, token, reservation):
    refusal = _read(queue / (token + ".refused"))
    if (set(refusal) != {"schema", "reservation_sha256", "reason", "utc"}
            or refusal["schema"] != "dwm-lease-refusal/1" or refusal["reservation_sha256"] != sha(reservation)
            or type(refusal["utc"]) is not str or not refusal["utc"]
            or _read(queue / (token + ".claimed")) != dict(request_sha256=reservation["request_sha256"])
            or (queue / (token + ".reply")).exists() or (queue / "failed.json").exists()):
        raise ValueError("ambiguous cloud lease refusal")
    _reason(refusal["reason"])
    return refusal


def _chain(path, cell, attempt):
    """Follow only paired controller/supervisor refusals with a durable ACK.

    Return the current unresolved reservation, or its next unused filename.
    Names cover the same scientific attempt across multiple controller leases.
    """
    prefix = "cloud-" + path.name[-1] + "."
    names = {p.name for p in path.parent.glob(prefix + "*")}
    token = cell_id(cell) + "-" + str(attempt)
    previous = None
    index = 1
    while True:
        stem = prefix if index == 1 else f"{prefix}{index}."
        marker = safe_run_path(path.parent / (stem + "json"))
        witness = safe_run_path(path.parent / (stem + "refusal"))
        if not names:
            return marker, previous, None
        if marker.name not in names:
            raise ValueError("incomplete cloud reservation chain")
        names.remove(marker.name)
        claim = _read(marker)
        queue = _directory(_base() / claim["queue"])
        payload = _read(queue / (token + ".request"))
        if (claim != _reservation(queue, payload, previous) or payload["exp"] != cell["exp_id"]
                or _identity(payload["manifest"], cell, attempt) != token):
            raise ValueError("cloud reservation changed")
        if witness.name not in names:
            if names:
                raise ValueError("unresolved earlier cloud reservation")
            return marker, previous, (queue, payload, token, witness)
        names.remove(witness.name)
        refusal = _refusal(queue, token, claim)
        previous = sha(refusal)
        if (queue == _queue() or _read(witness) != refusal
                or _read(queue / (token + ".ack")) != dict(refusal_sha256=previous)):
            raise ValueError("cloud lease refusal is incomplete, changed or reused")
        index += 1


def _binding(path, cell, attempt, *, recovery=False):
    root = safe_run_path(Path(os.environ["DWM_RUNS"]) / cell["exp_id"])
    key = cell_id(cell)
    if safe_run_path(path) != root / key / f"attempt-{attempt}" or path.exists() and not recovery:
        raise ValueError("wrong or existing cloud attempt")
    data = _read(safe_run_path(root / "manifest.json"))
    contract = data["contract"]
    if (data["sha256"] != sha(contract) or type(data["jobs"]) is not int or data["jobs"] != 1
            or contract["exp_id"] != cell["exp_id"] or canonical(contract["cells"].get(key)) != canonical(cell)):
        raise ValueError("cloud cell differs from local campaign")
    return root


def _receipt(source, queue, payload):
    """Bind the callback's verified directory to the request before acknowledging it."""
    source = _directory(source)
    if source.is_relative_to(queue) or queue.is_relative_to(source):
        raise ValueError("response overlaps the cloud queue")
    if (source / "worker.exit").exists() or (source / "worker.exit").is_symlink():
        raise ValueError("only the local supervisor may publish the worker exit")
    raw = _file(source / "response.json").read_bytes()
    response = strict_json(raw)
    if (not isinstance(response, dict) or set(response) != {"exit_code", "alert"}
            or type(response["exit_code"]) is not int or type(response["alert"]) is not bool):
        raise ValueError("invalid cloud response")
    path = _directory(source / "attempt")
    request = payload["manifest"]
    cell = request["cell"]
    allowed = _WORKER | _RESULTS
    if cell["telemetry"]:
        allowed.update(f"telemetry-{i}.json.gz" for i in range(cell["lanes"]))
    names = {p.name for p in path.iterdir()}
    if (not _WORKER <= names <= allowed or response["exit_code"] == 0 and not _RESULTS <= names):
        raise ValueError("incomplete or unexpected cloud artifacts")
    hashes = {name: file_sha(_file(path / name)) for name in sorted(names)}
    _identity(_read(path / "manifest.json"), cell, request["attempt_id"])
    if not re.fullmatch(rb"[1-9][0-9]*\n", (path / "worker.pid").read_bytes()):
        raise ValueError("invalid remote worker PID")
    if response["exit_code"] == 0:
        summary = _read(path / "summary.json")
        expected = dict(cell_id=request["cell_id"], attempt_id=request["attempt_id"], games=cell["games"])
        for field, name in (("manifest_sha256", "manifest.json"), ("results_sha256", "results.jsonl")):
            if field in summary or summary.get("schema") == "dwm-cell-summary/1":
                expected[field] = hashes[name]
        if canonical({k: summary.get(k) for k in expected}) != canonical(expected):
            raise ValueError("remote summary belongs to another attempt")
    return dict(request_sha256=sha(payload), source=source.relative_to(_base()).as_posix(),
                files=hashes, response_sha256=file_sha(source / "response.json"), **response)


def _monitor(path, *, remote_alert=False):
    root = path.parent.parent
    with monitor._locked(root):
        history = monitor._history(root)
        if not history or history[-1]["event"] != "ALERT":
            alarm = ("remote_alert", {}) if remote_alert else monitor._resource_alarm()
            if alarm:
                monitor._record(root, history, "ALERT", alarm[0], cell_id=path.parent.name,
                                attempt_id=int(path.name[-1]), **alarm[1])


def _install(path, payload, queue, reply):
    from dwm.farm import supervisor

    source = _base() / reply["source"]
    if canonical(_receipt(source, queue, payload)) != canonical(reply):
        raise ValueError("cloud receipt changed")
    # Never expose a partial attempt to resumption or copy worker.exit.
    with tempfile.TemporaryDirectory(prefix=".receive-", dir=path.parent) as work:
        stage = safe_run_path(Path(work) / "attempt")
        stage.mkdir()
        for name, digest in reply["files"].items():
            origin = _file(source / "attempt" / name)
            with origin.open("rb") as src, (stage / name).open("xb") as dst:
                shutil.copyfileobj(src, dst)
                dst.flush()
                os.fsync(dst.fileno())
            if file_sha(stage / name) != digest:
                raise ValueError("cloud artifact changed during import")
        code, _ = supervisor.stored_thermal(stage)
        if code != reply["exit_code"]:
            raise ValueError("remote thermal exit mismatch")
        with _locked(stage) as fd:
            os.fsync(fd)
        if reply["alert"]:
            _monitor(path, remote_alert=True)
        with _locked(path.parent) as fd:
            if safe_run_path(path).exists():
                raise FileExistsError("cloud attempt already exists")
            stage.rename(path)
            os.fsync(fd)
    return code


def _receive(path, payload, queue, token, *, recovery=False):
    answer = queue / (token + ".reply")
    refusal = queue / (token + ".refused")
    check_at = time.monotonic() + monitor.POLL_SECONDS
    while not answer.exists() and not refusal.exists():
        if (queue / "failed.json").exists() or not _active(queue):
            if answer.exists() or refusal.exists():
                break
            raise RuntimeError("cloud controller stopped without a verified reply")
        # Remote wait_worker observes the actual worker and row progress.
        # Keep the local resource alarm active throughout the transfer.
        if time.monotonic() >= check_at:
            _monitor(path)
            check_at = time.monotonic() + monitor.POLL_SECONDS
        time.sleep(_POLL)
    ack = queue / (token + ".ack")
    if (queue / "failed.json").exists():
        raise ValueError("ambiguous response after a transport failure")
    if refusal.exists():
        if recovery or path.exists():
            raise ValueError("missing local refusal witness or conflicting attempt")
        marker, _, pending = _chain(path, payload["manifest"]["cell"], payload["manifest"]["attempt_id"])
        if pending is None or pending[:3] != (queue, payload, token):
            raise ValueError("unbound cloud lease refusal")
        record = _refusal(queue, token, _read(marker))
        _publish(pending[3], record)
        _publish(ack, dict(refusal_sha256=sha(record)))
        raise NotDispatched(record["reason"])
    reply = _read(answer)
    expected = dict(reply_sha256=sha(reply))
    if recovery and path.exists():
        # A crash can land between the atomic directory rename and the ACK.
        hashes = {p.name: file_sha(_file(p)) for p in path.iterdir() if p.name != "worker.exit"}
        if reply["request_sha256"] != sha(payload) or hashes != reply["files"]:
            raise ValueError("installed cloud attempt changed before archival")
        code = reply["exit_code"]
    else:
        code = _install(path, payload, queue, reply)
    if recovery and ack.exists():
        if _read(ack) != expected:
            raise ValueError("cloud acknowledgement changed")
    else:
        _publish(ack, expected)
    return code


def recover(path, cell, attempt):
    """Import a previously reserved response, even under a new controller."""
    _, previous, pending = _chain(path, cell, attempt)
    if pending is None:
        if previous is not None and path.exists():
            raise ValueError("unexpected attempt after a lease refusal")
        return
    _binding(path, cell, attempt, recovery=True)
    queue, payload, token, _ = pending
    _receive(path, payload, queue, token, recovery=True)


def execute(path, cell, attempt, *, manifest) -> int:
    """Reserve and submit exactly once. Only a worker exit consumes an attempt."""
    token = _identity(manifest, cell, attempt)
    queue = _queue()
    root = _binding(path, cell, attempt)
    payload = dict(exp=cell["exp_id"], manifest=manifest)
    deadline = time.monotonic() + _START_SECONDS
    while not (queue / "ready.json").exists():
        if time.monotonic() >= deadline:
            raise RuntimeError("cloud controller did not register")
        time.sleep(_POLL)
    with monitor.launch_slot(root):
        if not _active(queue) or (queue / "failed.json").exists():
            raise RuntimeError("cloud controller unavailable")
        marker, previous, pending = _chain(path, cell, attempt)
        if pending is not None:
            raise ValueError("cloud attempt already reserved")
        _publish(marker, _reservation(queue, payload, previous))
        _publish(queue / (token + ".request"), payload)
    return _receive(path, payload, queue, token)


def _dispatch(queue, request, invoke):
    payload = _read(request)
    if set(payload) != {"exp", "manifest"}:
        raise ValueError("invalid cloud payload")
    manifest = payload["manifest"]
    cell, attempt = manifest["cell"], manifest["attempt_id"]
    token = _identity(manifest, cell, attempt)
    if request.name != token + ".request" or payload["exp"] != cell["exp_id"]:
        raise ValueError("cloud request mismatch")
    path = Path(os.environ["DWM_RUNS"]) / payload["exp"] / cell_id(cell) / f"attempt-{attempt}"
    root = _binding(path, cell, attempt)
    marker, previous, pending = _chain(path, cell, attempt)
    reservation = _reservation(queue, payload, previous)
    if pending is None or _read(marker) != reservation:
        raise ValueError("cloud request is not reserved")
    with monitor.launch_slot(root):
        _publish(queue / (token + ".claimed"), dict(request_sha256=sha(payload)))
    request_copy = strict_json(canonical(payload))
    try:
        source = invoke(request_copy)
    except NotDispatched as refusal:
        if type(refusal) is not NotDispatched:
            raise
        record = dict(schema="dwm-lease-refusal/1", reservation_sha256=sha(reservation),
                      reason=refusal.reason, utc=utc())
        _publish(queue / (token + ".refused"), record)
        return queue / (token + ".ack"), dict(refusal_sha256=sha(record))
    reply = _receipt(source, queue, payload)
    _publish(queue / (token + ".reply"), reply)
    return queue / (token + ".ack"), dict(reply_sha256=sha(reply))


def drive(proc, invoke) -> int:
    """Serve the lifetime of the direct camp.sh child, including detached work.

    invoke receives exactly {exp, manifest} and returns a verified Path with
    response.json and attempt/. Only an explicit NotDispatched(reason)
    raised before sending permits a fresh reservation in another queue.
    """
    queue = _queue()
    if any(queue.iterdir()):
        raise ValueError("cloud controller requires a fresh queue")
    pending = None
    sent = set()
    with (queue / "driver.lock").open("xb") as owner:
        fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _publish(queue / "ready.json", dict(jobs=1))
        while proc.poll() is None:
            try:
                if pending:
                    if not pending[0].exists():
                        time.sleep(_POLL)
                        continue
                    if _read(pending[0]) != pending[1]:
                        raise ValueError("cloud acknowledgement mismatch")
                    if "refusal_sha256" in pending[1]:
                        break
                    pending = None
                requests = set(queue.glob("*.request")) - sent
                if requests:
                    if len(requests) != 1:
                        raise ValueError("overlapping cloud requests")
                    request, = requests
                    sent.add(request)
                    pending = _dispatch(queue, request, invoke)
                    continue
            except Exception as error:
                _publish(queue / "failed.json", dict(error=type(error).__name__))
                break
            time.sleep(_POLL)
    code = proc.wait()
    if code == 0 and ((queue / "failed.json").exists() or pending and
                      ("refusal_sha256" in pending[1] or _read(pending[0]) != pending[1])):
        raise RuntimeError("camp exited without a valid cloud acknowledgement")
    return code
