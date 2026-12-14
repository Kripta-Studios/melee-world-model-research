"""Foreground T12 sessions. One allocation, one immutable bundle, one job at a time."""
from __future__ import annotations

from contextlib import contextmanager
import fcntl
import hashlib
import math
import os
from pathlib import Path
import secrets
import shutil
import signal
import threading
import time

from dwm.cloud import endpoint
from dwm.registry import access
from dwm.registry.records import records, sha, file_sha
from dwm.train import lease


def _budget(rows, now, duration, hold_usd):
    if (type(duration) is not int or not 3600 <= duration <= 24 * 3600
            or type(hold_usd) not in (int, float) or not 0 <= hold_usd <= lease.CAP):
        raise ValueError("invalid session budget")
    if (lease.lease_time(rows, now, requested=duration) != duration
            or lease.bound(duration) + hold_usd > lease.remaining(rows)):
        raise ValueError("requested duration exceeds remaining time or shared budget")
    return lease.bound(duration)


def _bundle(path, expected):
    """Pin each upload chunk before billing. A changed input is never transmitted."""
    if (not isinstance(expected, str) or not endpoint.HASH.fullmatch(expected)
            or path.is_symlink() or not path.is_file() or not 1 <= path.stat().st_size <= endpoint.MAX_ARCHIVE):
        raise ValueError("unapproved archive")
    size = path.stat().st_size
    hashes, overall = [], hashlib.sha256()
    with path.open("rb") as src:
        while chunk := src.read(endpoint.CHUNK):
            hashes.append(hashlib.sha256(chunk).digest())
            overall.update(chunk)
    if expected != overall.hexdigest() or path.stat().st_size != size:
        raise ValueError("wrong archive digest")
    expanded = endpoint.unpack(path)
    return dict(name="code.tar", size=size, sha256=expected), hashes, expanded


def _destination(dest):
    g = Path(os.environ["G"])
    roots = (g / "dwm-ckpt/offsite", g / "dwm-data/technical")
    if (not dest.is_absolute() or dest.resolve() != dest or dest.is_symlink() or dest.exists()
            or not any(root in dest.parents for root in roots)):
        raise ValueError("results require a new, isolated destination")
    dest.mkdir(mode=0o700, parents=True, exist_ok=False)


class Client(lease.Transport):
    def __init__(self, active, grant, chunks, *, connect):
        super().__init__(active, grant, None, connect=connect)
        self.name, self.until, self.rate = active.name, active.until, active.rate
        self._chunks = chunks
        self._next = 1
        self._last_check = time.monotonic()
        self._running = False
        self._closed = False

    @property
    def remaining_s(self):
        return max(0, int(self.until - endpoint.RETURN_MARGIN - time.time()))

    def _guard(self):
        if self._closed:
            raise RuntimeError("session is closed")
        self.lease.verify_time(endpoint.CLOSE_MARGIN)
        if time.monotonic() - self._last_check >= 90:
            p = self.lease.pod()
            if not p or p["status"] != "RUNNING":
                raise RuntimeError("unexpected worker state")
            self.lease.check(p)
            self._last_check = time.monotonic()

    def send(self, path, data=None, *, binary=False):
        self._guard()
        if path.startswith("/input/"):
            index, remainder = divmod(int(path.rsplit("/", 1)[1]), endpoint.CHUNK)
            if (remainder or not 0 <= index < len(self._chunks)
                    or hashlib.sha256(data).digest() != self._chunks[index]):
                raise ValueError("archive changed before upload")
        return super().send(path, data, binary=binary)

    def status(self, *, tries=6):
        for i in range(tries):
            try:
                reply = self.send("/state")
            except lease.ServiceError as error:
                if error.status in (401, 403) or i + 1 == tries:
                    raise
                time.sleep(4)
                continue
            if not isinstance(reply, dict) or reply.get("state") not in {
                    "receiving", "verifying", "ready", "running", "collecting", "success", "failed"}:
                raise ValueError("worker rejected archive or release")
            return reply
        raise TimeoutError("transfer endpoint unavailable")

    def _upload(self, archive, item):
        self.upload([archive], [item])
        while True:
            state = self.status()
            if state["state"] == "ready" and state["seq"] == 0 and state["offsets"] == [item["size"]]:
                return
            if state["state"] != "verifying" or not self.remaining_s:
                raise RuntimeError("worker did not accept the archive")
            time.sleep(2)

    def _start(self, job, payload, seq, checksum):
        for attempt in range(4):
            try:
                response = self.send(f"/start/{seq}/{job}", payload)
                if response.get("accepted") is not True:
                    raise ValueError("job not accepted")
                return
            except lease.ServiceError as err:
                if err.status in (400, 401, 403, 404) or attempt == 3:
                    raise
                state = self.status()
                if (state["seq"], state["job"], state["payload_sha"]) == (seq, job, checksum):
                    return
                if state["seq"] != seq - 1:
                    raise ValueError("unexpected sequence after job request")
                time.sleep(2)

    def _monitor(self, job, seq, checksum, callback):
        last, pid = None, None
        while True:
            state = self.status()
            phase = state["state"]
            if ((state["seq"], state["job"], state["payload_sha"]) != (seq, job, checksum)
                    or phase not in ("running", "collecting", "success", "failed")
                    or type(state["age_s"]) is not int or state["age_s"] < 0):
                raise ValueError("misaligned job status")
            complete = phase in ("success", "failed")
            counts = endpoint.progress(state)
            now = time.monotonic()
            if callback is not None and (last is None or now-last >= 15 or complete
                                         or "pid" in counts and counts["pid"] != pid):
                event = dict(job=job, status=phase, stage=job, age_s=state["age_s"])
                event.update(counts)
                callback(event)
                last, pid = now, counts.get("pid", pid)
            if complete:
                return state
            # Report a newly published worker PID promptly, without spending
            # an extra full heartbeat waiting for a short job to finish.
            interval = 1 if state["age_s"] < 15 or phase == "collecting" else 5
            time.sleep(min(interval, max(1, self.remaining_s)))

    def _download(self, seq, state, dest):
        files = state["files"]
        size = endpoint.manifest(files)
        if min(shutil.disk_usage(p).free for p in (dest, "/mnt/c")) < size + 15 * 2**30:
            raise OSError("insufficient free return space")
        for i, row in enumerate(files):
            path = dest / row["name"]
            if path.resolve() != path or not path.is_relative_to(dest):
                raise ValueError("result outside destination")
            path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            temp = dest / f".{i}.partial"
            with temp.open("xb") as dst:
                while dst.tell() < row["size"]:
                    offset = dst.tell()
                    for retry in range(6):
                        try:
                            chunk = self.send(f"/output/{seq}/{i}/{offset}", binary=True)
                            if len(chunk) != min(endpoint.CHUNK, row["size"]-offset):
                                raise lease.ServiceError("size")
                            break
                        except lease.ServiceError as err:
                            if err.status in (400, 401, 403, 404) or retry == 5:
                                raise
                            time.sleep(2)
                    dst.write(chunk)
                dst.flush()
                os.fsync(dst.fileno())
            if file_sha(temp) != row["sha256"]:
                raise ValueError("invalid result digest")
            # Exclusive, same-filesystem publication. Incomplete files stay hidden.
            os.link(temp, path)
            temp.unlink()

    def run(self, job: str, payload: bytes, dest: Path, progress=None) -> dict:
        """Return verified files, including on an ordinary nonzero worker exit."""
        endpoint.validate(job, payload)
        if self._running or self._closed or progress is not None and not callable(progress):
            raise RuntimeError("client unavailable or invalid callback")
        self.lease.verify_time(endpoint.RETURN_MARGIN + 5)
        dest = Path(dest)
        _destination(dest)
        seq = self._next
        checksum = hashlib.sha256(payload).hexdigest()
        self._running = True
        try:
            self.lease.note("requested", job=job, ordinal=seq, payload_sha256=checksum)
            self._start(job, payload, seq, checksum)
            result = self._monitor(job, seq, checksum, progress)
            code, duration = result["exit"], result["duration"]
            if (type(code) is not int or not -255 <= code <= 255 or
                    (code == 0) != (result["state"] == "success")
                    or type(duration) not in (int, float) or not math.isfinite(duration) or duration < 0):
                raise ValueError("invalid worker receipt")
            self._download(seq, result, dest)
            receipt = dict(job=job, lease=self.name, ordinal=seq, payload_sha256=checksum,
                           exit=code, files=result["files"], duration=duration)
            self.lease.note("received", job=job, ordinal=seq, sha256=sha(result["files"]),
                            receipt_sha256=sha(receipt), success=code == 0, seconds=duration)
            self._next += 1
            return receipt
        finally:
            self._running = False


@contextmanager
def _foreground(active):
    """Also bound time spent in the caller between jobs. Never leave a pod idle."""
    def interrupt(signum, frame):
        if signum == signal.SIGALRM:
            raise TimeoutError("reserved time for removal")
        raise InterruptedError("foreground request interrupted")

    if threading.current_thread() is not threading.main_thread() or any(signal.getitimer(signal.ITIMER_REAL)):
        raise RuntimeError("requires an exclusive foreground timer")
    signals = (signal.SIGTERM, signal.SIGHUP, signal.SIGINT, signal.SIGALRM)
    before = {s: signal.getsignal(s) for s in signals}
    try:
        for s in signals:
            signal.signal(s, interrupt)
        signal.setitimer(signal.ITIMER_REAL, max(.01, active.until - time.time() - endpoint.CLOSE_MARGIN))
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        for s, handler in before.items():
            signal.signal(s, handler)


@contextmanager
def session(archive: Path, sha256: str, *, duration: int, hold_usd: float):
    """One foreground RunPod allocation. No automatic reallocation on failure."""
    access.need("STOP-3", "T-F0-12 offsite")
    archive = Path(archive)
    item, chunks, expanded = _bundle(archive, sha256)
    if min(shutil.disk_usage(p).free for p in ("/mnt/c", os.environ["G"])) < 22 * 2**30:
        raise OSError("insufficient local return storage")
    ledger = access.registry() / "runpod_costs.jsonl"
    lock_path = ledger.with_suffix(".lock")
    if ledger.is_symlink() or lock_path.is_symlink():
        raise ValueError("unexpected ledger link")
    code = Path(endpoint.__file__).read_text(encoding="utf-8")
    if lease.CHUNK != endpoint.CHUNK:
        raise ValueError("transport chunk size mismatch")
    with lock_path.open("ab") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        rows = records(ledger) if ledger.exists() else []
        _budget(rows, time.time(), duration, hold_usd)
        price = lease.catalog(lease.api)
        name = "f1-" + secrets.token_hex(12)
        grant = secrets.token_urlsafe(36)
        active = lease.Lease(ledger, name, provider=lease.api)
        now = active.started = time.time()
        maximum = _budget(rows, now, duration, hold_usd)
        active.until = int(now) + duration
        active.limit = duration
        spec = dict(grant=hashlib.sha256(grant.encode()).hexdigest(), stop_at=active.until,
                    sha256=sha256, size=item["size"])
        config = lease.designed_request(name, active.until, code, spec)
        transfer = dict(stage="T-F0-12", archive=sha256, bytes=item["size"], expanded_bytes=expanded)
        with _foreground(active):
            active.note("reserved", maximum=maximum, seconds=duration, hold_usd=hold_usd,
                        rate=price, transfer=transfer, io_sha256=hashlib.sha256(code.encode()).hexdigest(),
                        manager_sha256=file_sha(Path(__file__)), started=now, stop_at=active.until)
            client = None
            try:
                active.deploy(config)
                client = Client(active, grant, chunks, connect=lease.request)
                client._upload(archive, item)
                active.note("uploaded", payload_sha256=sha256, bytes=item["size"])
                yield client
            finally:
                if client is not None:
                    client._closed = True
                for s in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT, signal.SIGALRM):
                    signal.signal(s, signal.SIG_IGN)
                active.terminate()
                closed, = [r for r in records(ledger) if r["lease"] == name and r["event"] == "closed"]
                if not closed["removed"] or (closed["allocated"] and not closed["exited"]):
                    raise RuntimeError("removal or EXITED confirmation missing")
