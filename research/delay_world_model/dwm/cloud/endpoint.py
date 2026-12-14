"""Self-contained, single-session T12 worker, embedded in the pod request.

The only executable is the precommitted archive's bootstrap.py. Subsequent
requests specify an enumerated job and a JSON document passed as a file.
"""
from __future__ import annotations

import hashlib
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tarfile
import threading
import time


JOBS = ("bootstrap", "G-ARNES", "G-RNG", "G-ORACULOS", "startup", "preflight", "cell", "diagnostic")
CHUNK = 4 * 2**20
MAX_ARCHIVE = 2800 * 2**20
MAX_EXPANDED = 16 * 2**30
RETURN_MARGIN = 900
CLOSE_MARGIN = 180
HASH = re.compile("[0-9a-f]{64}")
OUTPUT = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]*\.(?:json|jsonl|log|txt|json\.gz|pid|exit|sha256|md)")
DIRECTORY = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]*")
MEMBER = re.compile(r"[a-zA-Z0-9_+.@,=-]+")


def digest(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def _parts(name):
    if not isinstance(name, str) or not 1 <= len(name) <= 512:
        raise ValueError("invalid relative name")
    parts = name.split("/")
    if any(not 1 <= len(p) <= 255 or p in (".", "..") for p in parts):
        raise ValueError("invalid path component")
    return parts


def _source(name):
    parts = _parts(name)
    if any(not MEMBER.fullmatch(p) or p.lower() in {".env", ".git", ".ssh", ".aws"}
           or p.lower().startswith(".env.") for p in parts):
        raise ValueError("unapproved archive member")


def _result(name):
    *folders, base = _parts(name)
    if any(not DIRECTORY.fullmatch(p) for p in folders) or not OUTPUT.fullmatch(base):
        raise ValueError("unapproved result name")


def unpack(archive, target=None):
    """Same streaming preflight on the client and extraction on the worker."""
    seen, files, parents = set(), set(), set()
    total = 0
    bootstrap = False
    if target is not None:
        target.mkdir(mode=0o700)
    with tarfile.open(archive, mode="r|gz", bufsize=2**20) as tar:
        for m in tar:
            _source(m.name)
            if (m.name in seen or len(seen) >= 200_000 or m.size < 0 or m.issparse()
                    or m.type not in (tarfile.DIRTYPE, tarfile.REGTYPE, tarfile.AREGTYPE)
                    or m.isdir() and m.size or m.linkname):
                raise ValueError("unexpected archive member")
            folders = [m.name[:match.start()] for match in re.finditer("/", m.name)]
            if any(parent in files for parent in folders) or m.isfile() and m.name in parents:
                raise ValueError("conflicting archive paths")
            parents.update(folders)
            if m.isfile():
                files.add(m.name)
            seen.add(m.name)
            total += m.size
            if total > MAX_EXPANDED:
                raise ValueError("archive exceeds expansion limit")
            if m.name == "bootstrap.py":
                bootstrap = m.isfile() and m.size > 0
            if target is None:
                continue
            path = target / m.name
            if m.isdir():
                path.mkdir(exist_ok=True, parents=True, mode=0o700)
                continue
            path.parent.mkdir(exist_ok=True, parents=True, mode=0o700)
            with tar.extractfile(m) as body, path.open("xb") as dst:
                shutil.copyfileobj(body, dst, length=2**20)
                if dst.tell() != m.size:
                    raise ValueError("incomplete archive member")
            path.chmod(0o700 if m.mode & 0o100 else 0o600)
    if not bootstrap:
        raise ValueError("missing bootstrap.py")
    return total


def _json(raw):
    def unique(pairs):
        obj = dict(pairs)
        if len(pairs) != len(obj):
            raise ValueError("duplicate key")
        return obj

    def number(x):
        v = float(x)
        if not math.isfinite(v):
            raise ValueError("invalid number")
        return v

    return json.loads(raw.decode("utf-8"), object_pairs_hook=unique, parse_constant=number, parse_float=number)


def validate(job, payload):
    if job not in JOBS or not isinstance(payload, bytes) or len(payload) > CHUNK:
        raise ValueError("unknown job or oversized payload")
    if payload and not isinstance(_json(payload), dict):
        raise ValueError("expected a JSON object")


def progress(data):
    """Filter independently on both sides. Never forward a log line."""
    fields = {}
    if not isinstance(data, dict):
        return fields
    for k in ("tick", "rows", "pid", "elapsed_s"):
        v = data.get(k)
        if type(v) is int and (1 if k == "pid" else 0) <= v < 2**63:
            fields[k] = v
        elif k == "elapsed_s" and type(v) is float and 0 <= v < 2**63:
            fields[k] = v
    if data.get("stage") in (*JOBS, "running"):
        fields["stage"] = data["stage"]
    return fields


def manifest(files):
    if type(files) is not list or len(files) > 1500:
        raise ValueError("invalid release count")
    seen, total = set(), 0
    for row in files:
        if type(row) is not dict or set(row) != {"name", "size", "sha256"}:
            raise ValueError("invalid release entry")
        name, size, checksum = row["name"], row["size"], row["sha256"]
        _result(name)
        if (name in seen or type(size) is not int or not 0 <= size <= 200 * 2**20
                or not isinstance(checksum, str) or not HASH.fullmatch(checksum)):
            raise ValueError("invalid release metadata")
        seen.add(name)
        total += size
    if total > 6 * 2**30:
        raise ValueError("release too large")
    return total


def _regular(root, path):
    if (path.resolve() != path or not path.is_relative_to(root) or not path.is_file()
            or path.stat().st_nlink != 1):
        raise ValueError("unapproved result file")


def collect(folder):
    if folder.resolve() != folder or not folder.is_dir():
        raise ValueError("invalid output root")
    files = []
    for path in sorted(folder.rglob("*")):
        if path.is_symlink():
            raise ValueError("output links forbidden")
        if path.is_dir():
            if not DIRECTORY.fullmatch(path.name):
                raise ValueError("invalid output directory")
            continue
        name = path.relative_to(folder).as_posix()
        _result(name)
        _regular(folder, path)
        if len(files) >= 1500 or path.stat().st_size > 200 * 2**20:
            raise ValueError("release limits exceeded")
        files.append(dict(name=name, size=path.stat().st_size, sha256=digest(path)))
    manifest(files)
    return files


class Job:
    """Single writer. Sequence numbers make a lost start response retriable."""

    def __init__(self, workspace, spec):
        if (not HASH.fullmatch(spec["grant"]) or not HASH.fullmatch(spec["sha256"])
                or type(spec["size"]) is not int or not 1 <= spec["size"] <= MAX_ARCHIVE
                or type(spec["stop_at"]) is not int):
            raise ValueError("unexpected session specification")
        root = Path(workspace)
        if not root.is_dir() or root.resolve() != root:
            raise ValueError("invalid worker directory")
        self.spec = spec
        self.code = root / "session"
        self.spool = root / "transfer"
        self.spool.mkdir(mode=0o700)
        self.archive = self.spool / "code.tar"
        self.archive.touch(mode=0o600, exist_ok=False)
        self.lock = threading.Lock()
        self.phase, self.seq, self.name = "receiving", 0, None
        self.payload_sha = self.exit = self.folder = self.duration = None
        self.files = []
        self.started = time.monotonic()

    def _time(self):
        return self.spec["stop_at"] - RETURN_MARGIN - time.time()

    def status(self):
        with self.lock:
            state = dict(state=self.phase, seq=self.seq, job=self.name, payload_sha=self.payload_sha,
                         offsets=[self.archive.stat().st_size], exit=self.exit, duration=self.duration,
                         age_s=int(time.monotonic()-self.started), files=self.files)
            if self.folder is not None:
                path = self.folder / "status.json"
                try:
                    _regular(self.folder, path)
                    with path.open("rb") as f:
                        raw = f.read(16385)
                    if len(raw) <= 16384:
                        state.update(progress(_json(raw)))
                except (OSError, ValueError, RecursionError):
                    pass  # The worker may still be writing this heartbeat.
            return state

    def write(self, offset, data):
        with self.lock:
            if (self._time() <= 0 or self.phase != "receiving" or offset != self.archive.stat().st_size
                    or not 0 < len(data) <= CHUNK or offset + len(data) > self.spec["size"]):
                raise ValueError("invalid upload")
            with self.archive.open("ab") as dst:
                dst.write(data)
            return {"received": offset + len(data)}

    def install(self):
        with self.lock:
            if self.phase != "receiving":
                return {"accepted": True}
            if self._time() <= 0 or self.archive.stat().st_size != self.spec["size"]:
                raise ValueError("incomplete upload")
            self.phase = "verifying"
            threading.Thread(target=self._unpack, daemon=True).start()
            return {"accepted": True}

    def _unpack(self):
        try:
            if digest(self.archive) != self.spec["sha256"]:
                raise ValueError("archive checksum mismatch")
            unpack(self.archive, self.code)
            final = "ready"
        except Exception:
            final = "invalid"
        with self.lock:
            self.phase = final

    def start(self, seq, job, payload):
        validate(job, payload)
        checksum = hashlib.sha256(payload).hexdigest()
        with self.lock:
            if (self.seq, self.name, self.payload_sha) == (seq, job, checksum):
                return {"accepted": True}
            if (self._time() <= 0 or self.phase not in ("ready", "success", "failed")
                    or seq != self.seq + 1 or seq > 9999):
                raise ValueError("unexpected job order")
            path = self.spool / str(seq)
            path.mkdir(mode=0o700)
            payload_path = path / "payload.json"
            with payload_path.open("xb") as dst:
                dst.write(payload)
            self.folder = path / "out"
            self.folder.mkdir(mode=0o700)
            self.phase, self.seq, self.name, self.payload_sha = "running", seq, job, checksum
            self.started, self.files = time.monotonic(), []
            self.exit = self.duration = None
            threading.Thread(target=self._execute, args=(payload_path,), daemon=True).start()
            return {"accepted": True}

    def _execute(self, payload_path):
        code = 125
        try:
            env = {k: v for k, v in os.environ.items() if k in {
                "PATH", "HOME", "LD_LIBRARY_PATH", "NVIDIA_VISIBLE_DEVICES", "NVIDIA_DRIVER_CAPABILITIES",
                "CUDA_VISIBLE_DEVICES", "CUDA_HOME", "LANG", "LC_ALL", "VIRTUAL_ENV"}}
            env.update(PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1", PYTHONPATH=str(self.code),
                       CUBLAS_WORKSPACE_CONFIG=":4096:8", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                       MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1", PIP_DISABLE_PIP_VERSION_CHECK="1",
                       PIP_NO_INDEX="1", UV_OFFLINE="1", HF_HUB_OFFLINE="1",
                       DWM_JOB_DEADLINE=str(self.spec["stop_at"] - RETURN_MARGIN))
            if self._time() > 0:
                proc = subprocess.Popen([sys.executable, "-B", "-u", "bootstrap.py", self.name,
                                         str(payload_path), str(self.folder)], cwd=self.code, env=env,
                                        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                        stderr=subprocess.DEVNULL, start_new_session=True)
                try:
                    code = proc.wait(timeout=max(0., self._time()))
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    proc.wait()
                    code = 124
        except Exception:
            code = 125
        with self.lock:
            self.phase = "collecting"
            self.duration = time.monotonic() - self.started
        try:
            files = collect(self.folder)
            state = "success" if code == 0 else "failed"
        except Exception:
            state, files = "invalid", []
        with self.lock:
            self.phase, self.files, self.exit = state, files, code

    def read(self, seq, index, offset):
        with self.lock:
            if (self.phase not in ("success", "failed") or self.seq != seq
                    or not 0 <= index < len(self.files) or not 0 <= offset < self.files[index]["size"]):
                raise ValueError("result unavailable")
            path = self.folder / self.files[index]["name"]
            _regular(self.folder, path)
            with path.open("rb") as src:
                src.seek(offset)
                return src.read(CHUNK)


def route(job, method, path, headers, body):
    """Shared by the HTTP handler and socket-free transport tests."""
    if not hmac.compare_digest(hashlib.sha256(headers.get("X-Transfer", "").encode()).hexdigest(),
                               job.spec["grant"]):
        return 403, {}
    if method == "GET" and not body:
        if path == "/state":
            return 200, job.status()
        match = re.fullmatch(r"/output/([0-9]{1,4})/([0-9]{1,4})/([0-9]{1,12})", path)
        if match:
            return 200, job.read(*map(int, match.groups()))
    if method == "POST":
        if len(body) > CHUNK or hashlib.sha256(body).hexdigest() != headers.get("X-Checksum"):
            return 400, {}
        if path == "/start" and not body:
            return 200, job.install()
        match = re.fullmatch(r"/input/0/([0-9]{1,12})", path)
        if match:
            return 200, job.write(int(match[1]), body)
        match = re.fullmatch(r"/start/([0-9]{1,4})/([a-zA-Z0-9-]+)", path)
        if match:
            return 200, job.start(int(match[1]), match[2], body)
    return 404, {}


def serve(spec):
    os.umask(0o077)
    if "ANTHROPIC_API_KEY" in os.environ:
        raise RuntimeError("unexpected provider environment")
    job = Job("/workspace", spec)

    class Service(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def dispatch(self):
            self.connection.settimeout(35)
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 <= length <= CHUNK:
                    raise ValueError("unexpected request length")
                body = self.rfile.read(length)
                if len(body) != length:
                    raise ValueError("truncated request")
                status, result = route(job, self.command, self.path, self.headers, body)
            except (OSError, ValueError, TypeError, RecursionError):
                status, result = 400, {}
            binary = isinstance(result, bytes)
            data = result if binary else json.dumps(result, allow_nan=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/octet-stream" if binary else "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "private, no-store, no-transform")
            self.end_headers()
            self.wfile.write(data)

        do_GET = do_POST = dispatch

    ThreadingHTTPServer(("0.0.0.0", 8301), Service).serve_forever()
