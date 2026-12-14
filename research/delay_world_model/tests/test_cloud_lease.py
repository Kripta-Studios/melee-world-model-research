"""Offline T12 transport and billing. No sockets, provider, credentials, models or GPU."""
import ast
import hashlib
import io
import json
import os
import signal
import tarfile
import time
from types import SimpleNamespace

import pytest

from dwm.cloud import endpoint, lease_client
from dwm.registry.records import append, records, file_sha, sha
from dwm.train import lease


_JOB = b"""
from pathlib import Path
import os, sys, json, time
job, payload, output = sys.argv[1:]
out = Path(output)
assert Path.cwd().name == 'session'
assert 'UNRELATED_TEST_ENV' not in os.environ
assert int(os.environ['DWM_JOB_DEADLINE']) > time.time()
data = json.loads(Path(payload).read_bytes() or b'{}')
(out/'status.json').write_text(json.dumps(dict(stage=job, tick=7, rows=2, pid=os.getpid(),
                                              elapsed_s=.5, score=1, arbitrary='not for progress')))
(out/'nested').mkdir()
(out/'nested'/'worker.exit').write_text('0')
(out/'nested'/'results.jsonl').write_text(json.dumps(data))
(out/'empty.log').touch()
if job == 'cell':
    (out/'telemetry-1.json.gz').write_bytes(b'A' * (4*2**20+37))
    sys.exit(7)
"""


def _archive(tmp_path, extra=()):
    path = tmp_path / "session.tar.gz"
    with tarfile.open(path, "w:gz") as tar:
        for name, body in [("bootstrap.py", _JOB), ("python/libx.so.5", b"fixture"), *extra]:
            member = tarfile.TarInfo(name)
            if body is None:
                member.type = tarfile.SYMTYPE
                member.linkname = "bootstrap.py"
                tar.addfile(member)
            else:
                member.size = len(body)
                tar.addfile(member, io.BytesIO(body))
    return path


class _Provider:
    """Run only the synthetic bootstrap. Use the same binary request router as serve()."""
    def __init__(self, path):
        self.path = path
        self.events = []
        self.id = "t12synthetic"
        self.pod = self.job = None
        self.drop = set()
        self.corrupt = False

    def __call__(self, op, path, body=None):
        self.events.append((op, path))
        if op == "GET" and path.startswith("/catalog/gpus?"):
            return dict(gpus=[dict(id=lease.GPU, availability="HIGH", memory=24, secure=True,
                                   price={"secure": .89})])
        if (op, path) == ("POST", "/pods"):
            assert self.pod is None
            assert not body["startSsh"] and not body["startJupyter"] and body["ports"] == ["8301/http"]
            assert body["cloud"] == "SECURE" and body["gpu"]["count"] == 1
            assert body["image"] == lease.IMAGE and body["gpu"]["id"] == lease.GPU
            assert body["mounts"] == {"persistent": {"path": "/workspace", "size": lease.VOLUME}}
            self.pod = dict(body, id=self.id, status="RUNNING", cost=.89)
            spec = ast.literal_eval(body["cmd"][0].rsplit("\nserve(", 1)[1].rsplit(")", 1)[0])
            self.path.mkdir()
            self.job = endpoint.Job(self.path, spec)
            if "create" in self.drop:
                raise lease.ServiceError("network")
            return self.pod
        if (op, path) == ("GET", "/pods"):
            return dict(pods=[self.pod, dict(name="unrelated", id="untouched")])
        if path.startswith("/billing/"):
            assert self.pod is None
            return dict(records=[dict(podId=self.id, totalAmount=.12)])
        if op == "GET" and path == "/pods/" + self.id:
            if self.pod is None:
                raise lease.ServiceError(404)
            return self.pod
        if op == "POST" and path == f"/pods/{self.id}/action":
            assert body == {"action": "stop"}
            self.pod["status"] = "EXITED"
        elif op == "DELETE" and path == f"/pods/{self.id}":
            assert self.pod["status"] == "EXITED"
            self.pod = None
        else:
            pytest.fail("unexpected provider request")
        return {}

    def request(self, host, method, path, headers, body, *, binary, timeout, maximum):
        assert host == self.id + "-8301.proxy.runpod.net"
        assert "Authorization" not in headers
        code, result = endpoint.route(self.job, method, path, headers, body or b"")
        if code != 200:
            raise lease.ServiceError(code)
        if path in self.drop:
            self.drop.remove(path)
            raise lease.ServiceError("network")
        assert binary == isinstance(result, bytes)
        if binary:
            assert len(result) <= maximum
            if self.corrupt:
                return b"!" + result[1:]
        return result


@pytest.fixture
def local(tmp_path, isolated, monkeypatch):
    p = _Provider(tmp_path / "workspace")
    monkeypatch.setattr(lease, "api", p)
    monkeypatch.setattr(lease, "request", p.request)
    monkeypatch.setattr(lease, "DEADLINE", time.time() + 24*3600)
    monkeypatch.setattr(lease.shutil, "disk_usage", lambda _: SimpleNamespace(free=100 * 2**30))
    sleep = time.sleep
    monkeypatch.setattr(lease.time, "sleep", lambda s: sleep(min(.005, s)))
    monkeypatch.setenv("UNRELATED_TEST_ENV", "not passed to the worker")
    append(isolated["DWM_REG"] / "access_log.jsonl", dict(event="open", stop="STOP-3"))
    archive = _archive(tmp_path)
    ledger = isolated["DWM_REG"] / "runpod_costs.jsonl"
    return SimpleNamespace(provider=p, archive=archive, ledger=ledger,
                           dest=isolated["DWM_CKPT"] / "offsite/technical",
                           session=lambda: lease_client.session(archive, file_sha(archive),
                                                                duration=5*3600, hold_usd=1.))


def _removed(f):
    rows = records(f.ledger)
    assert rows[-1]["event"] == "closed" and rows[-1]["removed"] and rows[-1]["exited"]
    assert rows[-1]["charged_upper_usd"] >= .12 and f.provider.pod is None
    events = f.provider.events
    assert events.count(("POST", "/pods")) == 1 and events.count(("DELETE", "/pods/t12synthetic")) == 1
    assert events[-2] == ("GET", "/pods/t12synthetic")


def test_offline_roundtrips_and_partial_recovery(local):
    p = local.provider
    p.drop = {"/input/0/0", "/start/2/cell", "/output/2/4/0"}
    news = []
    with local.session() as client:
        assert client.remaining_s > 4*3600 and client.rate == .89
        assert client.lease.limit == 5*3600
        with pytest.raises(BlockingIOError):
            with local.session():
                pytest.fail("concurrent rental")
        first = client.run("bootstrap", b"{}", local.dest / "boot")
        assert first["exit"] == 0 and first["ordinal"] == 1 and first["lease"] == client.name
        with pytest.raises(ValueError):
            client.run("bootstrap", b"", local.dest / "boot")
        with pytest.raises(ValueError):
            client.run("other", b"", local.dest / "bad")
        with pytest.raises(ValueError):
            client.run("cell", b"{}", local.dest.parent.parent / "outside")
        second = client.run("cell", b'{"lane":17}', local.dest / "batch", news.append)
        assert second["exit"] == 7 and second["ordinal"] == 2 and second["duration"] >= 0
        assert news and news[-1]["pid"] > 0 and news[-1]["tick"] == 7 and news[-1]["rows"] == 2
        assert all(set(r) <= {"job", "stage", "status", "age_s", "tick", "pid", "rows", "elapsed_s"}
                   for r in news)
        for row in second["files"]:
            file = local.dest / "batch" / row["name"]
            assert file_sha(file) == row["sha256"] and file.stat().st_size == row["size"]
        assert json.loads((local.dest / "batch/nested/results.jsonl").read_bytes()) == {"lane": 17}
        assert not p.drop
        assert client.run("diagnostic", b"", local.dest / "diag")["exit"] == 0
    _removed(local)
    with pytest.raises(RuntimeError):
        client.run("cell", b"", local.dest / "late")
    received = [x for x in records(local.ledger) if x["event"] == "received"]
    assert [r["success"] for r in received] == [True, False, True]
    assert received[1]["receipt_sha256"] == sha(second)
    assert client.grant not in local.ledger.read_text()


@pytest.mark.parametrize("reason", ["aborted", "corrupt", "ambiguous"])
def test_always_closes_only_its_allocation(local, reason):
    p = local.provider
    if reason == "ambiguous":
        p.drop = {"create"}
    old = signal.getsignal(signal.SIGTERM)
    exception = {"aborted": InterruptedError, "corrupt": ValueError, "ambiguous": lease.ServiceError}[reason]
    with pytest.raises(exception):
        with local.session() as client:
            if reason == "aborted":
                raise InterruptedError("simulated foreground interruption")
            p.corrupt = True
            client.run("cell", b"{}", local.dest)
    _removed(local)
    assert not any(signal.getitimer(signal.ITIMER_REAL)) and signal.getsignal(signal.SIGTERM) == old
    assert not any(r["event"] == "received" for r in records(local.ledger))


def test_pending_request_or_mismatched_sha_never_bills(local):
    with pytest.raises(ValueError):
        with lease_client.session(local.archive, "0"*64, duration=3600, hold_usd=0):
            pytest.fail("wrong checksum")
    append(local.ledger, dict(event="reserved", lease="prior"))
    with pytest.raises(RuntimeError):
        with local.session():
            pytest.fail("unresolved allocation")
    assert local.provider.events == []


def test_hold_and_absolute_stop():
    now = lease.DEADLINE - 10*3600
    rows = [dict(lease="prior", event="reserved"), dict(lease="prior", event="closed", charged_upper_usd=6.),
            dict(lease="prior", event="provider_billing", totals={"totalAmount": 7.})]
    assert lease_client._budget(rows, now, 8*3600, 4.) == lease.bound(8*3600)
    for duration, hold in ((8*3600, 5.), (9*3600+2800, 0), (12, 0), (3600, float("nan")),
                           (3600, -1), (3600, True), (3600.0, 2)):
        with pytest.raises(ValueError):
            lease_client._budget(rows, now, duration, hold)


@pytest.mark.parametrize("name,body", [("../escape", b"x"), ("/absolute", b"x"), ("a\\b", b"x"),
                                      ("a/b", None), ("bootstrap.py", b"x"), (".env", b"test")])
def test_reject_unsafe_archive_members(tmp_path, name, body):
    path = _archive(tmp_path, [(name, body)])
    with pytest.raises(ValueError):
        lease_client._bundle(path, file_sha(path))


def test_strict_release_and_heartbeat(tmp_path):
    for name in ("../item.json", "./abc.log", "x/.env", "weights.pt", "x.bin", ".h/x.txt",
                 "a b/name.json", "/log.pid", "hidden/.file.json"):
        with pytest.raises(ValueError):
            endpoint.manifest([dict(name=name, size=1, sha256="1"*64)])
    path = tmp_path / "out"
    path.mkdir()
    (path / "a.json").symlink_to(tmp_path / "anything")
    with pytest.raises(ValueError):
        endpoint.collect(path)
    assert endpoint.progress(dict(score=1, rows=True, stage="diagnostic 1", tick=-1, pid=0, elapsed_s=.1)) == {
        "elapsed_s": .1}
    for body in (b"[]", b"plain", b'{"x":1,"x":1}', b'{"x":1e9999}', b'{"x":NaN}', b"a"*(endpoint.CHUNK+1)):
        with pytest.raises(ValueError):
            endpoint.validate("startup", body)


def test_endpoint_enforces_digest_and_deadline(tmp_path):
    grant = "test-seat"
    spec = dict(stop_at=int(time.time())+3600, grant=hashlib.sha256(grant.encode()).hexdigest(),
                size=10, sha256="0"*64)
    job = endpoint.Job(tmp_path, spec)
    assert endpoint.route(job, "GET", "/state", {}, b"")[0] == 403
    headers = {"X-Transfer": grant}
    assert endpoint.route(job, "POST", "/input/0/0", headers, b"x")[0] == 400
    assert endpoint.route(job, "GET", "/other", headers, b"")[0] == 404
    with pytest.raises(ValueError):
        job.write(1, b"x")
    job.spec["stop_at"] = int(time.time()) + endpoint.RETURN_MARGIN - 1
    with pytest.raises(ValueError):
        job.write(0, b"x")


def test_archive_collision_and_changed_chunk_never_sent(tmp_path, local):
    bad = _archive(tmp_path, [("python", b"conflict")])
    with pytest.raises(ValueError, match="conflicting"):
        lease_client._bundle(bad, file_sha(bad))
    archive = _archive(tmp_path)
    with local.session() as client:
        with pytest.raises(ValueError, match="changed before upload"):
            client.send("/input/0/0", b"changed")
        remote = local.provider.job
        assert file_sha(remote.archive) == file_sha(archive)
        assert remote.status()["seq"] == 0
    _removed(local)


def test_running_updates_pid_before_fifteen_seconds(monkeypatch):
    clock = [0]
    ready = {1, 2, 3, 4}
    def fake():
        t = clock[0]
        extra = {"pid": 23, "tick": t} if t in ready else {}
        return dict(state="running" if t < 5 else "success", seq=1, job="cell", payload_sha="a"*64,
                    age_s=t, score=1, text="ignored", **extra)
    monkeypatch.setattr(lease_client.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(lease_client.time, "sleep", lambda delay: clock.__setitem__(0, clock[0]+delay))
    events = []
    client = SimpleNamespace(status=fake, remaining_s=1800)
    lease_client.Client._monitor(client, "cell", 1, "a"*64, events.append)
    assert [r["age_s"] for r in events] == [0, 1, 5]
    assert events[1] == dict(job="cell", stage="cell", status="running", tick=1, age_s=1, pid=23)


def test_acknowledgment_replay_never_starts_an_extra_job(local):
    with local.session() as client:
        client.run("bootstrap", b"{}", local.dest)
        job = local.provider.job
        assert job.start(1, "bootstrap", b"{}") == {"accepted": True}
        assert job.status()["state"] == "success"
        with pytest.raises(ValueError):
            job.start(1, "bootstrap", b'{"a":1}')
        with pytest.raises(ValueError):
            job.start(3, "diagnostic", b"{}")
        assert job.status()["seq"] == 1
    _removed(local)
