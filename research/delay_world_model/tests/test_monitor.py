"""Supervisor alarms with fake clocks, resources and workers only."""
import fcntl
import subprocess

import pytest

from dwm.farm import monitor
from dwm.registry.records import append, canonical, publication, records, sha


@pytest.fixture
def root(isolated, monkeypatch):
    root = isolated["DWM_RUNS"] / "F0-profile"
    root.mkdir()
    monkeypatch.setattr(monitor, "_resources", lambda: (monitor.RAM_MIN, monitor.DISK_MIN))
    return root


def _cells(root, arms):
    cells = [dict(exp_id=root.name, arm=arm, block=i, games=48) for i, arm in enumerate(arms)]
    contract = dict(exp_id=root.name, cells={sha(c): c for c in cells})
    publication(root / "manifest.json", canonical(dict(contract=contract, sha256=sha(contract))))
    return cells


def _attempt(root, cell, attempt=1, *, failed=False, code=0):
    append(root / "attempts.jsonl", dict(exp_id=root.name, cell_id=sha(cell), attempt_id=attempt,
                                        status="FAILED" if failed else "COMPLETE", exit_code=code))


def _resolve(root, digest):
    monitor.resolve(root, digest, review="council-17", remediation="fixed cause, reviewed run-17")


class Worker:
    """Only wait is supported. A signal or kill would fail the test."""
    pid = 1234567

    def __init__(self, root, monkeypatch, steps, code=0):
        self.cell, = _cells(root, ["Es"])
        self.path = root / sha(self.cell) / "attempt-1"
        publication(self.path / "worker.pid", f"{self.pid}\n".encode())
        self.clock = 0
        self.calls = 0
        self.steps = iter(steps)
        self.code = code
        monkeypatch.setattr(monitor, "monotonic", lambda: self.clock)

    def wait(self, timeout=None):
        self.calls += 1
        step = next(self.steps, None)
        if step is None:
            return self.code
        assert timeout == 5
        self.clock, data = step
        if callable(data):
            data()
        elif data:
            with (self.path / "results.jsonl").open("ab") as stream:
                stream.write(data)
        raise subprocess.TimeoutExpired("synthetic", timeout)

    def run(self):
        return monitor.wait_worker(self, self.path, self.cell)


def test_stall_counts_only_complete_lines_and_never_ends_worker(root, monkeypatch, capsys):
    w = Worker(root, monkeypatch, [(2500, b'\xffsecret\n'), (5199, b'{"score":1'),
                                   (5200, b'}'), (6000, b'\n')], code=23)
    assert w.run() == 23 and w.calls == 5
    alert, = records(root / "ALERT")
    assert alert["reason"] == "stalled"
    assert alert["details"] == dict(cell_id=sha(w.cell), attempt_id=1, rows=1, idle_seconds=2700)
    assert all(word not in canonical(alert) for word in (b"secret", b"score"))
    assert (w.path / "results.jsonl").read_bytes() == b'\xffsecret\n{"score":1}\n'
    assert capsys.readouterr() == ("", "")
    with pytest.raises(RuntimeError, match="stalled"):
        monitor.assert_launchable(root)


def test_long_game_progress_and_resource_boundaries(root, monkeypatch):
    w = Worker(root, monkeypatch, [(2699, b"\n"), (5398, b"\n"), (8097, b"partial")])
    assert w.run() == 0
    assert monitor.RAM_MIN == 2 * 1024**3 and monitor.DISK_MIN == 15 * 1024**3
    monitor.assert_launchable(root)
    with monitor.launch_slot(root):
        with (root / "monitor.lock").open("rb") as other:
            with pytest.raises(BlockingIOError):
                fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
    assert not (root / "ALERT").exists()


@pytest.mark.parametrize("dr,dd,reason", [(-1, 0, "mem_available"), (0, -1, "disk_free")])
def test_resource_alarm_latches_until_explicit_resolution(root, monkeypatch, dr, dd, reason):
    def low():
        monkeypatch.setattr(monitor, "_resources", lambda: (monitor.RAM_MIN + dr, monitor.DISK_MIN + dd))

    w = Worker(root, monkeypatch, [(5, low), (10, b"ok\n")])
    assert w.run() == 0 and w.calls == 3
    item, = records(root / "ALERT")
    assert item["reason"] == reason
    digest = item["sha256"]
    assert digest == sha({k: v for k, v in item.items() if k != "sha256"})
    with pytest.raises(RuntimeError, match="still active"):
        _resolve(root, digest)
    monkeypatch.setattr(monitor, "_resources", lambda: (monitor.RAM_MIN, monitor.DISK_MIN))
    with pytest.raises(RuntimeError, match=reason):
        with monitor.launch_slot(root):
            pytest.fail("launched past alarm")
    with pytest.raises(ValueError):
        _resolve(root, "0" * 64)
    with pytest.raises(ValueError):
        monitor.resolve(root, digest, review="  ", remediation="done")
    with (root / "supervisor.lock").open("ab") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with pytest.raises(BlockingIOError):
            _resolve(root, digest)
    _resolve(root, digest)
    with pytest.raises(ValueError):
        _resolve(root, digest)
    monitor.assert_launchable(root)
    low()
    with pytest.raises(RuntimeError, match=reason):
        monitor.assert_launchable(root)
    a, b, c = records(root / "ALERT")
    assert a == item and b["event"] == "RESOLVED" and b["details"]["review"] == "council-17"
    assert b["previous_sha256"] == digest and c["previous_sha256"] == b["sha256"]
    with pytest.raises(ValueError):
        _resolve(root, digest)


def test_error_rate_by_attempt_and_arm_resume_only_at_new_error(root):
    cells = _cells(root, ["A"] * 50 + ["Es"])
    for cell in cells[:49]:
        _attempt(root, cell)
    _attempt(root, cells[49], failed=True, code=-1)
    monitor.inspect_errors(root)
    monitor.assert_launchable(root)  # 1/50 is exactly 2 percent
    _attempt(root, cells[50], failed=True, code=42)
    monitor.inspect_errors(root)
    alert, = records(root / "ALERT")
    assert alert["reason"] == "error_rate"
    assert alert["details"] == dict(arm="Es", errors=1, attempts=1)
    with pytest.raises(RuntimeError, match="error_rate"):
        monitor.assert_launchable(root)
    _resolve(root, alert["sha256"])
    monitor.assert_launchable(root)
    _attempt(root, cells[50], 2)
    monitor.inspect_errors(root)
    monitor.assert_launchable(root)
    _attempt(root, cells[49], 2, failed=True, code=1)
    # Simulate restart after append but before inspect_errors.
    with pytest.raises(RuntimeError, match="error_rate"):
        monitor.assert_launchable(root)
    assert records(root / "ALERT")[-1]["details"] == dict(arm="A", errors=2, attempts=51)


def test_incomplete_is_error_integrity_rejection_is_void_no_game_inspection(root):
    ok, void, partial = _cells(root, ["A"] * 3)
    for cell, n in [(ok, 48), (void, 48), (partial, 47)]:
        path = root / sha(cell) / "attempt-1"
        publication(path / "results.jsonl", b'{"wm_fail":7,"fallback_frames":7}\n' * n)
        publication(path / "summary.json", b"opaque")
        _attempt(root, cell, failed=cell != ok)
        monitor.inspect_errors(root)
        if cell != partial:
            assert not (root / "ALERT").exists()
    alert, = records(root / "ALERT")
    assert alert["details"] == dict(arm="A", errors=1, attempts=3)


def test_fail_closed_on_unavailable_resources_or_changed_alert(root, monkeypatch):
    def broken():
        raise OSError("no counter")
    monkeypatch.setattr(monitor, "_resources", broken)
    with pytest.raises(RuntimeError, match="resource_probe"):
        monitor.assert_launchable(root)
    alert, = records(root / "ALERT")
    alert["reason"] = "modified"
    (root / "ALERT").write_bytes(canonical(alert) + b"\n")
    with pytest.raises(ValueError, match="ALERT"):
        monitor.assert_launchable(root)


def test_clean_stop(root):
    (root / "STOP").touch()
    with pytest.raises(RuntimeError, match="STOP"):
        monitor.assert_launchable(root)
    assert not (root / "ALERT").exists()


@pytest.mark.parametrize("name", ["monitor.lock", "STOP", "ALERT", "ALERT.sha256", "attempts.jsonl"])
def test_never_follow_links_or_launch_in_another_root(root, tmp_path, name):
    outside = tmp_path / "outside"
    outside.write_bytes(b"untouched")
    (root / name).symlink_to(outside)
    with pytest.raises(ValueError):
        monitor.assert_launchable(root)
    with pytest.raises(ValueError):
        monitor.assert_launchable(tmp_path)
    assert outside.read_bytes() == b"untouched"


def test_unsafe_progress_path_stops_next_launch_and_waits(root, tmp_path, monkeypatch):
    w = Worker(root, monkeypatch, [(1, None)], code=7)
    (w.path / "results.jsonl").symlink_to(tmp_path / "absent")
    assert w.run() == 7 and w.calls == 2
    assert records(root / "ALERT")[0]["reason"] == "progress_probe"
    with pytest.raises(RuntimeError, match="progress_probe"):
        monitor.assert_launchable(root)


@pytest.mark.parametrize("filename", ["ALERT", "ALERT.sha256"])
@pytest.mark.parametrize("damage", ["deleted", "lost_event", "torn_write"])
def test_missing_or_truncated_alert_cannot_resume(root, monkeypatch, filename, damage):
    def alarm():
        with monkeypatch.context() as patch:
            patch.setattr(monitor, "_resources", lambda: (0, monitor.DISK_MIN))
            with pytest.raises(RuntimeError, match="mem_available"):
                monitor.assert_launchable(root)
        return records(root / "ALERT")[-1]["sha256"]

    _resolve(root, alarm())
    digest = alarm()
    path = root / filename
    data = path.read_bytes()
    assert len(data.splitlines()) == 3
    if damage == "deleted":
        path.unlink()
    elif damage == "lost_event":
        # A complete, valid prefix ending in RESOLVED would otherwise permit a launch.
        path.write_bytes(b"".join(data.splitlines(keepends=True)[:-1]))
    else:
        path.write_bytes(data[:-1])
    with pytest.raises(ValueError, match="ALERT"):
        monitor.assert_launchable(root)
    with pytest.raises(ValueError, match="ALERT"):
        _resolve(root, digest)


@pytest.mark.parametrize("first", [True, False])
def test_interrupted_publication_never_implicitly_repairs_or_releases(root, monkeypatch, first):
    def alarm():
        with monkeypatch.context() as patch:
            patch.setattr(monitor, "_resources", lambda: (0, monitor.DISK_MIN))
            monitor.assert_launchable(root)

    if not first:
        with pytest.raises(RuntimeError, match="mem_available"):
            alarm()
        digest = records(root / "ALERT")[0]["sha256"]
    operation = "publication" if first else "append"
    original = getattr(monitor, operation)

    def interrupted(path, content):
        if path.name == "ALERT":
            raise InterruptedError("synthetic interruption between writes")
        original(path, content)

    with monkeypatch.context() as patch:
        patch.setattr(monitor, operation, interrupted)
        with pytest.raises(InterruptedError):
            if first:
                alarm()
            else:
                _resolve(root, digest)
    witness = root / "ALERT.sha256"
    before = witness.read_bytes()
    assert len(before.splitlines()) == (1 if first else 2)
    with pytest.raises(ValueError, match="ALERT"):
        monitor.assert_launchable(root)
    assert witness.read_bytes() == before
    assert (root / "ALERT").exists() == (not first)
