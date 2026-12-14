"""T-F0-12 supervisor handoff and worker monitoring, only synthetic processes."""
import os
from pathlib import Path
import subprocess

import pytest

from dwm.farm import monitor, supervisor as sup
from dwm.registry.records import records, canonical, publication, sha


@pytest.mark.parametrize("lock", ["supervisor.lock", "launch.lock"])
def test_resume_before_preflight_does_not_expose_previous_state(isolated, lock):
    root = sup.run_root("F0-smoke")
    root.mkdir()
    sup.write_state(root, "interrupted")
    assert sup.state_of(root) == "interrupted"
    with sup.locked(root / lock):
        assert sup.state_of(root) == "running"
    assert sup.state_of(root) == "interrupted"
    if lock == "supervisor.lock":
        sup.write_state(root, "running")
        # A stale PID may even point at a live process, but it no longer
        # owns the supervisor lock.
        assert sup.state_of(root) == "interrupted"
    else:
        publication(root / "supervisor.pid", f"{os.getpid()}\n".encode())
        assert sup.state_of(root) == "interrupted"


@pytest.mark.parametrize("exp", ["F0-smoke", "F0-profile"])
def test_technical_limit_cannot_be_bypassed(isolated, make_contract, fake_results, exp):
    root = sup.run_root(exp)
    with pytest.raises(ValueError, match="one job"):
        sup.run_cells(root, make_contract(exp), 2, fake_results)
    assert not root.exists()


@pytest.fixture
def prepared(isolated, make_contract, monkeypatch):
    root, contract = sup.run_root("F0-smoke"), make_contract("F0-smoke")
    monkeypatch.setattr(monitor, "_resources", lambda: (monitor.RAM_MIN, monitor.DISK_MIN))
    monkeypatch.setattr(sup, "gpu_summary", lambda: "mock")
    monkeypatch.setattr(sup.thermal, "before_launch", lambda guard: guard() or {"synthetic": True})
    monkeypatch.setattr(sup.thermal, "after_exit", lambda info: dict(before=info, delta_sw_us=152))
    return root, contract


def test_alert_between_preflight_and_spawn_consumes_no_attempt(prepared, monkeypatch):
    root, contract = prepared

    def stop_after_preflight(jobs, *, owned_root):
        assert jobs == 1 and root == owned_root and sup.state_of(root) == "running"
        monkeypatch.setattr(monitor, "_resources", lambda: (monitor.RAM_MIN, monitor.DISK_MIN - 1))

    monkeypatch.setattr(sup.runtime, "preflight", stop_after_preflight)
    monkeypatch.setattr(sup.subprocess, "Popen", lambda *a, **k: pytest.fail("unexpected launch"))
    with pytest.raises(RuntimeError, match="ALERT disk_free"):
        sup.run_cells(root, contract, 1)
    assert sup.state_of(root) == "interrupted"
    assert not sup.attempts(root) and not list(root.glob("*/attempt-*"))
    assert [r["reason"] for r in records(root / "ALERT")] == ["disk_free"]


def test_worker_lock_lifetime_pid_and_reviewed_recovery(prepared, monkeypatch, fake_results):
    root, contract = prepared
    key, cell = next(iter(contract["cells"].items()))
    started = []
    preflight = []

    class Child:
        pid = 123456

        def __init__(self, cmd, **kwargs):
            assert sup._in_use(root / "monitor.lock")
            path = Path(cmd[cmd.index("--out") + 1])
            assert path == sup.attempt_path(root, key, len(started)+1)
            assert (path / "manifest.json").is_file()
            assert "--dwm" in cmd and "--no-graph" in cmd and "--telemetry" in cmd
            assert cmd[cmd.index("--workers") + 1] == "1"
            started.append(path)

        def wait(self, *, timeout):
            assert timeout == monitor.POLL_SECONDS and not sup._in_use(root / "monitor.lock")
            assert (started[-1] / "worker.pid").read_bytes() == b"123456\n"
            if len(started) == 1:
                return 22
            return fake_results(started[-1], cell, 2)

    monkeypatch.setattr(sup.subprocess, "Popen", Child)
    monkeypatch.setattr(sup.runtime, "preflight", lambda n, *, owned_root: preflight.append((n, owned_root)))
    with pytest.raises(RuntimeError, match="ALERT error_rate"):
        sup.run_cells(root, contract, 1)
    assert preflight == [(1, root)] and len(started) == 1
    assert (started[0] / "worker.exit").read_bytes() == b"22\n"
    assert sup.state_of(root) == "interrupted"
    with pytest.raises(RuntimeError, match="ALERT error_rate"):
        sup.run_cells(root, contract, 1)
    assert len(started) == 1
    event, = records(root / "ALERT")
    monitor.resolve(root, event["sha256"], review="synthetic", remediation="recovered")
    sup.run_cells(root, contract, 1)
    assert preflight == [(1, root)] * 2 and len(started) == 2
    assert [a["status"] for a in sup.attempts(root)] == ["FAILED", "COMPLETE"]
    assert [a["thermal"]["delta_sw_us"] for a in sup.attempts(root)] == [152, 152]
    assert sup.state_of(root) == "complete" and sup.verify(root, contract)
    (started[1] / "worker.pid").write_bytes(b"1111\n")
    with pytest.raises(ValueError, match="changed"):
        sup.verify(root, contract)


@pytest.mark.parametrize("cut", ["exit", "archive"])
def test_interrupted_thermal_exit_restores_original_measurement_once(prepared, monkeypatch, fake_results, cut):
    root, contract = prepared
    key, cell = next(iter(contract["cells"].items()))
    path = sup.attempt_path(root, key, 1)
    calls = []

    class Worker:
        pid = 123456

        def __init__(self, *args, **kwargs):
            calls.append(1)

        def wait(self, *, timeout):
            return fake_results(path, cell)

    def interrupt(*args):
        raise InterruptedError("synthetic archive interruption")

    def publish(target, payload):
        if target.name == "worker.exit":
            interrupt()
        publication(target, payload)

    monkeypatch.setattr(sup.subprocess, "Popen", Worker)
    monkeypatch.setattr(sup.runtime, "preflight", lambda *a, **k: None)
    monkeypatch.setattr(sup.runtime, "owns_process", lambda pid, path: False)
    with monkeypatch.context() as m:
        if cut == "exit":
            m.setattr(sup, "publication", publish)
        else:
            m.setattr(sup, "append", interrupt)
        with pytest.raises(InterruptedError, match="synthetic archive"):
            sup.run_cells(root, contract, 1)
    assert not sup.attempts(root) and sup.state_of(root) == "interrupted"
    original = (path / "thermal.json").read_bytes()
    assert (path / "worker.exit").exists() == (cut == "archive")
    with monkeypatch.context() as m:
        m.setattr(sup.thermal, "after_exit", lambda *a: pytest.fail("measured again"))
        m.setattr(sup.thermal, "before_launch", lambda *a: pytest.fail("launched again"))
        sup.run_cells(root, contract, 1)
    entry, = sup.attempts(root)
    assert calls == [1] and sup.verify(root, contract)
    assert entry["status"] == "COMPLETE" and entry["attempt_id"] == 1
    assert entry["thermal"] == dict(before={"synthetic": True}, delta_sw_us=152)
    assert (path / "thermal.json").read_bytes() == original
    assert (path / "worker.exit").read_bytes() == b"0\n"
    assert not sup.attempt_path(root, key, 2).exists()
    changed = dict(entry, thermal={"delta_sw_us": 0})
    with pytest.raises(ValueError, match="thermal"):
        sup.finished(root, key, cell, [changed])
    (path / "thermal.json").write_bytes(original + b" ")
    with pytest.raises(ValueError, match="changed"):
        sup.verify(root, contract)


@pytest.mark.parametrize("name", ["launch.lock", "supervisor.pid", "supervisor.log"])
def test_launcher_retains_existing_files_and_does_not_follow_links(isolated, tmp_path, name):
    archive = isolated["DWM_EXP"] / "F0-smoke"
    archive.mkdir(parents=True, exist_ok=True)
    publication(archive / "contract.json", b"{}")
    root = sup.run_root("F0-smoke")
    root.mkdir()
    other = tmp_path / "elsewhere"
    other.write_bytes(b"untouched\n")
    (root / name).symlink_to(other)
    script = Path(os.environ["DWM"]) / "scripts/launch_bg.sh"
    run = subprocess.run(["bash", script, "F0-smoke", "1"], capture_output=True, timeout=10)
    assert run.returncode == 2
    assert other.read_bytes() == b"untouched\n" and list(root.iterdir()) == [root / name]


def test_profile_guard_checks_seal_rebuilds_required_ram_and_rejects_provisional(isolated, tmp_path):
    scripts = Path(os.environ["DWM"]) / "scripts"
    directory = isolated["DWM_EXP"] / "F0-profile"

    def guard(*args):
        return subprocess.run(["bash", scripts / "mem_guard.sh", *args], text=True, capture_output=True)

    def publish(**extra):
        data = dict(schema="dwm-profile/1", games=336, smoke=dict(games=8), jobs=1,
                    cells=[dict(n=48, resources=dict(rss_budget_bytes=1024**3)) for _ in range(7)],
                    max_rss_bytes=1024**3, memory_budget_bytes=3 * 1024**3, reserve_bytes=2 * 1024**3)
        data.update(extra)
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "profile.json").write_bytes(canonical(data))
        (directory / "profile.sha256").write_text(sha(data)+"  profile.json\n")

    publish()
    # Read the required value independently of the host's available resources.
    status = guard("--auto")
    assert "required 3.00 GiB" in status.stdout
    assert guard("--auto", "--jobs", "2").returncode
    assert guard("--provisional", "3").returncode
    publish(max_rss_bytes=1, memory_budget_bytes=2*1024**3+1)
    assert "invalid RSS" in guard().stderr
    publish(memory_budget_bytes=100)
    assert "invalid RSS" in guard().stderr
    publish()
    (directory / "profile.json").write_bytes(b"{}")
    assert "changed resource profile" in guard("--auto").stderr
    (directory / "profile.json").unlink()
    assert "incomplete resource profile" in guard("--auto").stderr
    (directory / "profile.json").symlink_to(tmp_path / "absent")
    assert "linked resource profile" in guard("--auto").stderr
