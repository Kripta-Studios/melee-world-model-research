"""Synthetic host, cgroup and volume readings. No worker or GPU is started."""
from pathlib import Path
from types import SimpleNamespace

import pytest

from dwm.cloud import resources
from dwm.farm import monitor
from dwm.registry import runtime


GIB = 1024**3


@pytest.fixture
def worker(tmp_path, monkeypatch):
    root = tmp_path / "workspace/session"
    farm = root / "farm"
    project = farm / "w/research/delay_world_model"
    paths = dict(G=farm, DWM=farm / "dwm-code", MD=farm / "melee-llm-dwm",
                 MELEE_LLM_LIVE=farm / "melee-llm-dwm", DWM_DATA=farm / "dwm-data",
                 DWM_REG=project / "registry", DWM_EXP=project / "experiments",
                 DWM_CKPT=farm / "dwm-ckpt", DWM_SIMLOG_DIR=farm / "dwm-simlog",
                 DWM_RUNS=farm / "dwm-runs", TMPDIR=root / "tmp")
    for key, path in paths.items():
        path.mkdir(parents=True, exist_ok=True)
        monkeypatch.setenv(key, str(path))
    guard = paths["DWM"] / "scripts/check_env.sh"
    script = paths["DWM"] / "dwm/cloud/resources.py"
    for f in (guard, script):
        f.parent.mkdir(parents=True)
        f.touch()
    monkeypatch.setattr(resources, "__file__", str(script))
    monkeypatch.setattr(resources, "ROOT", root)
    monkeypatch.setenv("DWM_CLOUD_WORKER", "session")
    host = tmp_path / "meminfo"
    host.write_text(f"MemAvailable: {6*GIB//1024} kB\n")
    cg = tmp_path / "cgroup"
    cg.mkdir()
    (cg / "memory.max").write_text(str(7*GIB))
    (cg / "memory.current").write_text(str(2*GIB))
    monkeypatch.setattr(resources, "_MEMINFO", host)
    monkeypatch.setattr(resources, "_CGROUP", cg)
    disks = {path: 20*GIB for path in (root.parent, paths["TMPDIR"], Path("/tmp"), paths["DWM_RUNS"])}
    reads = []

    def usage(path):
        reads.append(path)
        return SimpleNamespace(free=disks[path])

    monkeypatch.setattr(resources.shutil, "disk_usage", usage)
    commands = []

    def mock_run(args, **kw):
        commands.append(args)
        if args[0] == "pgrep":
            return SimpleNamespace(returncode=1)
        assert args[0] == "bash" and kw["check"] is True

    monkeypatch.setattr(runtime.subprocess, "run", mock_run)
    return SimpleNamespace(host=host, cg=cg, disks=disks, reads=reads, commands=commands,
                           paths=paths, script=script, guard=guard)


def test_cloud_preflight_checks_every_mount_and_local_preflight_is_unchanged(worker, monkeypatch):
    runtime.preflight()
    assert set(worker.reads) == set(worker.disks)
    assert [cmd[0] for cmd in worker.commands] == ["pgrep", "pgrep", "bash"]
    assert worker.commands[-1] == ["bash", worker.guard]
    assert monitor._resources() == (5*GIB, 20*GIB)
    assert monitor._resource_alarm() is None
    with pytest.raises(ValueError):
        runtime.preflight(2)
    monkeypatch.delenv("DWM_CLOUD_WORKER")
    worker.commands.clear()
    worker.reads.clear()
    runtime.preflight(2)
    assert worker.reads == []
    assert worker.commands[-2:] == [["bash", worker.guard],
                                    ["bash", worker.guard.with_name("mem_guard.sh"), "--auto", "--jobs", "2"]]


@pytest.mark.parametrize("block", ["external_jobs", "sweep_active"])
def test_cloud_preserves_process_exclusion(worker, monkeypatch, block):
    monkeypatch.setattr(runtime, block, lambda **kwargs: [42] if block == "external_jobs" else True)
    with pytest.raises(RuntimeError, match="foreign"):
        runtime.preflight()
    assert worker.reads == []


def test_cloud_thresholds_on_every_volume(worker):
    for path in worker.disks:
        worker.disks[path] = 20*GIB-1
        with pytest.raises(RuntimeError, match="insufficient"):
            resources.preflight()
        worker.disks[path] = 15*GIB
        assert monitor._resource_alarm() is None
        worker.disks[path] -= 1
        assert monitor._resource_alarm()[0] == "disk_free"
        worker.disks[path] = 20*GIB
    current = worker.cg / "memory.current"
    current.write_text(str(2*GIB+1))
    with pytest.raises(RuntimeError, match="insufficient"):
        resources.preflight()
    current.write_text(str(5*GIB))
    assert monitor._resource_alarm() is None
    current.write_text(str(5*GIB+1))
    assert monitor._resource_alarm()[0] == "mem_available"


def test_cloud_cgroup_versions_and_host_limit(worker):
    (worker.cg / "memory.max").write_text("max\n")
    assert resources.preflight()[0] == 6*GIB
    old = worker.cg / "memory"
    old.mkdir()
    (old / "memory.limit_in_bytes").write_text(str(8*GIB))
    (old / "memory.usage_in_bytes").write_text(str(3*GIB))
    assert resources.preflight()[0] == 5*GIB
    (worker.cg / "memory.max").unlink()
    (worker.cg / "memory.current").unlink()
    assert resources.preflight()[0] == 5*GIB
    worker.host.write_text(f"MemAvailable: {GIB//1024} kB\n")
    assert monitor._resources()[0] == GIB
    with pytest.raises(RuntimeError):
        runtime.preflight()


@pytest.mark.parametrize("problem", ["host", "malformed", "partial", "missing", "location", "flag",
                                     "link", "source", "guard", "tmpdir"])
def test_cloud_unknown_resources_fail_closed(worker, monkeypatch, problem):
    if problem == "host":
        worker.host.write_text("MemAvailable: 999999999 MB\n")
    elif problem == "malformed":
        (worker.cg / "memory.max").write_text("-1")
    elif problem in ("partial", "missing"):
        (worker.cg / "memory.current").unlink()
        if problem == "missing":
            (worker.cg / "memory.max").unlink()
    elif problem == "location":
        monkeypatch.setenv("DWM_REG", str(worker.paths["DWM_EXP"]))
    elif problem == "flag":
        monkeypatch.setenv("DWM_CLOUD_WORKER", "test")
    elif problem == "link":
        worker.paths["DWM_RUNS"].rmdir()
        worker.paths["DWM_RUNS"].symlink_to(worker.paths["DWM_DATA"], target_is_directory=True)
    elif problem == "source":
        monkeypatch.setattr(resources, "__file__", str(worker.guard))
    elif problem == "guard":
        worker.guard.unlink()
        worker.guard.symlink_to(worker.script)
    else:
        monkeypatch.delenv("TMPDIR")
    with pytest.raises((ValueError, OSError)):
        runtime.preflight()
    assert monitor._resource_alarm()[0] == "resource_probe"
    assert all(cmd[0] == "pgrep" for cmd in worker.commands)


@pytest.mark.parametrize("file", ["profile.json", "profile.sha256"])
def test_cloud_provisional_does_not_override_existing_profile(worker, file):
    folder = worker.paths["DWM_EXP"] / "F0-profile"
    folder.mkdir()
    (folder / file).touch()
    with pytest.raises(ValueError, match="provisional"):
        runtime.preflight()
