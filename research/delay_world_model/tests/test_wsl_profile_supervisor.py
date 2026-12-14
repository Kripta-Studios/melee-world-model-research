"""New WSL technical cohort. All artifacts, hardware and processes here are synthetic."""
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from dwm.farm import measurement, monitor, sites, supervisor as sup
from dwm.farm.integrity import cell_id, strict_json
from dwm.registry.records import sha


def panel(make_contract, exp, *arms):
    """Use the existing synthetic fixture independently of the real site's seal."""
    original = make_contract(sites.origin(exp))
    cells = []
    for arm in arms:
        sample = next(c for c in original["cells"].values() if c["arm"] == arm)
        row = dict(sample, exp_id=exp, pair_group=exp)
        if exp in sites.LOCAL_TECHNICAL:
            row.update(local_site=sites.location(), local_site_sha256=sha(sites.location()),
                       sim_binary_sha=sites.LIBRARY)
        cells.append(row)
    return dict(original, exp_id=exp, pair_group=exp, cells={cell_id(c): c for c in cells})


@pytest.mark.parametrize("exp", sites.LOCAL_TECHNICAL)
def test_one_job_before_admission(isolated, exp, make_contract, fake_results, tmp_path):
    assert exp in sup.THERMAL_CAMPAIGNS and exp in measurement.TECHNICAL
    root = sup.run_root(exp)
    with pytest.raises(ValueError, match="one job"):
        sup.run_cells(root, panel(make_contract, exp, "A"), 2, fake_results)
    assert not root.exists()
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    (scripts / "check_env.sh").write_text("exit 0\n")
    cmd = ["bash", str(Path(__file__).resolve().parents[1] / "scripts/camp.sh"), exp, "2"]
    proc = subprocess.run(cmd, env={"DWM": str(tmp_path), "PATH": "/usr/bin:/bin"},
                          capture_output=True, text=True, timeout=5)
    assert proc.returncode == 2 and "one job" in proc.stderr


@pytest.mark.parametrize("code", [0, 17])
def test_es_failure_exhausts_only_local_launch(isolated, monkeypatch, make_contract, fake_results, code):
    exp = sites.WSL_PROFILE
    root, contract = sup.run_root(exp), panel(make_contract, exp, "Es", "Xp")
    key = next(iter(contract["cells"]))
    calls = []
    monkeypatch.setattr(sites, "require_local", lambda name: None)

    def fail(path, cell, attempt):
        calls.append((cell["arm"], attempt))
        if not code:
            fake_results(path, cell, attempt, mutate=lambda rows: rows.pop())
        return code

    for _ in range(2):
        with pytest.raises(RuntimeError, match="incompleta"):
            sup.run_cells(root, contract, 1, fail)
        assert sup.state_of(root) == "failed"
        entry, = sup.attempts(root)
        assert (entry["cell_id"], entry["attempt_id"], entry["status"], entry["exit_code"]) == (
            key, 1, "FAILED", code)
    assert calls == [("Es", 1)]
    assert not sup.attempt_path(root, key, 2).exists()


def test_es_interruption_archived_without_relaunch(isolated, monkeypatch, make_contract):
    exp = sites.WSL_PROFILE
    root, contract = sup.run_root(exp), panel(make_contract, exp, "Es")
    key, cell = next(iter(contract["cells"].items()))
    monkeypatch.setattr(sites, "require_local", lambda name: None)
    sup.attempt_path(root, key, 1).mkdir(parents=True)
    with pytest.raises(RuntimeError, match="incompleta"):
        sup.run_cells(root, contract, 1, lambda *args: pytest.fail("redispatched"))
    entry, = sup.attempts(root)
    assert entry["status"] == "FAILED" and entry["exit_code"] == -1 and sup.state_of(root) == "failed"
    sup.attempt_path(root, key, 2).mkdir()
    with pytest.raises(ValueError, match="second local Es"):
        sup.finished(root, key, cell)


@pytest.mark.parametrize(("exp", "arm"), [(sites.WSL_PROFILE, "Xp"), ("F0-profile", "Es")])
def test_other_cells_keep_original_retry_policy(isolated, monkeypatch, make_contract, fake_results, exp, arm):
    root, contract = sup.run_root(exp), panel(make_contract, exp, arm)
    monkeypatch.setattr(sites, "require_local", lambda name: None)

    def retry(path, cell, attempt):
        return 17 if attempt == 1 else fake_results(path, cell, attempt)

    sup.run_cells(root, contract, 1, retry)
    assert [(e["attempt_id"], e["status"]) for e in sup.attempts(root)] == [(1, "FAILED"), (2, "COMPLETE")]
    assert sup.state_of(root) == "complete"


GPU_LINE = f"{sites.WSL_GPU}, 590.0, 12227 MiB, 8000 MiB"


@pytest.fixture
def local_worker(isolated, monkeypatch, make_contract):
    exp = sites.WSL_PROFILE
    root, contract = sup.run_root(exp), panel(make_contract, exp, "Es")
    key, cell = next(iter(contract["cells"].items()))
    monkeypatch.setenv("PY", "/test/python")
    monkeypatch.setenv("MD", "/test/MD")
    monkeypatch.setattr(sites, "require_local", lambda name: None)
    monkeypatch.setattr(monitor, "_resources", lambda: (monitor.RAM_MIN, monitor.DISK_MIN))
    monkeypatch.setattr(sup.runtime, "preflight", lambda *args, **kwargs: None)
    monkeypatch.setattr(sup, "gpu_summary", lambda: GPU_LINE)
    monkeypatch.setattr(sup.thermal, "before_launch", lambda guard: guard() or {"synthetic": True})
    monkeypatch.setattr(sup.thermal, "after_exit", lambda before: {"before": before})
    monkeypatch.setattr(sup.subprocess, "Popen", lambda *args, **kwargs: pytest.fail("unexpected worker"))
    return root, contract, key, cell


@pytest.mark.parametrize("issue", ["seal", "missing", "foreign", "extra", "partial"])
def test_wsl_rechecks_site_and_gpu_after_thermal_wait(local_worker, monkeypatch, issue):
    root, contract, key, _ = local_worker

    def deny(exp):
        raise RuntimeError("missing WSL loss seal")

    def change_after_wait(*args, **kwargs):
        if issue == "seal":
            monkeypatch.setattr(sites, "require_local", deny)
        else:
            output = {"missing": "not available", "foreign": GPU_LINE.replace("5070", "4090"),
                      "extra": GPU_LINE + "\n" + GPU_LINE, "partial": sites.WSL_GPU}[issue]
            monkeypatch.setattr(sup, "gpu_summary", lambda: output)

    monkeypatch.setattr(sup.runtime, "preflight", change_after_wait)
    with pytest.raises(RuntimeError, match="WSL"):
        sup.run_cells(root, contract, 1)
    assert not sup.attempts(root) and not sup.attempt_path(root, key, 1).exists()
    assert sup.state_of(root) == "interrupted"


def test_es_success_preserves_thermal_and_cannot_repeat(local_worker, monkeypatch, fake_results):
    root, contract, key, cell = local_worker
    calls = []

    def start(cmd, **kwargs):
        calls.append(cmd)
        assert cmd[cmd.index("--workers") + 1] == "1"
        return SimpleNamespace(pid=1234567)

    monkeypatch.setattr(sup.subprocess, "Popen", start)
    monkeypatch.setattr(monitor, "wait_worker", lambda proc, path, job: fake_results(path, job, 1))
    sup.run_cells(root, contract, 1)
    sup.run_cells(root, contract, 1)
    path = sup.attempt_path(root, key, 1)
    assert len(calls) == 1 and sup.finished(root, key, cell) == path
    assert strict_json((path / "manifest.json").read_bytes())["env_info"]["nvidia_smi"] == GPU_LINE
    assert sup.stored_thermal(path) == (0, {"before": {"synthetic": True}})
    with pytest.raises(RuntimeError, match="already consumed"):
        sup.execute(sup.attempt_path(root, key, 2), cell, 2, manifest=dict(jobs=1))
    assert len(calls) == 1 and not sup.attempt_path(root, key, 2).exists()


@pytest.mark.parametrize(("name", "index", "count"), [("other", 0, 1), (sites.WSL_GPU, 1, 1), (sites.WSL_GPU, 0, 2)])
def test_wrong_cuda_worker_stops_before_model_load(monkeypatch, name, index, count):
    cuda = SimpleNamespace(is_available=lambda: True, current_device=lambda: index,
                           get_device_name=lambda _: name, device_count=lambda: count)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda))
    with pytest.raises(RuntimeError, match="WSL"):
        measurement.WorkerMeter(arm="A", remote=False, exp=sites.WSL_SMOKE)


@pytest.mark.parametrize("exp", sites.LOCAL_TECHNICAL)
def test_measurement_requires_actual_local_device(exp):
    cell = dict(exp_id=exp, arm="A", rival_id="base", games=1)
    gpu = dict(index=0, name=sites.WSL_GPU, allocator="torch.cuda", total_bytes=100,
               allocated_peak_bytes=10, reserved_peak_bytes=20, min_sampled_free_bytes=50,
               max_sampled_used_bytes=50, initial_free_bytes=80, pid_samples=2,
               pid_sample_target_s=measurement.DRIVER_SECONDS, pid_vram_sampled_peak_bytes=None,
               pid_vram_unavailable="synthetic WSL")
    record = dict(schema="dwm-worker-resources/1", pid=42, arm="A", ticks=1, physical_frames=1,
                  samples=4, sample_target_s=measurement.SAMPLE_SECONDS, measured_s=2, max_sample_gap_s=1,
                  phillip=None, worker_max_rss_bytes=10, max_reaped_child_rss_bytes=1,
                  concurrent_probe_rss_budget_bytes=0, rss_sum_sampled_peak_bytes=10, rss_budget_bytes=11,
                  gpu=gpu, shadow_ms=None, es_verification_ms=None, shadow_steps=0)
    args = (cell, [dict(physical_frames=1, telemetry={})])
    measurement.validate(record, *args, pid=42, wall_s=1)
    for wrong in (dict(name="NVIDIA GeForce RTX 4090"), dict(index=1)):
        with pytest.raises(ValueError, match="WSL"):
            measurement.validate(dict(record, gpu=dict(gpu, **wrong)), *args, pid=42, wall_s=1)
