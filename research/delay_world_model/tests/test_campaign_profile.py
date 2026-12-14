"""Synthetic F0-smoke and F0-profile archives through the real CAMP boundary."""
import os

import pytest

from dwm.eval import analyze
from dwm.farm import integrity, launch, measurement, supervisor
from dwm.registry import report
from dwm.registry.records import canonical, file_sha, publication, sha
from test_launch import ready
from test_technical_report import _archive


_SMOKE, _PROFILE = "F0-smoke", "F0-profile"
_MIB = 1024**2
_TICKS = 212


def _latency(n, ms):
    return dict(n=n, total_ms=n * ms, mean_ms=ms, p50_ms=ms, p99_ms=ms, max_ms=ms)


def _measured_rows(source, cell, attempt):
    for i, row in enumerate(source(cell, attempt)):
        # Unequal lane lengths distinguish batch ticks, steps and seat-frames.
        n = _TICKS - i % 3
        delay = 0 if cell["arm"] == "E-full" else cell["delay_D"]
        row.update(physical_frames=n, frames=n, logical_frames=n - delay)
        if cell["arm"] in ("Es", "Xp"):
            m = n - delay
            row["telemetry"].update(
                shadow_frames=m, shadow_ms_total=m * .5, shadow_ms_p50=.5, shadow_ms_p99=.5,
                shadow_rollouts=dict(total=m, terminal=0, early_terminal=0, native_steps=m * delay))
            if cell["arm"] == "Es":
                digest = sha([row["seed"], m])
                row["telemetry"]["native_images"] = dict(
                    method="checkpoint/full/v1", pairs=m,
                    reference=dict(original=digest), projected=dict(original=digest))
        yield row


def _resources(cell, rows):
    arm = cell["arm"]
    remote = cell["rival_id"] == "plat"
    shadow = arm in ("Es", "Xp")
    pid = os.getpid()
    ticks = max(r["physical_frames"] for r in rows)
    batches = ticks - cell["delay_D"]
    # The smoke worker is larger than every B48 worker. Of the seven B48
    # workers Es is largest alone, but the remote match has the largest sum.
    worker = (800 if cell["exp_id"] == _SMOKE else 600 if arm == "Es" else 512) * _MIB
    reaped = (272 if remote else 8) * _MIB
    child = dict(pid=pid + 1, provider="CPUExecutionProvider", max_rss_bytes=256 * _MIB) if remote else None
    gpu = dict(index=0, name="synthetic", allocator="torch.cuda", allocated_peak_bytes=128 * _MIB,
               reserved_peak_bytes=256 * _MIB, pid_samples=2, pid_sample_target_s=30.,
               pid_vram_sampled_peak_bytes=None if remote else 320 * _MIB,
               pid_vram_unavailable="nvidia-smi returned N/A for worker" if remote else None,
               total_bytes=24 * 1024**3, initial_free_bytes=20 * 1024**3,
               min_sampled_free_bytes=19 * 1024**3, max_sampled_used_bytes=5 * 1024**3)
    return dict(schema="dwm-worker-resources/1", pid=pid, arm=arm, ticks=ticks,
                physical_frames=sum(r["physical_frames"] for r in rows), measured_s=2.5,
                samples=6, sample_target_s=1., max_sample_gap_s=.8,
                worker_max_rss_bytes=worker, max_reaped_child_rss_bytes=reaped, phillip=child,
                concurrent_probe_rss_budget_bytes=0,
                rss_sum_sampled_peak_bytes=worker + (240 if remote else -8) * _MIB,
                rss_budget_bytes=worker + reaped, gpu=gpu,
                shadow_steps=sum(r["telemetry"].get("shadow_frames", 0) for r in rows),
                shadow_ms=_latency(batches, .5) if shadow else None,
                es_verification_ms=_latency(batches, .25) if arm == "Es" else None)


def _evidence(ready, fake_results, monkeypatch, *, corrupt=None):
    """Supply synthetic readings to launch.finish before supervisor fingerprinting."""
    source, finish = fake_results.rows, launch.finish
    evidence = {}

    def measured(ctx, rows, **kwargs):
        doc = finish(ctx, rows, resources=_resources(ctx.cell, rows), **kwargs)
        ok = dict(utc="synthetic", core_c=46, margin_c=40, sm_mhz=512,
                  power_w=11.0, sw=False, hw=False, sw_us=2, hw_us=0)
        pre = dict(samples=[dict(ok, elapsed_s=t) for t in (0., 30.)], wait_s=30., confirmed=True)
        supervisor.save_thermal(ctx.out, 0, dict(before=pre, after=dict(ok, sw_us=4),
                                               delta_sw_us=2, delta_hw_us=0))
        if corrupt is not None and ctx.cell["arm"] == "Es":
            # Simulate a defective recorder with internally consistent hashes.
            # The supervisor, technical analysis and renderer see these exact bytes.
            corrupt(doc["resources"])
            (ctx.out / "summary.json").write_bytes(canonical(doc))
        return doc

    with monkeypatch.context() as m:
        m.setattr(fake_results, "rows", lambda c, i: _measured_rows(source, c, i))
        m.setattr(launch, "finish", measured)
        for exp in (_SMOKE, _PROFILE):
            root, archive = _archive(exp, ready, fake_results)
            data = analyze.load(archive / "prereg.json", [archive / "rows.jsonl"])
            publication(archive / "analysis.json", canonical(data))
            report.build(exp)
            report.check(exp)
            evidence[exp] = root, archive, analyze.technical_summaries(exp)
    return evidence


@pytest.fixture
def campaigns(ready, fake_results, monkeypatch):
    return _evidence(ready, fake_results, monkeypatch)


@pytest.fixture
def profile():
    from dwm.farm import profile
    return profile


def test_profile_uses_completed_attempts_batch_clocks_and_peak_memory(profile, campaigns):
    root, archive, summaries = campaigns[_PROFILE]
    smoke_root, _, smoke = campaigns[_SMOKE]
    assert [a["status"] for a in supervisor.attempts(smoke_root)] == ["FAILED", "COMPLETE"]
    assert next(iter(smoke.values()))["attempt_id"] == 2
    for directory in (root, smoke_root):
        for attempt in supervisor.attempts(directory):
            if attempt["status"] == "COMPLETE":
                path = supervisor.attempt_path(directory, attempt["cell_id"], attempt["attempt_id"])
                for name in ("worker.pid", "worker.exit", "thermal.json"):
                    assert attempt["hashes"][name] == file_sha(path / name)
                assert (path / "worker.exit").read_bytes() == b"0\n"

    out = archive / "profile.json"
    data = profile.build(_PROFILE, out)
    assert data["schema"] == "dwm-profile/1" and data["jobs"] == 1
    assert data["games"] == 336 and data["smoke"]["games"] == 8
    assert data["max_rss_bytes"] == 784 * _MIB
    assert data["aggregate"]["preflight_wait_s"] == 7 * 30.
    assert data["aggregate"]["measured_plus_wait_s"] == 7 * 32.5
    assert data["memory_budget_bytes"] == 784 * _MIB + 2 * 1024**3
    assert len(data["cells"]) == len(summaries) == 7
    assert {c["cell_id"] for c in data["cells"]} == set(summaries)
    for cell in data["cells"]:
        summary = summaries[cell["cell_id"]]
        resources = summary["resources"]
        assert cell["n"] == 48 and cell["arm"] == resources["arm"]
        assert type(cell["physical_frames"]) is int and cell["physical_frames"] == 48 * 211
        assert type(cell["fps"]) is float and cell["fps"] == 48 * 211 / 2.
        assert cell["resources"] == resources
        assert cell["shadow_ms"] == resources["shadow_ms"]
        if cell["arm"] in ("Es", "Xp"):
            assert resources["shadow_steps"] == 48 * 199
            assert cell["shadow_ms"] == _latency(200, .5)
        else:
            assert cell["shadow_ms"] is None
        assert "score" not in cell
    seal = archive / "profile.sha256"
    assert integrity.verified_bundle(archive, seal.name, (out.name,)) == {out.name: canonical(data)}
    before = out.read_bytes(), seal.read_bytes()
    assert profile.build(_PROFILE, out) == data
    from dwm.farm import costs
    projection = costs.publish()
    assert projection["profile_sha256"] == sha(data)
    assert projection["totals"]["Núcleo Fox"]["games"] == 16416
    assert projection["references"]["Es"]["thermal_sw_us"] == 2
    assert (out.read_bytes(), seal.read_bytes()) == before
    # Idempotence must not become a shortcut around rechecking the smoke run.
    smoke_report = campaigns[_SMOKE][1] / "REPORT.md"
    smoke_report.write_bytes(smoke_report.read_bytes() + b"\n")
    with pytest.raises(ValueError):
        profile.build(_PROFILE, out)
    assert (out.read_bytes(), seal.read_bytes()) == before


def test_profile_refuses_other_destinations_links_and_incomplete_seals(profile, campaigns, tmp_path):
    _, archive, _ = campaigns[_PROFILE]
    out, seal = archive / "profile.json", archive / "profile.sha256"
    for exp, target in ((_SMOKE, campaigns[_SMOKE][1] / "profile.json"),
                        (_PROFILE, archive / "other.json"), (_PROFILE, tmp_path / out.name)):
        with pytest.raises(ValueError):
            profile.build(exp, target)
        assert not target.exists()
    for link in (out, seal):
        target = tmp_path / link.name
        link.symlink_to(target)
        with pytest.raises(ValueError):
            profile.build(_PROFILE, out)
        assert link.is_symlink() and not target.exists()
        link.unlink()
    assert not out.exists() and not seal.exists()
    data = profile.build(_PROFILE, out)
    for path in (out, seal):
        original = path.read_bytes()
        path.write_bytes(original + b" ")
        with pytest.raises((ValueError, FileExistsError)):
            profile.build(_PROFILE, out)
        assert path.read_bytes() == original + b" "
        path.unlink()
        with pytest.raises((ValueError, FileExistsError)):
            profile.build(_PROFILE, out)
        assert not path.exists()
        path.write_bytes(original)
    # An internally consistent replacement pair must still be replayed
    # against the archived evidence, even when its own hash verifies.
    forged = dict(data, max_rss_bytes=data["max_rss_bytes"] + 1)
    out.write_bytes(canonical(forged))
    seal.write_bytes(f"{sha(forged)}  profile.json\n".encode())
    with pytest.raises((ValueError, FileExistsError)):
        profile.build(_PROFILE, out)
    assert out.read_bytes() == canonical(forged)


def test_profile_replays_both_reports_rows_and_worker_identities(profile, campaigns):
    archive = campaigns[_PROFILE][1]
    out = archive / "profile.json"
    for root, published, summaries in campaigns.values():
        key, summary = next(iter(summaries.items()))
        path = supervisor.attempt_path(root, key, summary["attempt_id"])
        for source in (published / "REPORT.md", root / "rows.jsonl", published / "rows.jsonl",
                       path / "worker.pid", path / "worker.exit", path / "thermal.json"):
            before = source.read_bytes()
            changed = {"worker.pid": f"{os.getpid() + 1}\n".encode(), "worker.exit": b"1\n"}
            source.write_bytes(changed.get(source.name, before + b" "))
            with pytest.raises((ValueError, FileExistsError)):
                profile.build(_PROFILE, out)
            assert not out.exists() and not (archive / "profile.sha256").exists()
            source.write_bytes(before)


def test_profile_checks_measurements_even_when_all_hashes_match(profile, ready, fake_results, monkeypatch):
    def corrupt(resources):
        resources["shadow_steps"] -= 1
    archive = _evidence(ready, fake_results, monkeypatch, corrupt=corrupt)[_PROFILE][1]
    with pytest.raises(ValueError):
        profile.build(_PROFILE, archive / "profile.json")
    assert not (archive / "profile.json").exists() and not (archive / "profile.sha256").exists()


@pytest.fixture
def readings(isolated, make_contract, fake_results):
    """Same synthetic records as CAMP, without regenerating the two archives."""
    cells = make_contract(_PROFILE)["cells"].values()

    def sample(arm, rival="arena"):
        cell = next(c for c in cells if (c["arm"], c["rival_id"]) == (arm, rival))
        rows = list(_measured_rows(fake_results.rows, cell, 1))
        for r in rows:
            r["wall_s"] = 1.5
        data = _resources(cell, rows)

        def verify(resources=data, results=rows):
            measurement.validate(resources, cell, results, pid=os.getpid(), wall_s=2.)

        verify()
        return data, rows, verify
    return sample


def test_measurement_binds_worker_ticks_wall_memory_and_gpu(readings):
    data, rows, verify = readings("A")
    for edit in (dict(pid=os.getpid() + 1), dict(pid=True), dict(arm="Xp"), dict(samples=3),
                 dict(ticks=sum(r["physical_frames"] for r in rows)), dict(physical_frames=_TICKS),
                 dict(measured_s=1.99), dict(max_sample_gap_s=float("nan")),
                 dict(rss_budget_bytes=data["worker_max_rss_bytes"]),
                 dict(rss_sum_sampled_peak_bytes=data["rss_budget_bytes"] + 1),
                 dict(phillip={}), dict(shadow_steps=1)):
        with pytest.raises(ValueError):
            verify(dict(data, **edit))
    for edit in (dict(allocated_peak_bytes=data["gpu"]["reserved_peak_bytes"] + 1),
                 dict(max_sampled_used_bytes=0), dict(pid_samples=1),
                 dict(pid_vram_sampled_peak_bytes=None), dict(pid_vram_unavailable="unexpected")):
        with pytest.raises(ValueError):
            verify(dict(data, gpu=dict(data["gpu"], **edit)))
    with pytest.raises(ValueError):
        verify(results=rows[:-1])


def test_measurement_distinguishes_remote_process_and_missing_vram(readings):
    data, _, verify = readings("A", "plat")
    child = data["phillip"]
    assert data["gpu"]["pid_vram_sampled_peak_bytes"] is None
    for invalid in (None, dict(child, pid=data["pid"]), dict(child, provider="CUDAExecutionProvider"),
                    dict(child, max_rss_bytes=0)):
        with pytest.raises(ValueError):
            verify(dict(data, phillip=invalid))
    with pytest.raises(ValueError):
        verify(dict(data, gpu=dict(data["gpu"], pid_vram_unavailable="")))
    # A sampled child high water mark above the reaped-process maximum must
    # also be budgeted. Never add both child counters to the worker.
    higher = dict(child, max_rss_bytes=320 * _MIB)
    with pytest.raises(ValueError):
        verify(dict(data, phillip=higher))
    verify(dict(data, phillip=higher, rss_budget_bytes=data["worker_max_rss_bytes"] + 320 * _MIB))
    with_probe = dict(data, concurrent_probe_rss_budget_bytes=32*_MIB)
    with pytest.raises(ValueError, match="RSS"):
        verify(with_probe)
    verify(dict(with_probe, rss_budget_bytes=data["rss_budget_bytes"] + 32*_MIB))
    with pytest.raises(ValueError, match="RSS"):
        verify(dict(data, concurrent_probe_rss_budget_bytes=-1, rss_budget_bytes=data["rss_budget_bytes"]-1))


@pytest.mark.parametrize("arm", ["Es", "Xp"])
def test_measurement_shadow_clock_and_native_evidence(readings, arm):
    data, rows, verify = readings(arm)
    timing = data["shadow_ms"]
    for edit in (dict(n=data["shadow_steps"]), dict(total_ms=101.), dict(p99_ms=.25),
                 dict(max_ms=float("inf")), dict(mean_ms=-.5)):
        with pytest.raises(ValueError):
            verify(dict(data, shadow_ms=dict(timing, **edit)))
    with pytest.raises(ValueError):
        verify(dict(data, es_verification_ms=None if arm == "Es" else _latency(200, .25)))
    tele = rows[0]["telemetry"]
    for key, value in (("shadow_ms_total", 99.), ("shadow_frames", 199), ("shadow_ms_p50", .25)):
        changed = dict(rows[0], telemetry=dict(tele, **{key: value}))
        with pytest.raises(ValueError):
            verify(results=[changed, *rows[1:]])
    if arm == "Es":
        images = dict(tele["native_images"], projected=dict(original=sha("foreign")))
    else:
        images = {}
    with pytest.raises(ValueError):
        verify(results=[dict(rows[0], telemetry=dict(tele, native_images=images)), *rows[1:]])


def test_measurement_xp_early_terminals_bound_native_work(readings):
    _, rows, verify = readings("Xp")
    tele = rows[0]["telemetry"]
    clocks = tele["shadow_rollouts"]
    full = clocks["native_steps"]

    def checked(*, terminal, early, skipped):
        counts = dict(clocks, terminal=terminal, early_terminal=early, native_steps=full - skipped)
        first = dict(rows[0], telemetry=dict(tele, shadow_rollouts=counts))
        verify(results=[first, *rows[1:]])

    checked(terminal=1, early=0, skipped=0)
    # One early terminal at D=12 skips 1 to 11 native steps. A second
    # terminal exactly at the horizon contributes no skipped steps.
    for skipped in (1, 11):
        checked(terminal=2, early=1, skipped=skipped)
    for terminal, early, skipped in ((1, 0, 1), (2, 1, 0), (2, 1, 12), (1, 2, 2)):
        with pytest.raises(ValueError):
            checked(terminal=terminal, early=early, skipped=skipped)
