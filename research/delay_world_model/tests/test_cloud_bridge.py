"""Synthetic, local-only F0 dispatch and interruption tests."""
from concurrent.futures import ThreadPoolExecutor
import gzip
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

from dwm.cloud import bridge
from dwm.farm import monitor, supervisor as sup
from dwm.farm.integrity import strict_json
from dwm.registry.records import canonical, file_sha, publication, sha


@pytest.fixture
def trial(isolated, monkeypatch, make_contract, fake_results):
    technical = isolated["DWM_DATA"] / "technical"
    technical.mkdir()
    lab = SimpleNamespace(technical=technical, calls=[], preflight=[], queues=[], sources=[])

    def forbidden(*args, **kw):
        raise AssertionError("unexpected local GPU or process probe")

    monkeypatch.setattr(bridge, "_POLL", .005)
    monkeypatch.setattr(bridge, "_START_SECONDS", 5)
    monkeypatch.setattr(monitor, "_resource_alarm", lambda: None)
    monkeypatch.setattr(sup.thermal, "before_launch", forbidden)
    monkeypatch.setattr(sup.thermal, "after_exit", forbidden)
    monkeypatch.setattr(sup, "gpu_summary", forbidden)
    monkeypatch.setattr(sup.runtime, "owns_process", lambda pid, path: False)
    monkeypatch.setattr(sup.runtime, "preflight",
                        lambda jobs, *, owned_root: lab.preflight.append((jobs, owned_root)))

    def new_queue():
        lab.queue = technical / f"queue-{len(lab.queues)}"
        lab.queue.mkdir()
        lab.queues.append(lab.queue)
        monkeypatch.setenv("DWM_CLOUD_QUEUE", str(lab.queue))
        return lab.queue

    def reply(payload, *, code=0, alert=False):
        assert set(payload) == {"exp", "manifest"} and payload["exp"] == lab.root.name
        requested = payload["manifest"]
        cell, key, attempt = (requested[k] for k in ("cell", "cell_id", "attempt_id"))
        assert cell == lab.contract["cells"][key] and requested["jobs"] == 1
        assert not sup.attempt_path(lab.root, key, attempt).exists()
        lab.calls.append((key, attempt))
        src = technical / f"delivery-{len(lab.sources)}"
        lab.sources.append(src)
        worker = src / "attempt"
        worker.mkdir(parents=True)
        manifest = dict(requested, host="synthetic", utc="2026-12-13T00:01:02Z",
                        env_info=dict(jobs=1, workers=1, python="3.12.0", nvidia_smi="synthetic"))
        publication(worker / "manifest.json", canonical(manifest))
        publication(worker / "worker.pid", b"4321\n")
        publication(worker / "worker.log", b"synthetic log")
        thermal = dict(manifest_sha256=sha(manifest), exit_code=code, thermal=dict(synthetic=True))
        publication(worker / "thermal.json", canonical(dict(data=thermal, sha256=sha(thermal))))
        if code == 0:
            fake_results(worker, cell, attempt)
            summary = strict_json((worker / "summary.json").read_bytes())
            summary.update(schema="dwm-cell-summary/1", manifest_sha256=sha(manifest),
                           results_sha256=file_sha(worker / "results.jsonl"))
            (worker / "summary.json").write_bytes(canonical(summary))
            publication(worker / "telemetry-0.json.gz", gzip.compress(b"{}", mtime=0))
        publication(src / "response.json", canonical(dict(exit_code=code, alert=alert)))
        return src

    def configure(exp="F0-smoke"):
        lab.root = sup.run_root(exp)
        lab.contract = make_contract(exp)

    def run(invoke=None):
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(sup.run_cells, lab.root, lab.contract, 1)

            def wait():
                return int(future.exception(timeout=10) is not None)

            proc = SimpleNamespace(poll=lambda: wait() if future.done() else None, wait=wait)
            status = bridge.drive(proc, invoke or reply)
            lab.error = future.exception()
            return status

    lab.new_queue, lab.reply, lab.configure, lab.run = new_queue, reply, configure, run
    new_queue()
    configure()
    return lab


@pytest.mark.parametrize("exp", ["F0-smoke", "F0-profile", "F0a", "F0b", "F0c"])
def test_real_supervisor_archives_once_and_reuses_all_cells(trial, exp):
    trial.configure(exp)
    assert trial.run() == 0, trial.error
    assert trial.calls == [(key, 1) for key in trial.contract["cells"]]
    assert trial.preflight == [(1, trial.root)] * len(trial.calls)
    assert len(list(trial.queue.glob("*.ack"))) == len(trial.calls)
    assert sup.verify(trial.root, trial.contract)
    for entry, source in zip(sup.attempts(trial.root), trial.sources, strict=True):
        path = sup.attempt_path(trial.root, entry["cell_id"], 1)
        assert entry["status"] == "COMPLETE" and entry["thermal"] == {"synthetic": True}
        assert entry["hashes"] == sup.fingerprint(path)
        assert (path / "worker.exit").read_bytes() == b"0\n"
        assert not (source / "attempt/worker.exit").exists()
        assert all(file_sha(p) == file_sha(path / p.name) for p in (source / "attempt").iterdir())
        assert strict_json((path / "manifest.json").read_bytes())["host"] == "synthetic"
    first = sup.attempts(trial.root)
    previous = list(trial.calls)
    trial.new_queue()
    assert trial.run() == 0 and sup.attempts(trial.root) == first and trial.calls == previous


def test_remote_alert_preserves_complete_attempt_and_blocks_next_launch(trial):
    trial.configure("F0b")
    assert trial.run(lambda payload: trial.reply(payload, alert=True)) != 0
    first, = sup.attempts(trial.root)
    assert first["status"] == "COMPLETE" and len(trial.calls) == 1
    event, = monitor._history(trial.root)
    assert event["reason"] == "remote_alert"
    assert event["details"] == dict(cell_id=first["cell_id"], attempt_id=1)
    with pytest.raises(RuntimeError, match="ALERT"):
        monitor.assert_launchable(trial.root)
    monitor.resolve(trial.root, event["sha256"], review="fixture", remediation="fixture")
    trial.new_queue()
    assert trial.run() == 0, trial.error
    assert trial.calls == [(key, 1) for key in trial.contract["cells"]]


def test_nonzero_worker_exit_retains_evidence_and_respects_error_hold(trial):
    assert trial.run(lambda payload: trial.reply(payload, code=17)) != 0
    first, = sup.attempts(trial.root)
    assert first["status"] == "FAILED" and first["exit_code"] == 17
    path = sup.attempt_path(trial.root, first["cell_id"], 1)
    assert (path / "worker.exit").read_bytes() == b"17\n"
    assert (path / "worker.log").read_bytes() == b"synthetic log"
    event, = monitor._history(trial.root)
    assert event["reason"] == "error_rate"
    monitor.resolve(trial.root, event["sha256"], review="fixture", remediation="fixture")
    trial.new_queue()
    assert trial.run() == 0, trial.error
    assert trial.calls == [(first["cell_id"], 1), (first["cell_id"], 2)]
    assert first["hashes"] == sup.fingerprint(path)


def _no_lease(payload):
    raise bridge.NotDispatched("insufficient_lease")


def test_lease_refusals_preserve_attempt_number_and_completed_cells(trial):
    trial.configure("F0b")
    keys = list(trial.contract["cells"])

    def short_lease(payload):
        if payload["manifest"]["cell_id"] == keys[0]:
            return trial.reply(payload)
        return _no_lease(payload)

    saved = {}
    previous = None
    for n, invoke in enumerate((short_lease, _no_lease)):
        assert trial.run(invoke) != 0
        assert type(trial.error) is bridge.NotDispatched
        assert len(sup.attempts(trial.root)) == 1 and trial.calls == [(keys[0], 1)]
        assert not sup.attempt_path(trial.root, keys[1], 1).exists()
        token = keys[1] + "-1"
        refusal = strict_json((trial.queue / (token + ".refused")).read_bytes())
        assert refusal["reason"] == "insufficient_lease"
        assert strict_json((trial.queue / (token + ".ack")).read_bytes()) == dict(refusal_sha256=sha(refusal))
        markers = sorted((trial.root / keys[1]).glob("cloud-1.*json"))
        assert len(markers) == n + 1
        marker, = [strict_json(p.read_bytes()) for p in markers if p not in saved]
        assert marker["previous_refusal_sha256"] == previous and refusal["reservation_sha256"] == sha(marker)
        previous = sha(refusal)
        saved.update({p: p.read_bytes() for p in trial.queue.iterdir()})
        saved.update({p: p.read_bytes() for p in (trial.root / keys[1]).glob("cloud-1.*")})
        trial.new_queue()
    assert trial.run() == 0, trial.error
    assert trial.calls == [(key, 1) for key in keys]
    assert all(p.read_bytes() == data for p, data in saved.items())


@pytest.mark.parametrize("damage", ["marker", "witness", "claimed", "refused", "ack", "changed",
                                    "conflicting_reply", "failure", "request"])
def test_incomplete_or_conflicting_refusal_never_allows_redispatch(trial, damage):
    assert trial.run(_no_lease) != 0 and type(trial.error) is bridge.NotDispatched
    if damage in ("marker", "witness"):
        suffix = "json" if damage == "marker" else "refusal"
        next(trial.root.glob("*/cloud-1." + suffix)).unlink()
    elif damage == "changed":
        path, = trial.queue.glob("*.refused")
        notice = strict_json(path.read_bytes())
        path.write_bytes(canonical(dict(notice, reason="changed")))
    elif damage == "conflicting_reply":
        next(trial.queue.glob("*.refused")).with_suffix(".reply").touch()
    elif damage == "failure":
        (trial.queue / "failed.json").touch()
    else:
        next(trial.queue.glob("*." + damage)).unlink()
    trial.new_queue()
    assert trial.run() != 0
    assert not list(trial.queue.glob("*.request")) and not sup.attempts(trial.root) and not trial.calls


def test_ambiguous_dispatch_exceptions_do_not_certify_lease_refusal(trial):
    class Unknown(bridge.NotDispatched):
        pass

    def ambiguous(payload):
        raise Unknown("insufficient_lease")

    assert trial.run(ambiguous) != 0 and not list(trial.queue.glob("*.refused"))
    trial.new_queue()
    assert trial.run() != 0 and not trial.calls
    for invalid in ("", " ", "line\nbreak", 1, None):
        with pytest.raises(ValueError):
            bridge.NotDispatched(invalid)


@pytest.mark.parametrize("defect", ["cell", "code_rev", "attempt_id", "extra", "jobs", "pid",
                                    "exit", "thermal", "symlink", "link", "unknown", "foreign",
                                    "overlap", "alert", "extra_response", "missing", "transport",
                                    "summary", "result_hash", "root_exit"])
def test_bad_delivery_is_never_an_attempt_or_a_new_dispatch(trial, defect):
    def invoke(payload):
        if defect == "transport":
            raise OSError("no receipt")
        src = trial.reply(payload)
        if defect == "foreign":
            return src.rename(trial.technical.parent / "other")
        if defect == "overlap":
            return src.rename(trial.queue / "bad")
        path = src / "attempt"
        if defect in ("cell", "code_rev", "attempt_id", "extra", "jobs"):
            manifest = strict_json((path / "manifest.json").read_bytes())
            if defect == "cell":
                manifest["cell"]["seed0"] += 1
            else:
                manifest[defect] = True
            (path / "manifest.json").write_bytes(canonical(manifest))
        elif defect == "pid":
            (path / "worker.pid").write_bytes(b"0\n")
        elif defect == "exit":
            (path / "worker.exit").write_bytes(b"0\n")
        elif defect == "root_exit":
            (src / "worker.exit").touch()
        elif defect == "summary":
            summary = strict_json((path / "summary.json").read_bytes())
            (path / "summary.json").write_bytes(canonical(dict(summary, attempt_id=2)))
        elif defect == "result_hash":
            with (path / "results.jsonl").open("ab") as result:
                result.write(b" ")
        elif defect == "thermal":
            (path / "thermal.json").write_bytes(b"{}")
        elif defect == "symlink":
            log = path / "worker.log"
            log.symlink_to(log.rename(src / "copy"))
        elif defect == "link":
            os.link(path / "worker.log", src / "copy")
        elif defect == "unknown":
            (path / "telemetry-999.json.gz").touch()
        elif defect == "missing":
            (path / "summary.json").unlink()
        elif defect in ("alert", "extra_response"):
            doc = dict(exit_code=0, alert=False)
            doc[defect] = 0
            (src / "response.json").write_bytes(canonical(doc))
        return src

    assert trial.run(invoke) != 0
    assert not sup.attempts(trial.root) and not list(trial.root.glob("*/attempt-*"))
    assert len(list(trial.queue.glob("*.claimed"))) == 1
    trial.new_queue()
    assert trial.run() != 0
    assert not list(trial.queue.glob("*.request")) and not sup.attempts(trial.root)


@pytest.mark.parametrize("changed", [False, True])
def test_interrupted_import_recovers_verified_reply_only(trial, monkeypatch, changed):
    def interrupted(*args):
        raise OSError("interrupted import")

    with monkeypatch.context() as patch:
        patch.setattr(bridge, "_install", interrupted)
        assert trial.run() != 0
    original = trial.queue
    assert len(list(original.glob("*.reply"))) == 1 and not list(original.glob("*.ack"))
    assert not sup.attempts(trial.root)
    if changed:
        (trial.sources[0] / "attempt/worker.log").write_bytes(b"changed")
    trial.new_queue()
    assert trial.run() == int(changed)
    assert len(trial.calls) == 1 and not list(trial.queue.glob("*.request"))
    assert len(list(original.glob("*.ack"))) == len(sup.attempts(trial.root)) == int(not changed)


@pytest.mark.parametrize("changed", [False, True])
def test_crash_before_ack_can_only_recover_identical_files(trial, monkeypatch, changed):
    publish = bridge._publish

    def interrupt_ack(path, value):
        if path.suffix == ".ack":
            raise OSError("interruption before acknowledgement")
        publish(path, value)

    with monkeypatch.context() as patch:
        patch.setattr(bridge, "_publish", interrupt_ack)
        assert trial.run() != 0
    old = trial.queue
    path, = trial.root.glob("*/attempt-1")
    assert not sup.attempts(trial.root) and not list(old.glob("*.ack"))
    if changed:
        (path / "worker.log").write_bytes(b"changed")
    trial.new_queue()
    assert trial.run() == int(changed)
    assert len(trial.calls) == 1 and not list(trial.queue.glob("*.request"))
    assert len(list(old.glob("*.ack"))) == len(sup.attempts(trial.root)) == int(not changed)


def test_local_alarm_during_remote_work_preserves_current_result(trial, monkeypatch):
    trial.configure("F0b")
    monkeypatch.setattr(monitor, "POLL_SECONDS", .01)

    def invoke(payload):
        monkeypatch.setattr(monitor, "_resource_alarm", lambda: ("disk_free", dict(c_free_bytes=1)))
        start = time.monotonic()
        while not (trial.root / "ALERT").exists():
            if time.monotonic() - start > 3:
                raise TimeoutError("local alarm never ran")
            time.sleep(.005)
        return trial.reply(payload)

    assert trial.run(invoke) != 0
    event, = monitor._history(trial.root)
    assert event["reason"] == "disk_free" and event["details"]["c_free_bytes"] == 1
    first, = sup.attempts(trial.root)
    assert first["status"] == "COMPLETE" and len(trial.calls) == 1


def test_dead_controller_unlocks_detached_supervisor_without_redispatch(trial):
    # This subprocess runs no farm code. Simulate a crash after a claim by
    # exiting the controller inside its synthetic callback.
    code = """import os
from types import SimpleNamespace
from dwm.cloud import bridge
bridge.monitor._resource_alarm = lambda: None
bridge.drive(SimpleNamespace(poll=lambda: None), lambda payload: os._exit(23))
"""
    proc = subprocess.Popen([sys.executable, "-B", "-c", code], cwd=Path(__file__).parents[1])
    try:
        # Importing the source tree from a mounted Windows volume can take
        # longer than a local handshake. First establish a live controller.
        started = time.monotonic()
        while not (trial.queue / "ready.json").exists():
            assert proc.poll() is None and time.monotonic() - started < 60
            time.sleep(.02)
        with pytest.raises(RuntimeError, match="controller stopped"):
            sup.run_cells(trial.root, trial.contract, 1)
        assert proc.wait(timeout=10) == 23
    finally:
        if proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=10)
    assert not sup.attempts(trial.root)
    trial.new_queue()
    assert trial.run() != 0 and not trial.calls


def test_missing_controller_has_bounded_handshake(trial, monkeypatch):
    monkeypatch.setattr(bridge, "_START_SECONDS", 0)
    with pytest.raises(RuntimeError, match="controller did not register"):
        sup.run_cells(trial.root, trial.contract, 1)
    assert not list(trial.queue.iterdir()) and not sup.attempts(trial.root)


def test_fresh_queue_and_campaign_scope(trial, monkeypatch, fake_results, make_contract):
    with pytest.raises(ValueError, match="approved F0"):
        sup.run_cells(sup.run_root("F3a"), make_contract("F3a"), 1)
    with pytest.raises(ValueError, match="one job"):
        sup.run_cells(sup.run_root("F0a"), make_contract("F0a"), 2)
    (trial.queue / "old").touch()
    with pytest.raises(ValueError, match="fresh"):
        bridge.drive(None, None)
    alias = trial.technical / "alias"
    alias.symlink_to(trial.queue, target_is_directory=True)
    for path in (trial.technical, trial.technical.parent, alias):
        monkeypatch.setenv("DWM_CLOUD_QUEUE", str(path))
        with pytest.raises(ValueError, match="technical directory"):
            sup.run_cells(trial.root, trial.contract, 1)
    # Injected runners must never use the transport, even with its variable set.
    sup.run_cells(trial.root, trial.contract, 1, fake_results)
    assert not trial.preflight and sup.verify(trial.root, trial.contract)
