"""Phillip plumbing on batched copies of the smoke fixture. No games."""
import hashlib
import itertools

import numpy as np
import pytest


@pytest.mark.weights
def test_profile_plat_batch_with_physical_ports_and_partial_retirement(tmp_path, monkeypatch):
    from dwm.registry import access, runtime
    from dwm.registry.records import sha
    from dwm.farm.integrity import strict_json
    from dwm.farm.launch import _remote_entry
    from dwm.farm.measurement import _memory
    from dwm.fixtures import frames, load_fixture, SEEDS
    from farm.common import Frame, player_dtype
    from farm.remote import RemoteBrain
    from farm.run import Player

    assert tuple(SEEDS) == (20008, 20009)
    runtime.preflight(1)
    access.require("F0", phase="T-F0-12", record=False)
    access.require_seeds("F0-smoke", 20008, 2, phase="T-F0-12")
    entry = strict_json((access.registry() / "rivals.json").read_bytes())["plat"]
    assert entry["reserved"] is False
    actor = Player.parse("phillip:plat/FOX")
    cell = dict(rival_id="plat", rival_sha=entry["sha256"], rival_delay=entry["delay"])
    expected = _remote_entry(cell, actor)
    monkeypatch.chdir(tmp_path)
    trace = load_fixture("trace_v1")
    n = 48
    seats = [(lane, 2-lane%2) for lane in range(n)]
    source = np.arange(n) % 2
    steps, digest = 0, hashlib.sha256()
    # Same batch size, threads, profile, port order and transport as F0-profile.
    # Only the two prerecorded lanes and the smoke block seed are used.
    remote = RemoteBrain("phillip", actor.spec, seats, seed=SEEDS[0])
    try:
        assert remote.delay == entry["delay"] and sha(remote.profile) == expected["profile_sha256"]
        assert remote.seats == seats and not remote.from_events
        assert remote.proc.poll() is None
        for t, f in enumerate(itertools.islice(frames(trace), 2*remote.delay+8)):
            active = f.active[source]
            if t > remote.delay+2:
                active[::5] = False
            frame = Frame(f.obs[source], f.inputs[source], f.has_input[source], f.fresh[source], active)
            remote.submit(frame)
            rows = remote.collect()
            assert rows.shape == (n,) and rows.dtype == player_dtype()
            assert remote.proc.poll() is None
            digest.update(rows[active].tobytes())
            steps += int(active.sum())
        assert 0 < steps < n*(2*remote.delay+8)
        rss, peak = _memory(remote.proc.pid)
        assert 0 < rss <= peak
        remote.report()
    finally:
        remote.close()
    assert remote.proc.wait(timeout=10) == 0
    assert _remote_entry(cell, actor) == expected
    print("plat transport, fixture only", n, "active seat frames", steps,
          "rss peak", peak, "commands", digest.hexdigest())
