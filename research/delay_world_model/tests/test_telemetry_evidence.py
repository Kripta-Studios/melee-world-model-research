"""An archived sample must reproduce both frame clocks and compact metrics."""
import gzip
import json

import pytest

from dwm.farm import supervisor
from dwm.farm.telemetry_evidence import verify_cell
from dwm.registry.records import canonical, file_sha
import test_observation as fixture


def _run(isolated, monkeypatch, arm, seeds=(20014, 20015)):
    monkeypatch.setattr(fixture, "_SEEDS", seeds)
    watch, ctx, roles, _ = fixture._setup(isolated, monkeypatch, arm, logging=False, dense=False)
    rows, report = fixture._play(watch, ctx, roles)
    return ctx.out, ctx.cell, list(rows.values()), report


@pytest.mark.parametrize("arm,delay", [("E-full", 0), ("E-matched", 6)])
def test_detail_audit_replays_real_compact_observer(isolated, monkeypatch, arm, delay):
    path, cell, rows, observers = _run(isolated, monkeypatch, arm)
    result = verify_cell(path, cell, rows, observers)
    detail, = result["details"]
    assert detail["frames"] == fixture._LENGTHS[1] - delay
    assert result["reference"]["delay"] == delay
    assert supervisor.fingerprint(path)[detail["file"]] == detail["sha256"]
    payload = path / detail["file"]
    saved = payload.read_bytes()
    payload.write_bytes(saved + b"\n")
    with pytest.raises(ValueError, match="fingerprint"):
        verify_cell(path, cell, rows, observers)
    payload.write_bytes(saved)
    extra = path / "telemetry-4.json.gz"
    extra.write_bytes(saved)
    with pytest.raises(ValueError, match="unexpected payload"):
        verify_cell(path, cell, rows, observers)
    extra.unlink()
    tele = rows[1]["telemetry"]
    for change in (dict(physical_frame=500), dict(cmd_agree_d0=False), dict(anim_match_self=False),
                   dict(pos_sqerr_opp=4.), dict(fallback=True)):
        doc = json.loads(gzip.decompress(saved))
        doc["frames"][0].update(change)
        payload.write_bytes(gzip.compress(canonical(doc), mtime=0))
        tele["detail"].update(bytes=payload.stat().st_size, sha256=file_sha(payload))
        with pytest.raises(ValueError, match="physical frame|aggregate"):
            verify_cell(path, cell, rows, observers)


def test_reference_inventory_without_a_selected_game(isolated, monkeypatch):
    path, cell, rows, observers = _run(isolated, monkeypatch, "E-matched", (20008, 20009))
    summary = verify_cell(path, cell, rows, observers)
    assert not summary["details"] and not summary["reference"]["model_loaded"]
    observers["reference"]["model_loaded"] = True
    with pytest.raises(ValueError, match="reference coverage"):
        verify_cell(path, cell, rows, observers)
