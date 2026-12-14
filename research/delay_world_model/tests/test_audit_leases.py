"""Reconcile repeated receipts, partial downloads and unconfirmed resources."""
from pathlib import Path
from decimal import Decimal
import runpy

import pytest

from dwm.registry.records import sha, file_sha, canonical


audit = runpy.run_path(str(Path(__file__).resolve().parents[1]/"tools/audit_leases.py"))


@pytest.fixture
def ledger(tmp_path):
    key = "f1-"+"0"*24
    root = tmp_path/key
    root.mkdir()
    f = root/"pilot/inv/test.json"
    f.parent.mkdir(parents=True)
    f.write_bytes(b"{}")
    manifest = [dict(name="pilot/inv/test.json", size=2, sha256=file_sha(f))]
    (root/"received.json").write_bytes(canonical(manifest))
    base = dict(lease=key, utc="2026-01-01T12:00:00Z")
    rows = [dict(base, event="reserved", maximum=2., transfer=dict(stage="T-F1-04")),
            dict(base, event="created", pod_id="unit-pod"),
            dict(base, event="received", success=False, sha256=sha(manifest)),
            dict(base, event="closed", charged_upper_usd=.6, seconds=100, pod_id="unit-pod",
                 allocated=True, exited=True, removed=True, volume="removed with host-local pod")]
    rows.extend(dict(base, event="provider_billing", pod_id="unit-pod", totals=dict(totalAmount=t))
                for t in (.4, .75, .75))
    return rows, tmp_path, f


def test_audit_leases_bound_and_partial(ledger):
    rows, storage, _ = ledger
    result, total, cap, reserve = audit["summary"](rows, storage)
    assert total == Decimal(".75") and result[0][3:5] == (1, 2)
    assert audit["summary"](rows[:4], storage)[1] == Decimal(".6")
    report = audit["report"](rows, storage)
    assert "parcial" in report and "unit-pod" not in report and rows[0]["lease"] not in report


@pytest.mark.parametrize("fault", ("bill", "delete", "tamper", "open", "duplicate", "cost"))
def test_audit_leases_refuses_faults(ledger, fault):
    rows, storage, f = ledger
    if fault == "bill":
        rows[-1]["pod_id"] = "stranger"
    elif fault == "delete":
        rows[3]["removed"] = False
    elif fault == "tamper":
        f.write_bytes(b"[]")
    elif fault == "open":
        del rows[3]
    elif fault == "duplicate":
        rows.append(rows[2])
    elif fault == "cost":
        rows[0]["maximum"] = .74
    with pytest.raises((ValueError, RuntimeError)):
        audit["summary"](rows, storage)


@pytest.mark.parametrize("name", ["../test.json", "pilot/../test.json", "/test.json", "a/.env", "received.json"])
def test_audit_leases_untrusted_paths(ledger, name):
    rows, storage, f = ledger
    meta = storage/rows[0]["lease"]/"received.json"
    files = [dict(name=name, size=2, sha256=file_sha(f))]
    meta.write_bytes(canonical(files))
    rows[2]["sha256"] = sha(files)
    with pytest.raises(ValueError, match="unsafe or duplicate filename"):
        audit["summary"](rows, storage)
