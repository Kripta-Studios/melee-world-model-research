"""Forensics for the one interrupted cloud transfer of 13–14 December.

The destination directory is created before dispatch. An empty destination
together with the closed lease, exact queue and positive progress proves
delivery loss. Neither the last observed progress nor an exit code is a
game result. With --archive this consumes the failed first attempt once.
"""
import argparse
from contextlib import ExitStack
from pathlib import Path
import fcntl
import os

from dwm.cloud import bridge, controller, runtime
from dwm.farm import supervisor, monitor, campaign, integrity
from dwm.eval import prereg
from dwm.registry import access
from dwm.registry.records import records, append, sha, file_sha, code_revision, publication, canonical, utc


REV = "0bcb89218e133be898e75cb82ced7745d6d824584d11acd0f3c59ccdd37629d8"
INVENTORY = "f66c2351dfafde5e6f80d18eb745f0e6dcf700365bff60c8c09cacd608ebaeb8"
LEDGER = "10c033747c325fb8cc3b19e62174e00cd57e03f44122707939cad61c5612b5b4"
PROGRESS = "858ccffecf4cd9a357da93f4195f491b10378f417fc35df4dd5bc00421b5f9cd"
KEY = "2ff6a477de9a1e39884a00128ad29401a5bec8dfb265dd5ba45fd548b5971815"
EXPERIMENT = "F0-profile"
CONTRACT = "b0f47fbc80b80261438931bcd83542d1a09e64cf2d3b5fbf5058b75711680464"
CLOSURE = "2026-12-14T08:21:43Z"

if not __debug__:
    raise RuntimeError("checked interpreter required")


def summary(base, ledger, root, queue):
    assert file_sha(ledger) == LEDGER and file_sha(base / "progress.jsonl") == PROGRESS
    assert code_revision() == REV
    archived = base.parent / ("source-" + REV)
    assert file_sha(archived / "source.json") == REV
    assert not bridge._active(queue)
    assert not any((root / KEY).glob("attempt-*"))
    assert not any((root / KEY).glob(".receive-*"))
    assert not any((base / "009-cell").iterdir())
    assert sorted(p.name for p in base.glob("009*")) == ["009-cell", "009-cell.request.json"]
    assert bridge._directory(base / "009-cell") == base / "009-cell"
    assert not any((root / KEY).glob("cloud-2.*"))
    assert bridge._read(queue / "failed.json") == {"error": "TimeoutError"}

    book = records(ledger)
    close, = [e for e in book if e["event"] == "closed" and e["utc"] == CLOSURE]
    entries = [e for e in book if e["lease"] == close["lease"]]
    init, made, running, uploaded = entries[:4]
    assert [r["event"] for r in entries[:4]] == ["reserved", "created", "running", "uploaded"]
    assert init["transfer"]["stage"] == "T-F0-12" and init["transfer"]["archive"] == uploaded["payload_sha256"]
    assert uploaded["bytes"] == init["transfer"]["bytes"]
    assert [r["event"] for r in entries[4:]] == ["requested", "received"] * 8 + ["requested", "exited", "closed"]
    assert close == entries[-1] and close["removed"] and close["exited"] and close["allocated"]
    assert close["volume"] == "removed with host-local pod"
    assert made["pod_id"] == running["pod_id"] == entries[-2]["pod_id"] == close["pod_id"]
    assert close["pod_id"] and init["utc"] == "2026-12-13T15:51:19Z"
    doc = runtime.read_inventory(base / "inventory.json", INVENTORY)
    assert doc["source"]["code_rev"] == REV
    earlier = []
    for number in range(1, 9):
        delivery, ack = entries[4+2*(number-1):6+2*(number-1)]
        assert delivery["ordinal"] == ack["ordinal"] == number and ack["success"]
        job = delivery["job"]
        stem = f"{number:03d}-{job}"
        request = controller._json(base / (stem + ".request.json"))
        receipt = controller._json(base / (stem + ".receipt.json"))
        assert sha(request) == delivery["payload_sha256"] and ack["job"] == job
        proof = controller._check_receipt(receipt, request, job, base / stem, close["lease"])
        assert proof == ack["receipt_sha256"] and sha(receipt["files"]) == ack["sha256"]
        assert receipt["ordinal"] == number and receipt["exit"] == 0
        controller._check_result(controller._json(base / stem / "result.json"), receipt, doc, request)
        earlier.append(proof)

    sent = entries[-3]
    assert sent["ordinal"] == 9 and sent["job"] == "cell"
    logged = controller._json(base / "009-cell.request.json")
    assert sha(logged) == sent["payload_sha256"] and logged["exp"] == EXPERIMENT
    con = campaign.load_contract(EXPERIMENT)
    assert sha(con) == CONTRACT == prereg.verify(EXPERIMENT)["contract_sha"]
    assert file_sha(root / "manifest.json") == sha(dict(contract=con, sha256=CONTRACT, jobs=1))
    cell = con["cells"][KEY]
    assert sha(cell) == KEY and cell == logged["manifest"]["cell"] and cell["arm"] == "Es"
    assert cell["games"] == 48 and cell["seed0"] == 20144 and cell["design_D"] == 12
    assert cell["execution_site"] == "RunPod-RTX4090" and cell["rival_id"] == "arena"
    marker = bridge._read(root / KEY / "cloud-1.json")
    token = KEY + "-1"
    files = sorted(p.name for p in queue.glob(token + ".*"))
    assert files == [token + ".claimed", token + ".request"]
    local = bridge._read(queue / (token + ".request"))
    claim = bridge._read(queue / (token + ".claimed"))
    assert claim == dict(request_sha256=sha(local))
    assert marker == bridge._reservation(queue, local, None)
    spot = base / "placement.json"
    with controller._environment(DWM_CLOUD_CONTEXT=spot, DWM_PLACEMENT_SHA=file_sha(spot),
                                 DWM_CLOUD_QUEUE=queue):
        assert bridge._identity(local["manifest"], cell, 1) == token
        assert bridge._chain(root / KEY / "attempt-1", cell, 1)[2][:3] == (queue, local, token)
        assert logged == dict(controller._cell_request(local, doc), inventory_sha256=INVENTORY)
    assert [p for p in base.parent.glob("offsite12-*/queue-*/*") if p.name == token + ".request"] == [queue / (token + ".request")]
    stream = records(base / "progress.jsonl")
    sign = [e for e in stream if e["ordinal"] == 9]
    assert sign and sign[-1] == stream[-1] and all(e["job"] == "cell" for e in sign)
    visible = [e for e in sign if "rows" in e]
    assert all(r["status"] == "running" and r["pid"] == visible[-1]["pid"] for r in visible)
    assert [r["rows"] for r in visible] == sorted(r["rows"] for r in visible)
    terminal = visible[-1]
    assert terminal["rows"] == 11 and terminal["utc"] == "2026-12-13T18:13:13Z"
    assert sent["utc"] < terminal["utc"] < entries[-2]["utc"] <= CLOSURE
    first = next(r for r in visible if r["rows"])
    assert first["age_s"] - visible[0]["age_s"] > 2700
    assert not any(p for p in base.parent.glob("offsite12-*/*.receipt.json")
                   if bridge._read(p)["payload_sha256"] == sent["payload_sha256"])
    old = [r for r in supervisor.attempts(root) if r["cell_id"] != KEY]
    assert len(old) == 2 and len({r["cell_id"] for r in old}) == 2
    for row in old:
        assert row["attempt_id"] == 1 and row["status"] == "COMPLETE"
        assert supervisor.finished(root, row["cell_id"], con["cells"][row["cell_id"]]) is not None
    assert file_sha(ledger) == LEDGER and file_sha(base / "progress.jsonl") == PROGRESS
    return dict(schema="dwm/F0/lost-delivery/1", exp_id=EXPERIMENT, cell_id=KEY, attempt_id=1,
                code_rev=REV, inventory_sha256=INVENTORY, contract_sha256=CONTRACT,
                root_manifest_sha256=file_sha(root / "manifest.json"), ledger_sha256=LEDGER,
                closure_sha256=sha(close), closure_utc=CLOSURE, exited=True, volume_removed=True,
                queue_error="TimeoutError", queue_error_sha256=file_sha(queue / "failed.json"),
                marker_sha256=sha(marker), claim_sha256=sha(claim), request_sha256=sha(local),
                dispatch_sha256=sha(sent), payload_sha256=sha(logged), earlier_receipts=earlier,
                previous_attempts_sha256=sha(old), observed_progress_sha256=PROGRESS,
                last_observation_utc=terminal["utc"], last_observed_rows=11, worker_exit=None,
                first_nonzero_elapsed_s=first["age_s"], idle_over_45_minutes=True,
                received=False, status="LOST_AFTER_DISPATCH", recovery_possible=False,
                auditor_sha256=file_sha(Path(__file__).resolve()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", action="store_true")
    args = parser.parse_args()
    base = bridge._directory(bridge._base() / "offsite12-z6tfwoqe")
    queue, = base.glob("queue-F0-profile-*")
    root = supervisor.run_root(EXPERIMENT)
    dest = integrity.experiment("F0")
    ledger = access.registry() / "runpod_costs.jsonl"
    assert supervisor.state_of(root) == "interrupted" and not bridge._active(queue)
    assert not monitor._resource_alarm()
    with ExitStack() as locks:
        stream = locks.enter_context(ledger.with_suffix(".lock").open("rb"))
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for f in (root/"launch.lock", root/"supervisor.lock", root/KEY/"cell.lock"):
            assert f.is_file() and not f.is_symlink()
            locks.enter_context(supervisor.locked(f))
        proof = summary(base, ledger, root, queue)
        digest = sha(proof)
        prior = [r for r in supervisor.attempts(root) if r["cell_id"] == KEY]
        assert len(prior) <= 1
        entry = dict(utc=prior[0]["utc"] if prior else utc(), exp_id=EXPERIMENT, cell_id=KEY, attempt_id=1,
                     status="FAILED", reason="LOST_AFTER_DISPATCH", exit_code=-1, hashes={},
                     loss_sha256=digest, termination_observed=False, worker_exit=None)
        if prior:
            assert prior == [entry]
        print("Lost delivery", digest, "last observed rows", proof["last_observed_rows"],
              "prior receipts", len(proof["earlier_receipts"]))
        if args.archive:
            integrity.sealed(dest, "lost_es.sha256", {"lost_es.json": canonical(proof)})
            if not prior:
                append(root/"attempts.jsonl", entry)
            assert supervisor.attempts(root)[-1] == entry
            monitor.inspect_errors(root)
            latest = monitor._history(root)[-1]
            assert latest["reason"] == "error_rate"
            print("attempt", sha(entry), "alarm", latest["event"], latest["sha256"])


if __name__ == "__main__":
    main()
