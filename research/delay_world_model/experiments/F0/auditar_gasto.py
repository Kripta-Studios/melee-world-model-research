"""Reconcile local RunPod receipts and independently read, per-reservation invoices.

Run from the synced DWM directory with Python -B. Without --post, this is a
read-only check of closed reservations, also usable while a different one runs.
The input to --post contains no pod IDs. It comes from a filtered billing read
with both UTC boundaries checked against the local lease and each ID matched
at the provider. The provisioner and this script share an exclusive ledger lock.
"""
import argparse
from collections import defaultdict
from decimal import Decimal
import fcntl
import json
import math
import os
from pathlib import Path
from runpy import run_path
import sys

from dwm.cloud import endpoint
from dwm.farm.integrity import experiment, strict_json
from dwm.registry import access
from dwm.registry.records import records, append, sha, file_sha, canonical, publication, utc
from dwm.train import lease

if not __debug__:
    raise RuntimeError("checked interpreter required")


def group(rows):
    by_name = defaultdict(list)
    for row in rows:
        by_name[row["lease"]].append(row)
    return by_name


def readings(rows, bills):
    assert type(bills) is list
    index = {}
    for name, items in group(rows).items():
        start, = [r for r in items if r["event"] == "reserved"]
        ends = [r for r in items if r["event"] == "closed"]
        if not ends:
            continue
        end, = ends
        if not end["allocated"]:
            assert not end["charged_upper_usd"] and not end.get("pod_id")
            continue
        assert end["removed"] and end["exited"]
        assert any(q.get("pod_id") == end["pod_id"] for q in items if q["event"] in {"created", "reconciled"})
        key = start["utc"], end["utc"]
        assert key not in index
        index[key] = (name, end["pod_id"], items, start, end)
    fresh = []
    remaining = set(index)
    for read in bills:
        assert set(read) == {"start", "stamp", "removed", "record_count", "totals"}
        key = read["start"], read["stamp"]
        remaining.remove(key)
        name, pod, items, start, end = index[key]
        assert read["removed"] is True and type(read["record_count"]) is int
        values = read["totals"]
        if values is None:
            assert read["record_count"] == 0
            continue
        assert read["record_count"] > 0 and set(values) == {"totalAmount", "diskAmount", "gpuAmount", "timeBilledMs"}
        assert all(type(v) in (float, int) and math.isfinite(v) and v >= 0 for v in values.values())
        assert abs(values["totalAmount"] - values["diskAmount"] - values["gpuAmount"]) < 1e-6
        billed_ms = values["timeBilledMs"]
        assert int(billed_ms) == billed_ms and billed_ms <= (end["seconds"] + 1) * 1000
        assert values["gpuAmount"] <= start["rate"] * billed_ms / 3600000 + read["record_count"] * 1e-6
        assert values["totalAmount"] <= start["maximum"]
        if not any(r["event"] == "provider_billing" and r["totals"] == values for r in items):
            fresh.append(dict(event="provider_billing", lease=name, pod_id=pod, totals=values, utc=utc()))
    assert not remaining
    return fresh


def lookup(root, names):
    found = {}
    for folder in root.glob("offsite12-*"):
        assert folder.resolve(strict=True) == folder
        for p in folder.glob("*.receipt.json"):
            assert p.resolve(strict=True) == p and p.is_file()
            data = p.read_bytes()
            obj = strict_json(data)
            if obj["lease"] not in names:
                continue
            assert data == canonical(obj) and sha(obj) not in found
            found[sha(obj)] = (p, obj)
    return found


def session(index, events, found):
    start, = [r for r in events if r["event"] == "reserved"]
    end, = [r for r in events if r["event"] == "closed"]
    assert end["removed"] is True and end["exited"] is True and end["volume"] == "removed with host-local pod"
    assert any(r["pod_id"] == end["pod_id"] for r in events if r["event"] in {"created", "reconciled"})
    sent = [r for r in events if r["event"] == "uploaded"]
    if sent:
        upload, = sent
        assert upload["payload_sha256"] == start["transfer"]["archive"] and upload["bytes"] == start["transfer"]["bytes"]
    bills = []
    for r in events:
        if r["event"] == "provider_billing":
            assert r["pod_id"] == end["pod_id"]
            bills.append(Decimal(str(r["totals"]["totalAmount"])))
    if end.get("provider_usd") is not None:
        bills.append(Decimal(str(end["provider_usd"])))
    billed = max(bills, default=None)
    bound = max(Decimal(str(end["charged_upper_usd"])), billed or Decimal())
    assert bound <= Decimal(str(start["maximum"]))
    returned = []
    req = [r for r in events if r["event"] == "requested"]
    for k, item in enumerate((r for r in events if r["event"] == "received"), 1):
        call = req[k - 1]
        p, receipt = found.pop(item["receipt_sha256"])
        assert receipt["ordinal"] == item["ordinal"] == call["ordinal"] == k
        assert receipt["lease"] == item["lease"] == start["lease"] == end["lease"]
        assert receipt["job"] == call["job"] == item["job"]
        assert p.name == f'{k:03d}-{item["job"]}.receipt.json'
        request = p.parent / p.name.replace(".receipt.json", ".request.json")
        assert request.resolve(strict=True) == request and receipt["payload_sha256"] == call["payload_sha256"] == file_sha(request)
        files = endpoint.collect(p.parent / p.name.removesuffix(".receipt.json"))
        assert files == receipt["files"] and sha(files) == item["sha256"]
        assert (receipt["exit"] == 0) == item["success"] and item["seconds"] == receipt["duration"]
        returned.append(dict(job=receipt["job"], ordinal=k, exit=receipt["exit"], seconds=receipt["duration"],
                             files=len(files), size=sum(r["size"] for r in files), receipt_sha256=sha(receipt)))
    assert len(req) >= len(returned)
    row = dict(ordinal=index, stage=start["transfer"]["stage"], start=start["utc"], end=end["utc"],
               elapsed_s=end["seconds"], seconds_limit=start["seconds"], cap_usd=start["maximum"],
               cost_upper_usd=str(bound), posted_usd=str(billed) if billed is not None else None,
               archive_sha256=start["transfer"]["archive"], sent_bytes=start["transfer"]["bytes"] if sent else 0,
               requests=len(req), received=returned, exited=True, pod_and_volume_removed=True)
    return row, bound, billed


def audit(rows, ledger_sha):
    closed_names = {r["lease"] for r in rows if r["event"] == "closed"}
    closed = [r for r in rows if r["lease"] in closed_names]
    tech = {r["lease"] for r in closed if r["event"] == "reserved" and r["transfer"]["stage"].startswith("T-F0-")}
    summary = run_path(str(Path(os.environ["DWM"]) / "tools/audit_leases.py"))["summary"]
    prior, total, cap, reserve = summary([r for r in closed if r["lease"] not in tech],
                                         Path(os.environ["DWM_CKPT"]) / "offsite")
    paid = [r[6] for r in prior]
    sessions = []
    found = lookup(Path(os.environ["DWM_DATA"]) / "technical", tech)
    for i, events in enumerate((rs for name, rs in group(closed).items() if name in tech), 1):
        end, = [r for r in events if r["event"] == "closed"]
        if not end["allocated"]:
            assert not end["charged_upper_usd"] and not end.get("pod_id")
            continue
        row, debit, billed = session(i, events, found)
        total += debit
        paid.append(billed)
        sessions.append(row)
    assert not found
    available = cap - reserve - total
    assert abs(float(available) - lease.remaining(closed)) < 1e-8 and available >= 0
    posted = sum((x for x in paid if x is not None), Decimal())
    return dict(schema="dwm/F0/offsite/1", ledger_sha256=ledger_sha, previous_sessions=len(prior),
                previous_deliveries=sum(r[3] for r in prior), sessions=sessions, cap_usd=str(cap),
                reserve_usd=str(reserve), accounted_upper_usd=str(total), available_usd=str(available),
                posted_usd=str(posted), bills_available=sum(x is not None for x in paid))


def publish(out):
    folder = experiment("F0").resolve(strict=True)
    label = "COMPUTO_" + out["ledger_sha256"][:12]
    text = ["# Cómputo de Melee en RunPod", "",
            "El gasto incluye GPU y disco. La cota incluye los trabajos incompletos y el margen de apagado. Puede haber cargos sin publicar.", "",
            f'En F1 se verificaron {out["previous_deliveries"]} archivos de {out["previous_sessions"]} alquileres antes de las siguientes sesiones.', "",
            "| Sesión de F0 | Cierre UTC | Segundos | Entregas verificadas | Archivos | Publicado (USD) | Cota (USD) |",
            "|---|---|---:|---:|---:|---:|---:|"]
    for s in out["sessions"]:
        a = s["received"]
        text.append(f'| {s["ordinal"]} | {s["end"]} | {s["elapsed_s"]:.3f} | {len(a)}/{s["requests"]} | '
                    f' {sum(r["files"] for r in a)} | {s["posted_usd"] or "pendiente"} | {s["cost_upper_usd"]} |')
    text += ["", f'Se han publicado {out["posted_usd"]} USD. La cota acumulada de Melee es {out["accounted_upper_usd"]} USD '
             f'de los {out["cap_usd"]} USD autorizados. Tras reservar {out["reserve_usd"]} USD quedan {out["available_usd"]} USD '
             "antes de la retención preventiva por actividad de otros proyectos.", "",
             "Se verificaron los cierres, la baja de cada pod y la eliminación de su volumen vinculado. Cada archivo recibido se comprobó frente a su recibo.", "",
             f'El [detalle por entrega]({label}.json) incluye el SHA-256 del libro de gastos y de cada recibo.', ""]
    for suffix, data in [(".json", canonical(out)), (".md", "\n".join(text).encode())]:
        dest = folder / (label + suffix)
        if not dest.exists():
            publication(dest, data)
        assert dest.resolve(strict=True) == dest and dest.read_bytes() == data
        print(dest.name, file_sha(dest))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--post", action="store_true", help="reconcile filtered per-session billing JSON from stdin after cleanup")
    args = parser.parse_args()
    ledger = access.registry() / "runpod_costs.jsonl"
    lock_path = ledger.with_suffix(".lock")
    assert not ledger.is_symlink() and not lock_path.is_symlink()
    with lock_path.open("rb") as stream:
        if args.post:
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        rows = records(ledger)
        if args.post:
            assert all(any(e["event"] == "closed" for e in events) for events in group(rows).values())
            fresh = readings(rows, strict_json(sys.stdin.buffer.read()))
            audit(rows + fresh, "pending")
            for r in fresh:
                append(ledger, r)
            rows = records(ledger)
        source = file_sha(ledger)
        result = audit(rows, source)
        print("Closed only, prior", result["previous_sessions"], result["previous_deliveries"])
        for s in result["sessions"]:
            print("F0", s["ordinal"], s["elapsed_s"], s["cost_upper_usd"], s["posted_usd"], len(s["received"]),
                  sum(r["files"] for r in s["received"]), sum(r["size"] for r in s["received"]))
        print("Upper USD", result["accounted_upper_usd"], "posted USD", result["posted_usd"], "invoices", result["bills_available"])
        if args.post:
            assert source == file_sha(ledger)
            publish(result)


if __name__ == "__main__":
    main()
