"""Verify the offline RunPod ledger and report received artifacts without identifiers."""
import argparse
from collections import defaultdict
from decimal import Decimal
import os
from pathlib import Path
import re

from dwm.registry import access
from dwm.registry.records import records, file_sha, sha
from dwm.train import lease, recipes


def evidence(folder, receipt):
    for path in (folder, folder/"received.json"):
        if path.is_symlink() or path.resolve(strict=True) != path:
            raise ValueError("unexpected evidence link")
    files = recipes.parse(folder/"received.json")
    if not files or sha(files) != receipt["sha256"]:
        raise ValueError("download manifest differs from receipt")
    seen = set()
    for entry in files:
        name = entry["name"]
        if (not re.fullmatch(r"(?:[a-zA-Z0-9_-]+/)*[\w-]+(?:\.jsonl?|\.json\.sha256|\.pt|\.log)", name)
                or name.endswith(".log") and name != "progress.log"
                or name in seen or ".." in name or name == "received.json"
                or type(entry["size"]) is not int or not 0 <= entry["size"] <= 200*2**20):
            raise ValueError("unsafe or duplicate filename")
        seen.add(name)
        f = folder/name
        if (f.resolve() != f or not f.is_file() or f.is_symlink() or f.stat().st_size != entry["size"]
                or file_sha(f) != entry["sha256"]):
            raise ValueError("invalid returned artifact")
    return len(files), sum(entry["size"] for entry in files)


def summary(rows, storage):
    available = lease.remaining(rows)
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["lease"]].append(row)
    summary_rows = []
    for name, group in grouped.items():
        if not re.fullmatch(r"f1-[a-f0-9]{24}", name):
            raise ValueError("unapproved download path")
        events = defaultdict(list)
        for row in group:
            events[row["event"]].append(row)
        start, = events["reserved"]
        end, = events["closed"]
        if not end["allocated"]:
            if end["charged_upper_usd"] != 0 or end.get("pod_id") is not None:
                raise ValueError("inconsistent empty allocation")
            continue
        if not (end["exited"] is True and end["removed"] is True
                and end["volume"] == "removed with host-local pod"
                and any(row.get("pod_id") == end["pod_id"] for row in events["created"]+events["reconciled"])):
            raise ValueError("resource deletion unconfirmed")
        got, = events["received"]
        n, size = evidence(storage/name, got)
        bills = [Decimal(str(r["totals"]["totalAmount"])) for r in events["provider_billing"]]
        if any(r["pod_id"] != end["pod_id"] for r in events["provider_billing"]):
            raise ValueError("unrelated bill")
        if end.get("provider_usd") is not None:
            bills.append(Decimal(str(end["provider_usd"])))
        billed = max(bills, default=None)
        charged = max(Decimal(str(end["charged_upper_usd"])), billed or 0)
        if charged > Decimal(str(start["maximum"])):
            raise ValueError("spend exceeds reservation")
        summary_rows.append((start["transfer"]["stage"], end["utc"], got["success"], n, size,
                             end["seconds"], billed, charged))
    total = sum(row[7] for row in summary_rows)
    cap, reserve = Decimal(str(lease.CAP)), Decimal(str(lease.RESERVE))
    if available < 0 or abs(float(cap-reserve-total)-available) > 1e-8:
        raise ValueError("unreconciled budget")
    return summary_rows, total, cap, reserve


def report(rows, storage):
    values, total, cap, reserve = summary(rows, storage)
    stamp = max(r["utc"] for r in rows)
    out = ["# Cómputo de RunPod", "",
           f"Último movimiento registrado el {stamp}. Importes en USD. Presupuesto conjunto de GPU y disco de {cap:.2f} USD.",
           "", "| Tarea | Cierre UTC | Resultado | Ficheros | Bytes | Segundos | Anotado por el proveedor | Cota de gasto |",
           "|---|---|---|---:|---:|---:|---:|---:|"]
    for task, end, success, n, size, seconds, bill, bound in values:
        status = "completo" if success else "parcial"
        current = f"{bill:.8f}" if bill is not None else "pendiente"
        out.append(f"| {task} | {end} | {status} | {n} | {size} | {seconds:.3f} | {current} | {bound:.4f} |")
    out += ["", f"Las descargas verificadas suman {sum(v[3] for v in values)} ficheros y {sum(v[4] for v in values)} bytes.",
            f"La cota registrada es {total:.4f} USD. Tras reservar {reserve:.2f} USD adicionales quedan {cap-reserve-total:.4f} USD disponibles para cómputo.",
            "", "Cada entrada cerrada acredita salida, eliminación del pod y retirada del disco asociado. Se han verificado el manifiesto, el tamaño y el SHA-256 de cada fichero recibido.",
            "", "La facturación puede publicarse con retraso. La cota usa el mayor entre el importe observado y el cálculo conservador con margen por tiempo y almacenamiento. Los intentos parciales también consumen presupuesto.",
            "", "El primer lote de T-F1-04 se recuperó siguiendo [el acta de recuperación](RECUPERACION_MATRIZ.md). El segundo lote contiene solo los modelos que faltaban.", ""]
    return "\n".join(out)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--publish", action="store_true")
    args = cli.parse_args()
    ledger = access.registry()/"runpod_costs.jsonl"
    digest = file_sha(ledger)
    content = report(records(ledger), Path(os.environ["DWM_CKPT"])/"offsite")
    if digest != file_sha(ledger):
        raise ValueError("ledger changed during audit")
    if args.publish:
        from dwm.eval.probes import publish_once
        path = Path(os.environ["DWM_EXP"])/"F1"/f"COMPUTO_{digest[:12]}.md"
        publish_once(path, content.encode("utf-8"))
        print(path.name)
    print(content)
