"""Conciliacion externa de la suspension de T-F0-12.

Ejecutar en WSL, desde DWM y despues de cargar ``scripts/env.sh``::

    "$PY" -B "$DWM_EXP/F0/conciliar_suspension.py" [--guardar]

Lee de stdin una lectura ya filtrada por identidad en el proveedor. No consulta
la red ni modifica el libro. Sin ``--guardar`` tampoco escribe el informe.
"""
import argparse
from copy import deepcopy
from datetime import datetime, timedelta, timezone
from decimal import Decimal, ROUND_HALF_EVEN
import fcntl
import math
import os
from pathlib import Path
from runpy import run_path
import sys

from dwm.farm.integrity import experiment, strict_json
from dwm.registry import access
from dwm.registry.records import canonical, file_sha, publication, records, sha


LEDGER_SHA = "10c033747c325fb8cc3b19e62174e00cd57e03f44122707939cad61c5612b5b4"
SESSION_START = "2026-12-13T15:51:19Z"
SESSION_END = "2026-12-14T08:21:43Z"
STOP_AT = 1797199879  # 2026-12-13T22:11:19Z
ELAPSED_S = Decimal("59422.989")
WINDOW_S = 22800
GPU_BILLED_MS = 22839527
MAX_HOUR_MS = 3606206
RESERVATION_USD = Decimal("6.685")
ORIGINAL_WALL_UPPER_USD = Decimal("17.3668")
LEDGER_PROVIDER_USD = Decimal("5.81866087554954")
PARTIAL_DISK_USD = Decimal("0.17222222")
PENDING_DISK_USD = Decimal("0.1")
GPU_USD = Decimal("5.64643866")
FIRST_HOUR_TIME_MS = 328582
FIRST_HOUR_GPU_USD = Decimal("0.08123277127742767")
FIRST_HOUR_DISK_USD = Decimal("0.0009259259095415473")
FIRST_HOUR_TOTAL_USD = Decimal("0.08215869718696922")
DISK_HOUR_CEILING_USD = Decimal("0.01111112")
DISK_07_FLOOR_USD = Decimal("0.007407407276332378")
LATEST_DISK_FLOOR_USD = Decimal("0.175")
LATEST_TOTAL_FLOOR_USD = Decimal("5.82143865")
Q8 = Decimal("0.00000001")


class AuditError(Exception):
    """El mensaje es fijo y nunca incluye contenido de entrada ni identificadores."""


def require(condition, reason):
    if not condition:
        raise AuditError(reason)


def number(value, reason):
    require(type(value) in (int, float) and math.isfinite(value) and value >= 0, reason)
    return Decimal(str(value))


def stamp(value):
    require(type(value) is str, "fecha invalida")
    try:
        parsed = datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
    except ValueError:
        raise AuditError("fecha invalida") from None
    require(parsed.strftime("%Y-%m-%dT%H:%M:%SZ") == value, "fecha no canonica")
    return parsed


def rounded(value):
    return value.quantize(Q8, rounding=ROUND_HALF_EVEN)


def exact_input(doc):
    require(type(doc) is dict and set(doc) == {
        "bills", "hours", "checked_utc", "ledger_sha256", "filtered_by_id", "provider_live_pods"
    }, "campos de entrada incorrectos")
    require(doc["ledger_sha256"] == LEDGER_SHA, "huella del libro inesperada")
    require(doc["filtered_by_id"] is True, "lectura no filtrada por identidad")
    require(type(doc["provider_live_pods"]) is int and doc["provider_live_pods"] == 0,
            "quedan recursos vivos")
    require(type(doc["bills"]) is list and len(doc["bills"]) == 6, "numero de facturas incorrecto")
    require(type(doc["hours"]) is list, "lectura horaria incorrecta")
    checked = stamp(doc["checked_utc"])
    require(checked >= stamp(SESSION_END), "comprobacion anterior al cierre")
    return checked


def validate_hours(rows):
    require(type(rows) is list and len(rows) in (17, 18), "numero de tramos horarios incorrecto")
    expected = datetime(2026, 12, 13, 15, tzinfo=timezone.utc)
    totals = {name: Decimal() for name in ("timeBilledMs", "gpuAmount", "diskAmount", "totalAmount")}
    for index, row in enumerate(rows):
        require(type(row) is dict and set(row) == {
            "startTime", "endTime", "timeBilledMs", "gpuAmount", "diskAmount", "totalAmount"
        }, "campos horarios incorrectos")
        start, end = stamp(row["startTime"]), stamp(row["endTime"])
        require(start == expected and end == start + timedelta(hours=1), "tramos horarios no contiguos")
        expected = end
        values = {name: number(row[name], "importe horario invalido") for name in totals}
        require(values["timeBilledMs"] == values["timeBilledMs"].to_integral_value(),
                "tiempo horario no entero")
        require(values["timeBilledMs"] <= MAX_HOUR_MS, "muestreo horario fuera de cota")
        require(abs(values["totalAmount"] - values["gpuAmount"] - values["diskAmount"])
                < Decimal("0.000001"), "suma horaria incoherente")
        if start >= datetime(2026, 12, 13, 23, tzinfo=timezone.utc):
            require(values["gpuAmount"] == 0 and values["timeBilledMs"] == 0,
                    "consumo GPU posterior al apagado")
            require(0 < values["diskAmount"] <= DISK_HOUR_CEILING_USD
                    and abs(values["totalAmount"] - values["diskAmount"]) < Decimal("0.000001"),
                    "cargo tardio no atribuible solo a disco")
        for name in totals:
            totals[name] += values[name]
    require(int(totals["timeBilledMs"]) == GPU_BILLED_MS, "tiempo GPU acumulado incorrecto")
    require(GPU_BILLED_MS <= (WINDOW_S + 120) * 1000, "tiempo GPU fuera del margen")
    require(rounded(totals["gpuAmount"]) == GPU_USD
            and rounded(totals["diskAmount"]) >= LATEST_DISK_FLOOR_USD
            and rounded(totals["totalAmount"]) >= LATEST_TOTAL_FLOOR_USD
            and abs((totals["totalAmount"] - LEDGER_PROVIDER_USD)
                    - (totals["diskAmount"] - PARTIAL_DISK_USD)) <= Q8,
            "el avance de factura no es exclusivamente disco")
    first = rows[0]
    require(first["startTime"] == "2026-12-13T15:00:00Z"
            and number(first["timeBilledMs"], "tiempo inicial invalido") == FIRST_HOUR_TIME_MS
            and rounded(number(first["gpuAmount"], "GPU inicial invalida")) == rounded(FIRST_HOUR_GPU_USD)
            and rounded(number(first["diskAmount"], "disco inicial invalido")) == rounded(FIRST_HOUR_DISK_USD)
            and rounded(number(first["totalAmount"], "total inicial invalido")) == rounded(FIRST_HOUR_TOTAL_USD),
            "primer tramo parcial incorrecto")
    row_23 = rows[8]
    require(row_23["startTime"] == "2026-12-13T23:00:00Z"
            and number(row_23["diskAmount"], "disco invalido") > 0,
            "falta el primer tramo de solo disco")
    row_07 = rows[16]
    require(row_07["startTime"] == "2026-12-14T07:00:00Z"
            and DISK_07_FLOOR_USD <= number(row_07["diskAmount"], "disco invalido")
            <= DISK_HOUR_CEILING_USD, "tramo de disco de las 07 incorrecto")
    if len(rows) == 18:
        last = rows[-1]
        require(last["startTime"] == "2026-12-14T08:00:00Z"
                and number(last["gpuAmount"], "GPU invalida") == 0
                and number(last["timeBilledMs"], "tiempo invalido") == 0,
                "tramo tardio incorrecto")
    return totals


def suspended_bill(bills, totals, hour_count):
    matches = [row for row in bills if type(row) is dict
               and row.get("start") == SESSION_START and row.get("stamp") == SESSION_END]
    require(len(matches) == 1, "factura de la sesion suspendida ausente")
    row = matches[0]
    require(set(row) == {"start", "stamp", "removed", "record_count", "totals"}
            and row["removed"] is True and type(row["record_count"]) is int
            and row["record_count"] == hour_count,
            "factura de suspension incorrecta")
    values = row["totals"]
    require(type(values) is dict and set(values) == {
        "totalAmount", "diskAmount", "gpuAmount", "timeBilledMs"
    }, "totales de suspension incorrectos")
    parsed = {name: number(values[name], "total de suspension invalido") for name in values}
    require(parsed["timeBilledMs"] == totals["timeBilledMs"], "tiempo de factura distinto")
    require(all(rounded(parsed[name]) == rounded(totals[name])
                for name in ("gpuAmount", "diskAmount", "totalAmount")),
            "suma horaria distinta de la factura")
    require(abs(parsed["totalAmount"] - parsed["gpuAmount"] - parsed["diskAmount"])
            < Decimal("0.000001"), "componentes de factura incoherentes")
    return parsed


def suspended_session(rows, base):
    matches = []
    for events in base["group"](rows).values():
        starts = [row for row in events if row["event"] == "reserved"]
        ends = [row for row in events if row["event"] == "closed"]
        if len(starts) == len(ends) == 1 and starts[0]["utc"] == SESSION_START and ends[0]["utc"] == SESSION_END:
            matches.append((events, starts[0], ends[0]))
    require(len(matches) == 1, "sesion suspendida ausente")
    events, start, end = matches[0]
    require(Decimal(str(start["maximum"])) == RESERVATION_USD
            and start["seconds"] == WINDOW_S and start["stop_at"] == STOP_AT,
            "reserva suspendida distinta")
    require(Decimal(str(end["seconds"])) == ELAPSED_S
            and Decimal(str(end["charged_upper_usd"])) == ORIGINAL_WALL_UPPER_USD
            and Decimal(str(end["provider_usd"])) == LEDGER_PROVIDER_USD,
            "cierre suspendido distinto")
    require(end["allocated"] is True and end["removed"] is True and end["exited"] is True
            and end["volume"] == "removed with host-local pod", "cierre o volumen no acreditado")
    requested = [row for row in events if row["event"] == "requested"]
    received = [row for row in events if row["event"] == "received"]
    require(len(requested) == 9 and len(received) == 8
            and requested[-1]["ordinal"] == 9 and requested[-1]["job"] == "cell",
            "entregas de la suspension incorrectas")
    return events, start, end, requested, received


def virtual_ledger(rows, end, upper):
    """Sustituye una sola cota en una copia y prueba el delta completo."""
    original_bytes = canonical(rows)
    copied = deepcopy(rows)
    indexes = [i for i, row in enumerate(rows) if row is end]
    require(len(indexes) == 1, "cierre suspendido ambiguo")
    index = indexes[0]
    before = copied[index]
    before_sha = sha(before)
    copied[index] = dict(before, charged_upper_usd=float(upper))
    after = copied[index]
    require(Decimal(str(before["charged_upper_usd"])) == ORIGINAL_WALL_UPPER_USD
            and Decimal(str(after["charged_upper_usd"])) == upper,
            "sustitucion contable incorrecta")
    require(set(before) == set(after)
            and all(canonical(before[key]) == canonical(after[key])
                    for key in before if key != "charged_upper_usd"),
            "la copia altera mas de un valor")
    changed = [i for i, (left, right) in enumerate(zip(rows, copied, strict=True))
               if canonical(left) != canonical(right)]
    require(changed == [index] and canonical(rows) == original_bytes,
            "la copia no esta aislada del libro")
    return copied, dict(original_rows_sha256=sha(rows), virtual_rows_sha256=sha(copied),
                        original_closed_sha256=before_sha, virtual_closed_sha256=sha(after))


def evidence(rows, requested, received, base):
    names = {row["lease"] for row in rows if row["event"] == "reserved"
             and row["transfer"]["stage"].startswith("T-F0-")}
    found = base["lookup"](Path(os.environ["DWM_DATA"]) / "technical", names)
    proofs, folder = [], None
    for call, item in zip(requested[:8], received, strict=True):
        require(item["receipt_sha256"] in found, "recibo de suspension ausente")
        path, receipt = found[item["receipt_sha256"]]
        require(folder is None or folder == path.parent, "entregas en sedes distintas")
        folder = path.parent
        proofs.append(dict(receipt_sha256=sha(receipt), request_sha256=call["payload_sha256"],
                           files_sha256=sha(receipt["files"])))
    require(folder is not None, "no hay evidencia de entregas")
    call = requested[-1]
    pending = folder / f'{call["ordinal"]:03d}-{call["job"]}.request.json'
    require(pending.resolve(strict=True) == pending and pending.is_file()
            and file_sha(pending) == call["payload_sha256"], "solicitud terminal no acreditada")
    payload = strict_json(pending.read_bytes())
    require(canonical(payload) == pending.read_bytes()
            and payload.get("manifest", {}).get("cell", {}).get("arm") == "Es",
            "solicitud terminal no es Es")
    return proofs, call["payload_sha256"]


def reconcile(doc, ledger, base):
    exact_input(doc)
    hourly = validate_hours(doc["hours"])
    invoiced = suspended_bill(doc["bills"], hourly, len(doc["hours"]))
    rows = records(ledger)
    events, start, end, requested, received = suspended_session(rows, base)
    proofs, pending = evidence(rows, requested, received, base)
    actual = max(LEDGER_PROVIDER_USD, invoiced["totalAmount"])
    suspended_upper = max(RESERVATION_USD, actual + PENDING_DISK_USD)
    require(suspended_upper == RESERVATION_USD, "factura y disco pendiente superan la reserva")
    virtual, substitution = virtual_ledger(rows, end, suspended_upper)
    fresh = base["readings"](virtual, doc["bills"])
    reconciled = base["audit"](virtual + fresh, LEDGER_SHA)
    suspended_rows = [s for s in reconciled["sessions"]
                      if s["start"] == SESSION_START and s["end"] == SESSION_END]
    require(len(suspended_rows) == 1
            and Decimal(suspended_rows[0]["cost_upper_usd"]) == suspended_upper
            and len(suspended_rows[0]["received"]) == 8
            and suspended_rows[0]["requests"] == 9,
            "la auditoria base no conserva la suspension")
    fingerprints = dict(
        ledger_sha256=LEDGER_SHA,
        input_sha256=sha(doc),
        bills_sha256=sha(doc["bills"]),
        hours_sha256=sha(doc["hours"]),
        checked_utc_sha256=sha(doc["checked_utc"]),
        reconciled_audit_sha256=sha(reconciled),
        pending_request_sha256=pending,
        deliveries=proofs,
        substitution=substitution,
    )
    amounts = dict(
        gpu_time_s=f'{Decimal(GPU_BILLED_MS) / 1000:.3f}',
        provider_gpu_usd=f'{invoiced["gpuAmount"]:.8f}',
        provider_disk_usd=f'{invoiced["diskAmount"]:.8f}',
        provider_total_usd=f'{invoiced["totalAmount"]:.8f}',
        recorded_provider_usd=f'{LEDGER_PROVIDER_USD:.8f}',
        recorded_disk_usd=f'{PARTIAL_DISK_USD:.8f}',
        disk_growth_usd=f'{invoiced["diskAmount"] - PARTIAL_DISK_USD:.8f}',
        total_growth_usd=f'{invoiced["totalAmount"] - LEDGER_PROVIDER_USD:.8f}',
        pending_disk_usd=f'{PENDING_DISK_USD:.8f}',
        reservation_usd=f'{RESERVATION_USD:.8f}',
        recorded_wall_upper_usd=f'{ORIGINAL_WALL_UPPER_USD:.8f}',
        suspended_upper_usd=f'{suspended_upper:.8f}',
        accounted_upper_usd=reconciled["accounted_upper_usd"],
        posted_usd=reconciled["posted_usd"],
        available_usd=reconciled["available_usd"],
    )
    return dict(schema="dwm/F0/suspension-reconciliation/1", amounts=amounts, fingerprints=fingerprints)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--guardar", action="store_true", help="publicar el informe separado por huella")
    args = parser.parse_args()
    doc = strict_json(sys.stdin.buffer.read())
    ledger = access.registry() / "runpod_costs.jsonl"
    lock = ledger.with_suffix(".lock")
    require(not ledger.is_symlink() and not lock.is_symlink(), "libro o cierre enlazado")
    base = run_path(str(Path(__file__).with_name("auditar_gasto.py")))
    with lock.open("rb") as stream:
        try:
            fcntl.flock(stream.fileno(), fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            raise AuditError("el libro esta en uso") from None
        before = file_sha(ledger)
        require(before == LEDGER_SHA and before == doc["ledger_sha256"], "el libro ha cambiado")
        result = reconcile(doc, ledger, base)
        require(file_sha(ledger) == before, "el libro cambio durante la auditoria")
        digest = sha(result)
        if args.guardar:
            # env.sh reaches the Windows checkout via the validated $G/w link.
            # Bind the resolved directory to the ledger and this auditor too.
            folder = experiment("F0").resolve(strict=True)
            expected = ledger.resolve(strict=True).parents[1] / "experiments" / "F0"
            require(folder == expected == Path(__file__).resolve(strict=True).parent
                    and folder.is_dir(), "sede de informe invalida")
            path = folder / f"CONCILIACION_{digest[:16]}.json"
            require(not path.is_symlink(), "informe enlazado")
            try:
                publication(path, canonical(result))
            except FileExistsError:
                pass
            require(path.resolve(strict=True) == path and file_sha(path) == digest,
                    "conflicto al guardar el informe")
            print(canonical(dict(report_sha256=digest)).decode())
        else:
            print(canonical(result).decode())


if __name__ == "__main__":
    try:
        main()
    except AuditError as exc:
        sys.exit("Conciliacion no acreditada. " + str(exc))
    except Exception as exc:
        sys.exit("Conciliacion no acreditada. " + type(exc).__name__)
