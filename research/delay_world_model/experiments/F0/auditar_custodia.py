"""Custodia T-F0-12. Ejecutar en WSL, tras cerrar ambas campañas y las reservas.

PYTHONPATH="$DWM" "$PY" -B "$DWM_EXP/F0/auditar_custodia.py"

No lanza procesos, consulta proveedores ni carga modelos. Solo publica una
atestación por contenido. Ni las salidas de juego ni los nombres de las
máquinas o de las reservas forman parte de la atestación.
"""
from collections import defaultdict
from datetime import datetime
import fcntl
import math
import os
from pathlib import Path
import sys

from dwm.cloud import bridge, controller, endpoint, gate_records, runtime as rt
from dwm.farm import campaign, integrity, supervisor, technical, thermal
from dwm.registry import access, gates, report
from dwm.registry.records import canonical, code_revision, file_sha, publication, sha


REV = "0bcb89218e133be898e75cb82ced7745d6d824584d11acd0f3c59ccdd37629d8"
INV = "f66c2351dfafde5e6f80d18eb745f0e6dcf700365bff60c8c09cacd608ebaeb8"
ARCHIVE = "137f8e4366ffe795c493147b9f5a852168ba1e759324fa1c47b169bdcc5296e2"
IDENTITY = dict(code_rev=REV, inventory_sha256=INV, image_sha256=rt.IMAGE)
TARGETS = {"F0-smoke": 8, "F0-profile": 336}


class AuditError(Exception):
    """Solo acepta mensajes fijos, nunca texto procedente de los archivos."""


def require(condition, reason):
    if not condition:
        raise AuditError(reason)


def same(a, b, reason):
    # La igualdad normal de Python confunde True, 1 y 1.0.
    require(canonical(a) == canonical(b), reason)


def regular(path):
    require(path.resolve(strict=True) == path and path.is_file() and path.stat().st_nlink == 1,
            "archivo ausente o enlazado")
    return path


def directory(path):
    require(path.resolve(strict=True) == path and path.is_dir(), "directorio no aislado")
    return path


def document(path):
    raw = regular(path).read_bytes()
    obj = integrity.strict_json(raw)
    require(canonical(obj) == raw, "documento no canónico")
    return obj


def journal(path):
    with regular(path).open("rb") as stream:
        for line in stream:
            row = integrity.strict_json(line)
            require(isinstance(row, dict) and canonical(row) + b"\n" == line,
                    "registro no canónico o incompleto")
            yield row


def stamp(value):
    return datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ")


def duration(value):
    require(type(value) in (float, int) and math.isfinite(value) and value >= 0,
            "duración inválida")
    return value


def _billing(row, session, pods, history):
    """Única anotación admisible tras el cierre, conforme a auditar_gasto --post."""
    start, end = session["reserve"], session["closed"]
    require(set(row) == {"event", "lease", "pod_id", "totals", "utc"}
            and row["event"] == "provider_billing" and end is not None
            and row["lease"] == start["lease"] == end["lease"]
            and end["allocated"] is True and end["removed"] is True and end["exited"] is True
            and type(row["pod_id"]) is str and bool(row["pod_id"].strip())
            and row["pod_id"] == end["pod_id"] and row["pod_id"] in pods,
            "facturación sin reserva y retirada acreditadas")
    dates = []
    for event in (start, end, row):
        value = event["utc"]
        when = stamp(value)
        require(when.isoformat(timespec="seconds") + "Z" == value, "fecha de facturación no canónica")
        dates.append(when)
    require(dates[0] <= dates[1] <= dates[2] and (not history or history[-1][0] <= dates[2]),
            "facturación fuera de secuencia")
    totals = row["totals"]
    require(type(totals) is dict and set(totals) == {"totalAmount", "diskAmount", "gpuAmount", "timeBilledMs"},
            "campos de facturación incorrectos")
    amounts = [*totals.values(), start["maximum"], end["charged_upper_usd"]]
    if end.get("provider_usd") is not None:
        amounts.append(end["provider_usd"])
    require(all(type(v) in (float, int) and math.isfinite(v) and v >= 0 for v in amounts)
            and abs(totals["totalAmount"] - totals["diskAmount"] - totals["gpuAmount"]) < 1e-6,
            "importe de facturación incoherente")
    require(type(start["seconds"]) is int and start["seconds"] > 0
            and totals["timeBilledMs"] <= 1000 * start["seconds"]
            and max(totals["totalAmount"], end["charged_upper_usd"], end.get("provider_usd") or 0)
            <= start["maximum"], "facturación superior al límite de la reserva")
    require(all(totals != previous for _, previous in history), "facturación duplicada")
    history.append((dates[2], totals))


def closed_sessions(ledger):
    sessions, known = {}, set()
    pods, bills = defaultdict(set), defaultdict(list)
    for row in journal(ledger):
        event, lease = row["event"], row["lease"]
        if event == "reserved":
            known.add(lease)
        if event == "provider_billing":
            require(lease in known, "facturación sin reserva")
        if event == "reserved" and row["transfer"].get("archive") == ARCHIVE:
            require(lease not in sessions and row["transfer"]["stage"] == "T-F0-12",
                    "reserva duplicada o ajena")
            sessions[lease] = dict(sequence=len(sessions) + 1, reserve=row, uploaded=False,
                                   requests=[], received=[], closed=None)
        if lease not in sessions:
            continue
        s = sessions[lease]
        if event == "provider_billing":
            _billing(row, s, pods[lease], bills[lease])
            continue
        require(s["closed"] is None, "incidencia posterior al cierre")
        if event in {"created", "reconciled"} and row.get("pod_id"):
            pods[lease].add(row["pod_id"])
        if event == "uploaded":
            require(not s["uploaded"] and row["payload_sha256"] == ARCHIVE
                    and row["bytes"] == s["reserve"]["transfer"]["bytes"], "carga incorrecta")
            s["uploaded"] = True
        elif event == "requested":
            require(s["uploaded"] and len(s["requests"]) == len(s["received"]),
                    "solicitudes solapadas o sin carga")
            s["requests"].append(row)
        elif event == "received":
            require(len(s["requests"]) == len(s["received"]) + 1, "entrega sin solicitud")
            s["received"].append(row)
        elif event == "closed":
            require(row["removed"] is True and type(row["allocated"]) is bool
                    and (not row["allocated"] or row["exited"] is True)
                    and (row["allocated"] or not s["uploaded"]), "sin prueba de retirada")
            s["closed"] = row
    require(sessions and all(s["closed"] and len(s["requests"]) == len(s["received"])
                             for s in sessions.values()), "reserva o solicitud sin cerrar")
    return sessions


def locate(root, sessions):
    """Une el libro de costes con los documentos sin fiarse del nombre temporal."""
    found = {}
    for folder in sorted(root.glob("offsite12-*")):
        directory(folder)
        for path in sorted(folder.glob("*.receipt.json")):
            receipt = document(path)
            if receipt["lease"] not in sessions:
                continue
            digest = sha(receipt)
            require(digest not in found, "recibo repetido")
            found[digest] = path, receipt
    return found


def delivery(root, lease, ordinal, request, received, found):
    proof = received["receipt_sha256"]
    path, receipt = found.pop(proof)
    job = receipt["job"]
    require(job in ("bootstrap", *rt.GATES, "startup", "cell"), "trabajo fuera de T-F0-12")
    stem = f"{ordinal:03d}-{job}"
    require(path.name == stem + ".receipt.json" and path.parent.parent == root,
            "nombre de entrega incorrecto")
    item = directory(path.parent / stem)
    payload = document(item.with_suffix(".request.json"))
    endpoint.validate(job, canonical(payload))
    require(payload["inventory_sha256"] == INV and request["payload_sha256"] == sha(payload)
            and request["job"] == received["job"] == job, "solicitud o trabajo distinto")
    same([receipt["ordinal"], request["ordinal"], received["ordinal"]], [ordinal] * 3,
         "secuencia de entrega incorrecta")
    require(type(receipt["exit"]) is int and -255 <= receipt["exit"] <= 255
            and received["success"] is (receipt["exit"] == 0)
            and received["sha256"] == sha(receipt["files"]), "estado o lista de entrega incorrectos")
    same(received["seconds"], duration(receipt["duration"]), "duración de recibo distinta")
    endpoint.manifest(receipt["files"])
    require(controller._check_receipt(receipt, payload, job, item, lease) == proof,
            "recibo no autenticado")
    require(set(receipt) == {"job", "lease", "ordinal", "payload_sha256", "exit", "files", "duration"},
            "campos de recibo imprevistos")
    if job != "cell":
        same(payload, dict(inventory_sha256=INV), "parámetros imprevistos")
    return item, payload, receipt, proof


def check_reads(item, digest, accesses, mandatory):
    file = item / "reads.json"
    if not mandatory and not file.exists():
        require(digest not in accesses, "lecturas sin entrega")
        return
    rows = document(file)
    require(type(rows) is list, "historial de lecturas incorrecto")
    for row in rows:
        stamp(row["utc"])
        require(row["event"] == "read", "evento ajeno al trabajador")
        if row["resource"] == "train":
            require(set(row) == {"event", "resource", "utc", "phase"} and row["phase"] == "F0",
                    "acceso de entrenamiento inesperado")
        else:
            require(set(row) == {"event", "resource", "utc", "phase", "seed0", "games"}
                    and row["resource"] in {"F0-smoke", "F0-profile", "F0ab", "F0c"}
                    and row["phase"] in {*rt.SCOPE, "T-DET-02", "T-F0-12"}, "lectura ajena")
            access.require_seeds(row["resource"], row["seed0"], row["games"],
                                 phase=row["phase"], record=False)
    same(accesses.get(digest, []), [dict(row, origin="RunPod", receipt_sha256=digest) for row in rows],
         "lecturas sin correspondencia en el registro local")


def check_gates(exp, proofs, index, commands, remote):
    require([p["gate"] for p in proofs] == list(gates.required(exp)), "faltan puertas de prueba")
    for proof in proofs:
        name = proof["gate"]
        row = index[proof["evidence_sha256"]]
        same(proof, dict(gate=name, command=commands[name], code_rev=REV, passed=True,
                         evidence_sha256=sha(row)), "prueba de puerta incorrecta")
        same({k: row[k] for k in ("gate", "command", "code_rev", "passed")},
             {k: proof[k] for k in ("gate", "command", "code_rev", "passed")},
             "puerta no aprobada con la revisión requerida")
        if name in rt.GATES:
            first, second = row["segments"]
            same(row["identity"], IDENTITY, "puerta de otra instalación")
            same(first, remote[first["receipt_sha256"]], "prueba remota distinta")
            _, command = gate_records.segment(commands[name])
            require(first["passed"] is True and second["passed"] is True
                    and second["origin"] == "wsl" and second["exit_code"] == 0
                    and second["command_sha256"] == gate_records._digest(command)
                    and rt._hex(second["stdout_sha256"]) and row["summary"] == first["summary"] + second["summary"],
                    "segmentos de prueba sin acreditar")


def projection(manifest):
    return dict(manifest, host="controller", env_info={}, utc="")


def check_worker(item, body, record, proof, context):
    exp, m = body["exp"], body["manifest"]
    require(exp in TARGETS and body["profile"] is None
            and set(body) == {"inventory_sha256", "contracts", "gates", "manifest", "profile", "exp"},
            "solicitud fuera del ámbito técnico")
    same(body["contracts"], {exp: context["bundles"][exp]}, "contrato remoto distinto")
    check_gates(exp, body["gates"], context["gates"], context["commands"], context["remote"])
    key, attempt = m["cell_id"], m["attempt_id"]
    cell = context["contracts"][exp]["cells"][key]
    same(m["cell"], cell, "celda remota distinta")
    same({k: cell[k] for k in context["physical"]}, context["physical"], "equipo o imagen distintos")
    require(type(attempt) is int and attempt in (1, 2), "intento remoto inválido")
    identity = exp, key, attempt
    try:
        response = controller._cell_result(item, record["result"], body, proof)
    except bridge.NotDispatched as refusal:
        require(refusal.reason == "verified_prelaunch_refusal_" + proof, "rechazo ambiguo")
        require(proof not in context["refused"], "rechazo repetido")
        context["refused"][proof] = (item.parent, identity, m)
        return
    require(identity not in context["workers"], "dos entregas para el mismo intento")
    manifest = document(item / "attempt/manifest.json")
    same(projection(manifest), m, "manifiesto del proceso físico distinto")
    info = manifest["env_info"]
    require("4090" in info["nvidia_smi"] and info["python"] == record["env"].split()[-1]
            and info["jobs"] == info["workers"] == 1, "entorno del proceso físico no acreditado")
    alerts = document(item / "alerts.json")
    require(response["alert"] is bool(alerts and alerts[-1]["event"] == "ALERT"), "alerta discordante")
    same(document(item / "response.json"), response, "respuesta no canónica")
    context["workers"][identity] = dict(item=item, manifest=m, proof=proof, response=response,
                                        elapsed=record["elapsed_s"], sequence=context["sequence"])

def transport(root, sessions, registry, context):
    found = locate(root, sessions)
    locations = {p.parent for p, _ in found.values() if (p.parent / "placement.json").exists()}
    require(locations, "no hay instalación acreditada")
    inventories = {folder: rt.read_inventory(regular(folder / "inventory.json"), INV)
                   for folder in locations}
    inventory = next(iter(inventories.values()))
    require(inventory["source"]["code_rev"] == REV, "revisión del inventario incorrecta")
    accesses = defaultdict(list)
    for row in journal(registry / "access_log.jsonl"):
        if row.get("origin") == "RunPod":
            accesses[row["receipt_sha256"]].append(row)
        require(not (row.get("event") == "open" and row.get("stop") in {"STOP-A", "STOP-B", "STOP-5", "STOP-10"}),
                "ya se abrió una fase reservada")
    context.update(gates={sha(r): r for r in journal(registry / "test_gates.jsonl")},
                   commands=gates.commands(), remote={}, workers={}, refused={}, queues={})
    assignments, visited = [], set()
    for lease, session in sessions.items():
        sequence = context["sequence"] = session["sequence"]
        site = dict(sequence=sequence, reserved_sha256=sha(session["reserve"]),
                    closed_sha256=sha(session["closed"]), deliveries=[])
        assignments.append(site)
        base = None
        for n, (request, received) in enumerate(zip(session["requests"], session["received"], strict=True), 1):
            item, body, receipt, proof = delivery(root, lease, n, request, received, found)
            job = receipt["job"]
            if n == 1:
                require(job == "bootstrap" and item.parent not in visited, "inicio de sesión incorrecto")
                base = item.parent
                visited.add(base)
            require(item.parent == base and (job == "bootstrap") == (n == 1), "entrega de otra sesión")
            has_result = (item / "result.json").exists()
            check_reads(item, proof, accesses, mandatory=has_result)
            site["deliveries"].append(dict(ordinal=n, job=job, receipt_sha256=proof,
                                           request_sha256=sha(request), received_sha256=sha(received),
                                           files_sha256=sha(receipt["files"]), files=len(receipt["files"]),
                                           exit=receipt["exit"], seconds=receipt["duration"]))
            if not has_result:
                require(receipt["exit"] != 0 and job != "cell" and n == len(session["received"]),
                        "falta resultado autenticado")
                continue
            doc = document(item / "result.json")
            controller._check_result(doc, receipt, inventory, body)
            require(duration(doc["elapsed_s"]) <= receipt["duration"], "duración imposible de la entrega")
            result = doc["result"]
            if job == "bootstrap" and receipt["exit"] == 0:
                context["physical"] = rt.physical(inventories[base], doc["env"])
                same(result["physical"], context["physical"], "equipo físico distinto del inventario")
                require(result["trace_sha256"] == rt.TRACE and result["gpu"]["name"] == "NVIDIA GeForce RTX 4090"
                        and result["gpu"]["total_bytes"] >= 22 * 2**30, "traza o GPU no admitida")
                placement = document(base / "placement.json")
                same(placement, dict(env=doc["env"], inventory_sha256=INV, trace_sha256=rt.TRACE),
                     "instalación no acreditada")
                site.update(placement_sha256=sha(placement), physical_sha256=sha(context["physical"]),
                            gpu_sha256=sha(result["gpu"]), installed_sha256=sha(result["installed"]))
            elif job != "bootstrap":
                require("placement_sha256" in site and context["physical"]["env"] == doc["env"],
                        "trabajo ajeno a la instalación")
                if job in rt.GATES:
                    command, _ = gate_records.segment(context["commands"][job])
                    evidence = dict(IDENTITY, gate=job, receipt_sha256=proof, **result)
                    output = regular(item / "stdout.log").read_bytes().decode("utf-8")
                    context["remote"][proof] = gate_records._remote(job, command, IDENTITY,
                                                                   (receipt["exit"], output, evidence))
                elif job == "startup" and receipt["exit"] == 0:
                    require("startup_sha256" not in site, "arranque repetido")
                    rows = controller._startup(item, result)
                    startup = document(base / "startup.json")
                    same(startup, dict(prefixes=rows, receipt_sha256=proof), "prefijos no acreditados")
                    site["startup_sha256"] = sha(startup)
                elif job == "cell":
                    require("startup_sha256" in site, "celda sin arranque comprobado")
                    check_worker(item, body, doc, proof, context)
        if base:
            for exp in TARGETS:
                for queue in base.glob("queue-" + exp + "-*"):
                    directory(queue)
                    require("startup_sha256" in site and not bridge._active(queue), "cola todavía activa o sin arranque")
                    same(document(queue / "ready.json"), dict(jobs=1), "cola no preparada")
                    context["queues"][queue.relative_to(root).as_posix()] = (exp, queue, {"driver.lock", "ready.json"})
            expected = {f"{d['ordinal']:03d}-{d['job']}" for d in site["deliveries"]}
            for suffix in (".request.json", ".receipt.json"):
                require({p.name.removesuffix(suffix) for p in base.glob("*" + suffix)} == expected,
                        "documento de transporte huérfano")
    require(not found, "recibo sin asiento en el libro de entregas")
    return assignments


def check_queue(path, identity, worker, context):
    """Recorre cada reserva del intento y exige una única respuesta final."""
    exp, key, attempt = identity
    cell = context["contracts"][exp]["cells"][key]
    token = f"{key}-{attempt}"
    prefix = f"cloud-{attempt}."
    pending = set(path.parent.glob(prefix + "*"))
    chain, previous = [], None
    while pending:
        ordinal = len(chain) + 1
        stem = prefix if ordinal == 1 else f"{prefix}{ordinal}."
        marker = path.parent / (stem + "json")
        pending.remove(marker)
        reservation = document(marker)
        owner, queue, controls = context["queues"][reservation["queue"]]
        require(owner == exp and token + ".request" not in controls, "reserva ajena o repetida")
        request = document(queue / (token + ".request"))
        m = request["manifest"]
        require(set(request) == {"exp", "manifest"} and request["exp"] == exp
                and m["host"] == "remote" and m["env_info"]["nvidia_smi"] == "remote",
                "solicitud local no reconocida")
        with controller._environment(DWM_CLOUD_QUEUE=queue):
            require(bridge._identity(m, cell, attempt) == token, "identidad de cola distinta")
        same(reservation, bridge._reservation(queue, request, previous), "cadena de reservas rota")
        same(document(queue / (token + ".claimed")), dict(request_sha256=sha(request)),
             "solicitud no reclamada")
        controls.update(token + suffix for suffix in (".request", ".claimed", ".ack"))
        ack = document(queue / (token + ".ack"))
        chain.append(dict(reservation_sha256=sha(reservation), request_sha256=sha(request), ack_sha256=sha(ack)))
        witness = path.parent / (stem + "refusal")
        if witness in pending:
            pending.remove(witness)
            refused = bridge._refusal(queue, token, reservation)
            same(document(witness), refused, "rechazo local distinto")
            controls.add(token + ".refused")
            previous = sha(refused)
            same(ack, dict(refusal_sha256=previous), "rechazo sin acuse")
            reason = refused["reason"]
            if reason != "insufficient_lease":
                digest = reason.removeprefix("verified_prelaunch_refusal_")
                require(digest != reason and rt._hex(digest), "rechazo previo al arranque no probado")
                base, ident, template = context["refused"].pop(digest)
                require(base == queue.parent and ident == identity, "rechazo de otra entrega")
                same(template, projection(m), "rechazo de otra solicitud")
            continue
        require(not pending and queue.parent == worker["item"].parent, "entrega final ambigua")
        same(projection(m), worker["manifest"], "proyección de cola distinta")
        with controller._environment(DWM_CLOUD_QUEUE=queue):
            reply = bridge._receipt(worker["item"], queue, request)
        same(document(queue / (token + ".reply")), reply, "respuesta de cola alterada")
        same(ack, dict(reply_sha256=sha(reply)), "respuesta sin acuse")
        controls.add(token + ".reply")
        return reply, chain
    raise AuditError("intento sin reserva resuelta")


def check_thermal(path, entry, elapsed):
    code, reading = supervisor.stored_thermal(path)
    require(code == entry["exit_code"], "salida térmica discordante")
    same(reading, entry["thermal"], "registro térmico distinto del supervisor")
    thermal.validate(reading)
    before = reading["before"]
    samples = before["samples"]
    times = [stamp(r["utc"]) for r in samples]
    launched = stamp(document(path / "manifest.json")["utc"])
    end = stamp(reading["after"]["utc"])
    require(times == sorted(times) and times[-1] <= launched <= end and before["wait_s"] <= elapsed
            and (end - times[0]).total_seconds() <= elapsed + 1, "intervalo térmico imposible")
    # El reloj UTC se guarda con precisión de un segundo. Las duraciones son monotónicas.
    for sample, utc in zip(samples, times, strict=True):
        delta = (utc - times[0]).total_seconds()
        require(abs(delta - (sample["elapsed_s"] - samples[0]["elapsed_s"])) <= 1,
                "tiempo térmico incompatible con UTC")
    if entry["status"] == "COMPLETE":
        summary = document(path / "summary.json")
        require(before["wait_s"] + max(duration(summary[k]) for k in ("wall_s", "load_s")) <= elapsed,
                "tiempo de ejecución incompatible con la espera térmica")
    return dict(sha256=sha(reading), confirmed=before["confirmed"], wait_s=before["wait_s"],
                samples=len(samples), measured=all(reading["delta_" + k] is not None for k in ("sw_us", "hw_us")))

def prepare(exp, root, context):
    archive = directory(integrity.experiment(exp).resolve(strict=True))
    files = {f: regular(archive / f).read_bytes() for f in rt.CHECKS}
    context["bundles"][exp] = {k: v.decode("utf-8") for k, v in files.items()}
    seals = files["PREREG.sha256"].splitlines(keepends=True)
    require(sorted(seals) == sorted(f"{file_sha(archive / f)}  {f}\n".encode()
                                    for f in ("PREREG.md", "prereg.json")), "sello de prerregistro distinto")
    contract = document(archive / "contract.json")
    same(campaign.load_contract(exp), contract, "contrato no verificado")
    spec = document(archive / "prereg.json")
    require(contract["code_rev"] == REV and spec["requires_decision"] is False
            and sum(c["games"] for c in contract["cells"].values()) == TARGETS[exp], "diseño técnico distinto")
    context["contracts"][exp] = contract
    for name in ("rows.jsonl", "attempts.jsonl", "manifest.json"):
        require(file_sha(regular(root / name)) == file_sha(regular(archive / name)),
                "archivo distinto del supervisor")
    same(document(root / "manifest.json"), dict(contract=contract, sha256=sha(contract), jobs=1),
         "manifiesto de campaña distinto")
    entries = list(journal(root / "attempts.jsonl"))
    same(entries, supervisor.attempts(root), "historial del supervisor distinto")
    context["entries"][exp] = entries
    return archive


def audit_attempts(exp, root, archive, context):
    batches, used = [], set()
    contract = context["contracts"][exp]
    for entry in context["entries"][exp]:
        key, attempt = entry["cell_id"], entry["attempt_id"]
        identity = exp, key, attempt
        require(entry["exp_id"] == exp and key in contract["cells"] and type(attempt) is int
                and type(entry["exit_code"]) is int and entry["status"] in {"COMPLETE", "FAILED"},
                "intento no reconocido")
        worker = context["workers"].pop(identity)
        path = directory(supervisor.attempt_path(root, key, attempt))
        reply, chain = check_queue(path, identity, worker, context)
        expected = {**reply["files"], "worker.exit": file_sha(regular(path / "worker.exit"))}
        require(set(p.name for p in path.iterdir()) == set(expected)
                and all(file_sha(regular(path / name)) == digest for name, digest in expected.items()),
                "archivos de intento distintos de la entrega")
        same(expected, entry["hashes"], "huellas locales distintas del historial")
        same(supervisor.fingerprint(path), expected, "huellas distintas del supervisor")
        require(entry["exit_code"] == reply["exit_code"] == worker["response"]["exit_code"]
                and (path / "worker.exit").read_bytes() == f"{entry['exit_code']}\n".encode(),
                "código de salida distinto")
        timing = check_thermal(path, entry, worker["elapsed"])
        used.add(path)
        batches.append(dict(cell_id=key, attempt_id=attempt, status=entry["status"],
                            session=worker["sequence"], receipt_sha256=worker["proof"],
                            files_sha256=sha(expected), reply_sha256=sha(reply), chain=chain,
                            thermal=timing, elapsed_s=worker["elapsed"]))
    require(set(root.glob("*/attempt-*")) == used, "intento sin registrar")
    for marker in root.glob("*/cloud-*"):
        require(any(marker.parent == p.parent and marker.name.startswith(f"cloud-{p.name[-1]}.")
                    for p in used), "reserva sin intento registrado")
    supervisor.verify(root, contract)
    spec = document(archive / "prereg.json")
    _, hashes = technical.evidence(exp, spec, contract, file_sha(archive / "rows.jsonl"))
    analysis = document(archive / "analysis.json")
    require(analysis["contract_sha"] == sha(contract) and analysis["prereg_sha"] == sha(spec)
            and analysis["games"] == TARGETS[exp] and regular(archive / "REPORT.md").read_bytes()
            == report.render(exp, analysis), "informe distinto del análisis técnico")
    return dict(games=TARGETS[exp], contract_sha256=sha(contract), prereg_sha256=sha(spec),
                archive=hashes, report_sha256=file_sha(archive / "REPORT.md"),
                analysis_sha256=sha(analysis), batches=batches)


def audit(registry):
    require(sys.version_info[:2] == (3, 12) and code_revision() == REV,
            "se necesita Python 3.12 y la revisión fijada para T-F0-12")
    require(not any(k in os.environ for k in ("DWM_CLOUD_WORKER", "DWM_CLOUD_QUEUE", "DWM_CLOUD_CONTEXT")),
            "ejecutar fuera del controlador y de la cola")
    root = directory(bridge._base())
    runs = {exp: supervisor.run_root(exp) for exp in TARGETS}
    require(all(supervisor.state_of(p) == "complete" for p in runs.values()), "campañas sin cerrar")
    ledger = registry / "runpod_costs.jsonl"
    sessions = closed_sessions(ledger)
    context = dict(contracts={}, entries={}, bundles={})
    archives = {exp: prepare(exp, path, context) for exp, path in runs.items()}
    assignments = transport(root, sessions, registry, context)
    experiments = {exp: audit_attempts(exp, path, archives[exp], context) for exp, path in runs.items()}
    require(not context["workers"] and not context["refused"], "entregas o rechazos sin consumir")
    for _, queue, expected in context["queues"].values():
        require({regular(p).name for p in queue.iterdir()} == expected and not bridge._active(queue),
                "cola activa o con documentos huérfanos")
    require(all(supervisor.state_of(p) == "complete" for p in runs.values()) and code_revision() == REV,
            "cambió la revisión o el estado durante la auditoría")
    return dict(schema="dwm/technical/custody/1", **IDENTITY, archive_sha256=ARCHIVE,
                auditor_sha256=file_sha(Path(__file__).resolve(strict=True)),
                assignments=assignments, experiments=experiments)


def main():
    # G/w puede ser un enlace a W. Se resuelven esas raíces autorizadas una
    # sola vez, manteniendo el veto de enlaces dentro de cada archivo.
    registry = directory(access.registry().resolve(strict=True))
    project = directory(integrity.experiment("F0").resolve(strict=True))
    with regular(registry / "runpod_costs.lock").open("rb") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            raise AuditError("el controlador aún tiene una reserva activa") from None
        result = audit(registry)
        digest = sha(result)
        path = project / f"custodia_{digest[:16]}.json"
        try:
            publication(path, canonical(result))
        except FileExistsError:
            pass
        require(file_sha(regular(path)) == digest, "conflicto al publicar la atestación")
    print(canonical(dict(file=path.name, sha256=digest, games=sum(TARGETS.values()),
                         attempts=sum(len(e["batches"]) for e in result["experiments"].values()),
                         sessions=len(result["assignments"]))).decode())


if __name__ == "__main__":
    try:
        main()
    except AuditError as exc:
        sys.exit(f"Custodia no acreditada. {exc}")
    except Exception as exc:
        # No reenviar trazas, rutas, variables, identificadores ni contenido de filas.
        sys.exit("Custodia no acreditada. " + type(exc).__name__)
