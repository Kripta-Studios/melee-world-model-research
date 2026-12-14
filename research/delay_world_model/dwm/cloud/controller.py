"""Foreground lease owner. The WSL supervisor is the sole durable campaign authority."""
from __future__ import annotations

import argparse
from contextlib import contextmanager, ExitStack
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time

from dwm.cloud import bridge, endpoint, gate_records, lease_client, runtime as rt
from dwm.data.leak import authority
from dwm.eval import prereg
from dwm.farm import campaign, integrity, supervisor
from dwm.registry import access, gates, runtime
from dwm.registry.records import append, canonical, code_revision, file_sha, publication, records, sha, utc
from dwm.train import lease

ARMS = "A,A0,E-full,E-matched,Ea,Es,Xp,Xz,N2".split(",")
TECHNICAL = rt.SCOPE[:2]
FLOOR = {"bootstrap": 120, "startup": 420, "G-ARNES": 1800, "G-RNG": 900, "G-ORACULOS": 600,
         "F0-smoke": 900, "F0-profile": 1800, "F0a": 1800, "F0b": 1800, "F0c": 1800}


def _log(message, **info):
    print(utc(), message, canonical(info).decode(), flush=True)


def _json(path):
    if path.resolve(strict=True) != path:
        raise ValueError("linked record")
    raw = path.read_bytes()
    obj = integrity.strict_json(raw)
    if canonical(obj) != raw:
        raise ValueError("noncanonical record")
    return obj


def _check_system():
    g = Path(os.environ["G"])
    access.need("STOP-3", "F0 execution")
    if (g != g.resolve(strict=True) or Path(os.environ["DWM"]) != g / "dwm-code"
            or Path(os.environ["MD"]) != g / "melee-llm-dwm"
            or Path(__file__).resolve() != g / "dwm-code/dwm/cloud/controller.py"
            or any(os.environ.get(k) for k in ("DWM_CLOUD_WORKER", "DWM_CLOUD_QUEUE",
                                               "DWM_CLOUD_CONTEXT", "DWM_ARMS", "DWM_PLACEMENT_SHA"))
            or os.environ.get("CUDA_VISIBLE_DEVICES") != ""
            or lease.IMAGE.split(":")[-1] != rt.IMAGE):
        raise ValueError("require the unmodified official WSL supervisor, with local GPU hidden")
    runtime.preflight(1)
    authority()
    return g


def _package(folder, digest):
    g = _check_system()
    if (folder.resolve(strict=True) != folder or folder.parent != g / "dwm-data/technical"
            or not folder.name.startswith("payload12-") or not rt._hex(digest)):
        raise ValueError("unexpected technical package path")
    meta = _json(folder / "package.json")
    doc = rt.read_inventory(folder / "inventory.json", digest)
    if (meta["inventory_sha256"] != digest or meta["code_rev"] != doc["source"]["code_rev"]
            or meta["image_sha256"] != rt.IMAGE or meta["worker_rev"] != doc["worker_rev"]
            or campaign.revisions() != doc["source"] or meta["files"] != len(doc["files"])):
        raise ValueError("package, source or inventory mismatch")
    diag = _json(folder / "diagnostic/result.json")
    parsers = folder / "diagnostic/parser.log"
    if (diag["inventory_sha256"] != digest or diag["result"]["tests"] != "collect-only"
            or diag["result"]["trace_sha256"] != rt.TRACE or diag["result"]["plat_fixture"] is not True
            or diag["result"].get("cpu_arena") != ["melee-llm-base", "melee-llm-dwm"]
            or parsers.resolve(strict=True) != parsers or not parsers.is_file()
            or diag["result"].get("cpu_parser_sha256") != file_sha(parsers)
            or diag["job"] != "diagnostic" or diag["worker_rev"] != doc["worker_rev"]):
        raise ValueError("missing successful CPU diagnostic")
    if (folder / "code.tar.gz").is_symlink() or file_sha(folder / "code.tar.gz") != meta["archive_sha256"]:
        raise ValueError("archive changed after validation")
    return meta, doc


def _check_receipt(receipt, payload, job, dest, name):
    if (receipt["job"] != job or receipt["lease"] != name or receipt["payload_sha256"] != sha(payload)
            or receipt["files"] != endpoint.collect(dest) or type(receipt["exit"]) is not int):
        raise ValueError("transfer receipt mismatch")
    return sha(receipt)


def _record_reads(dest, proof):
    rows = _json(dest / "reads.json")
    for row in rows:
        if (set(row) == {"event", "resource", "utc", "phase"} and row["event"] == "read"
                and row["resource"] == "train" and row["phase"] == "F0"):
            from dwm.eval.probes import RFOX_SHA
            access.require("train", phase="F0", record=False)
            path = access.registry() / "baselines/rfox_train_stats.json"
            if path.is_symlink() or file_sha(path) != RFOX_SHA:
                raise ValueError("Ea training alphabet differs from approved metadata")
            continue
        if (row["event"] != "read" or set(row) != {"event", "resource", "utc", "phase", "seed0", "games"}
                or row["resource"] not in {"F0-smoke", "F0-profile", "F0ab", "F0c"}
                or row["phase"] not in {*rt.SCOPE, "T-DET-02", "T-F0-12"}):
            raise ValueError("unauthorized remote read")
        access.require_seeds(row["resource"], row["seed0"], row["games"], phase=row["phase"], record=False)
    for row in rows:
        append(access.access_log(), dict(row, origin="RunPod", receipt_sha256=proof))
    return len(rows)


def _check_result(record, receipt, doc, payload):
    if (record["payload_sha256"] != sha(payload) or record["job"] != receipt["job"]
            or record["worker_rev"] != doc["worker_rev"] or record["code_rev"] != doc["source"]["code_rev"]
            or record["inventory_sha256"] != sha(doc) or record["image_sha256"] != rt.IMAGE
            or record["result"].get("exit_code", 0) != receipt["exit"]):
        raise ValueError("authentication or return code mismatch")


def _startup(dest, result):
    if result["exit_code"] != 0 or result["stdout_sha256"] != file_sha(dest / "stdout.log"):
        raise ValueError("startup smoke failed")
    text = (dest / "stdout.log").read_bytes().decode("utf-8")
    rows = [integrity.strict_json(s) for s in text.splitlines() if s.startswith("{") and '"technical_prefix"' in s]
    if ([r["arm"] for r in rows] != ARMS or any(r["seeds"] != list(range(20008, 20016)) or r["lanes"] != 8
            or r["hashes"]["MB"] != rt.BINARY or r["design_D"] != (0 if r["arm"] == "A0" else 12) for r in rows)
            or not re.search(r"^9 passed\b", text, re.M) or not re.search(r"^1 passed\b", text, re.M)
            or re.search(r"\b[1-9]\d* (failed|skipped|errors?|xfailed|xpassed)\b", text)
            or "plat transport, fixture only 48 active seat frames" not in text):
        raise ValueError("technical startup coverage is incomplete")
    return rows


def _gates(exp, doc):
    gates.check(exp)
    rows = records(gates.gate_log())
    proofs = []
    for gate in gates.required(exp):
        row = next(r for r in reversed(rows) if r["gate"] == gate and r["command"] == gates.commands()[gate]
                   and (gate in gates.HIST or r["code_rev"] == doc["source"]["code_rev"]))
        if row["passed"] is not True:
            raise ValueError("failed gate " + gate)
        if gate in rt.GATES and row.get("identity", {}).get("inventory_sha256") != sha(doc):
            raise ValueError("wrong site in gate " + gate)
        proofs.append(dict(gate=gate, command=row["command"], code_rev=row["code_rev"],
                           passed=True, evidence_sha256=sha(row)))
    return proofs


def _cell_scope(exp):
    if exp not in rt.SCOPE or exp not in TECHNICAL and not access.done("T-F0-12"):
        raise ValueError("unapproved campaign")
    if exp not in TECHNICAL:
        if not all(access.done("T-F0-" + n) for n in ("13", "14")):
            raise ValueError("missing F0 prerequisites")
    if exp == "F0-profile":
        from dwm.registry import report
        report.check("F0-smoke")
    access.check_phase(exp, check_contract=False)


def _cell_request(request, doc):
    exp, manifest = request["exp"], request["manifest"]
    _cell_scope(exp)
    proof = _gates(exp, doc)
    contract = campaign.load_contract(exp)
    campaign.check_resources(contract, record=False, revalidate=True)
    spec = prereg.verify(exp)
    if spec["requires_decision"] or set(request) != {"exp", "manifest"}:
        raise ValueError("unexpected cell authority")
    cell = contract["cells"][manifest["cell_id"]]
    if (cell["exp_id"] != exp or cell["inventory_sha256"] != sha(doc)
            or canonical(manifest["cell"]) != canonical(cell)
            or manifest["jobs"] != 1 or manifest["attempt_id"] not in (1, 2)):
        raise ValueError("unexpected cell request")
    access.require_seeds(cell["seed_group"], cell["seed0"], cell["games"], phase=exp, record=False)
    bundles = {}
    for parent in ([exp, "F0a"] if exp == "F0b" else [exp]):
        prereg.verify(parent)
        bundles[parent] = {n: (integrity.experiment(parent) / n).read_bytes().decode() for n in rt.CHECKS}
    # The physical worker reconstructs its host, timestamp, Python and GPU information.
    projected = dict(manifest, host="controller", env_info={}, utc="")
    profile = None
    if exp not in TECHNICAL:
        folder = integrity.experiment("F0-profile")
        data = integrity.verified_bundle(folder, "profile.sha256", ("profile.json",))
        profile = {"profile.json": data["profile.json"].decode(),
                   "profile.sha256": (folder / "profile.sha256").read_bytes().decode()}
    return dict(exp=exp, contracts=bundles, gates=proof, manifest=projected, profile=profile)


def _cell_result(dest, result, payload, proof):
    if result.get("before_launch") is True:
        m = payload["manifest"]
        if (result.get("exit_code") != 75 or result.get("request_sha256") != sha(payload)
                or result.get("cell_id") != m["cell_id"] or result.get("attempt_id") != m["attempt_id"]
                or not rt._hex(proof) or (dest / "attempt").exists() or (dest / "response.json").exists()):
            raise ValueError("ambiguous prelaunch failure")
        raise bridge.NotDispatched("verified_prelaunch_refusal_" + proof)
    if result["response_sha256"] != file_sha(dest / "response.json"):
        raise ValueError("attempt response differs")
    response = _json(dest / "response.json")
    if (response["exit_code"] != result["worker_exit"]
            or result["exit_code"] != int(result["worker_exit"] != 0)):
        raise ValueError("inconsistent physical worker exit")
    files = {f.name: file_sha(f) for f in (dest / "attempt").iterdir()}
    if result["artifacts_sha256"] != sha(files):
        raise ValueError("attempt fingerprints differ")
    return response


@contextmanager
def _environment(**settings):
    if any(key in os.environ for key in settings):
        raise ValueError("transport environment already present")
    try:
        os.environ.update({k: str(v) for k, v in settings.items()})
        yield
    finally:
        for key in settings:
            os.environ.pop(key, None)


class Owner:
    def __init__(self, client, folder, doc, logs):
        self.client, self.folder, self.doc, self.logs = client, folder, doc, logs
        self.identity = dict(code_rev=doc["source"]["code_rev"], inventory_sha256=sha(doc), image_sha256=rt.IMAGE)
        self.index = 0
        self.durations = []
        self.finish = None
        self.last = None
        self.close_error = None

    def _step(self, state):
        row = dict(state, utc=utc(), left=self.client.remaining_s, ordinal=self.index)
        append(self.logs / "progress.jsonl", row)
        if state["status"] in {"success", "failed"} or state["age_s"] < 2 or state["age_s"] // 15 % 4 == 0:
            _log("progress", **row)

    def send(self, job, **fields):
        access.need("STOP-3", "F0 offsite dispatch")
        authority()
        runtime.preflight(1)
        if code_revision() != self.identity["code_rev"]:
            raise ValueError("controller revision changed")
        minimum = FLOOR[fields["exp"] if job == "cell" else job]
        if job == "cell" and self.durations:
            minimum = max(minimum, int(max(self.durations)*2 + 300))
        if self.client.remaining_s < minimum:
            _log("insufficient lease window", remaining=self.client.remaining_s, required=minimum)
            if job == "cell":
                raise bridge.NotDispatched("insufficient_lease")
            raise RuntimeError("insufficient lease window for " + job)
        self.index += 1
        stem = f"{self.index:03d}-{job}"
        dest = self.logs / stem
        payload = dict(fields, inventory_sha256=self.identity["inventory_sha256"])
        data = canonical(payload)
        from dwm.cloud.pack import _safe_content
        _safe_content("dispatch.json", data)
        endpoint.validate(job, data)
        publication(self.logs / (stem + ".request.json"), data)
        _log("dispatch", ordinal=self.index, job=job, remaining=self.client.remaining_s)
        receipt = self.client.run(job, data, dest, progress=self._step)
        proof = _check_receipt(receipt, payload, job, dest, self.client.name)
        if receipt["ordinal"] != self.index:
            raise ValueError("wrong ordinal")
        publication(self.logs / (stem + ".receipt.json"), canonical(receipt))
        _log("retrieved", ordinal=self.index, job=job, code=receipt["exit"], files=len(receipt["files"]),
             elapsed_s=round(receipt["duration"], 2), receipt_sha256=proof)
        if (dest / "reads.json").is_file():
            _record_reads(dest, proof)
        if not (dest / "result.json").exists():
            raise RuntimeError("no authenticated job result for " + stem)
        record = _json(dest / "result.json")
        _check_result(record, receipt, self.doc, payload)
        if not (dest / "reads.json").is_file():
            raise ValueError("missing access evidence")
        if job == "cell":
            self.durations.append(receipt["duration"])
        authority()
        return dest, record, proof

    def bootstrap(self):
        _, record, proof = self.send("bootstrap")
        result = record["result"]
        if (result["physical"] != rt.physical(self.doc, record["env"]) or result["trace_sha256"] != rt.TRACE
                or result["gpu"]["name"] != "NVIDIA GeForce RTX 4090" or result["gpu"]["total_bytes"] < 22 * 2**30):
            raise ValueError("worker computation site or fixture mismatch")
        site = dict(env=record["env"], inventory_sha256=sha(self.doc), trace_sha256=rt.TRACE)
        publication(self.logs / "inventory.json", canonical(self.doc))
        publication(self.logs / "placement.json", canonical(site))
        _log("trace and site accepted", receipt=proof, gpu=result["gpu"]["name"], installed=result["installed"])
        return dict(DWM_CLOUD_CONTEXT=self.logs / "placement.json", DWM_PLACEMENT_SHA=sha(site))

    def test(self, gate, remote_command):
        dest, record, receipt = self.send(gate)
        result = record["result"]
        raw = (dest / "stdout.log").read_bytes()
        if (hashlib.sha256(remote_command.encode()).hexdigest() != result["command_sha256"]
                or hashlib.sha256(raw).hexdigest() != result["stdout_sha256"]):
            raise ValueError("unexpected command or pytest output")
        proof = dict(self.identity, gate=gate, receipt_sha256=receipt, **result)
        return result["exit_code"], raw.decode("utf-8"), proof

    def gates(self):
        for gate in rt.GATES:
            matches = [r for r in records(gates.gate_log()) if r["gate"] == gate
                       and r["code_rev"] == self.identity["code_rev"] and r["command"] == gates.commands()[gate]]
            if matches and matches[-1]["passed"] and matches[-1].get("identity") == self.identity:
                _log("gate already verified", gate=gate, evidence_sha256=sha(matches[-1]))
                continue
            row = gate_records.run(gate, self.test, identity=self.identity)
            _log("gate", name=gate, summary=row["summary"], passed=row["passed"])
            if not row["passed"]:
                raise RuntimeError("gate failed " + gate)

    def startup(self):
        dest, record, proof = self.send("startup")
        rows = _startup(dest, record["result"])
        publication(self.logs / "startup.json", canonical(dict(prefixes=rows, receipt_sha256=proof)))
        _log("technical prefixes and plat accepted", arms=[r["arm"] for r in rows], receipt=proof)

    def invoke(self, request):
        body = _cell_request(request, self.doc)
        cell = body["manifest"]["cell"]
        _log("cell", exp=body["exp"], key=body["manifest"]["cell_id"], attempt=body["manifest"]["attempt_id"],
             games=cell["games"], arm=cell["arm"], delay=cell["delay_D"], rival=cell["rival_id"])
        try:
            dest, record, proof = self.send("cell", **body)
            response = _cell_result(dest, record["result"],
                                    dict(body, inventory_sha256=sha(self.doc)), proof)
            if (self.finish and body["exp"] == self.last and response["exit_code"] == 0
                    and self._last_verified(body)):
                try:
                    self.finish()
                    _log("last worker returned and allocation removed")
                except Exception as error:
                    # Preserve a valid delivery even when the provider receipt is incomplete.
                    self.close_error = error
                    _log("provider closure requires verification", category=type(error).__name__)
            return dest
        except Exception as error:
            _log("cell error", category=type(error).__name__)
            raise

    def _last_verified(self, body):
        exp, key = body["exp"], body["manifest"]["cell_id"]
        contract = campaign.load_contract(exp)
        done = {r["cell_id"] for r in supervisor.attempts(supervisor.run_root(exp))
                if r["status"] == "COMPLETE"}
        return set(contract["cells"]) - done == {key}

    def campaign(self, exp):
        _cell_scope(exp)
        _gates(exp, self.doc)
        if self.client.remaining_s < FLOOR[exp]:
            raise RuntimeError("insufficient time for a new campaign")
        _log("prepare or verify sealed campaign", exp=exp)
        cmds = ["bash", "scripts/camp.sh"]
        cwd = os.environ["DWM"]
        subprocess.run([*cmds, "--prepare", exp], check=True, cwd=cwd)
        contract = campaign.load_contract(exp)
        campaign.check_resources(contract, record=False, revalidate=True)
        prereg.verify(exp)
        queue = Path(tempfile.mkdtemp(dir=self.logs, prefix="queue-" + exp + "-"))
        with _environment(DWM_CLOUD_QUEUE=queue):
            cmd = [*cmds, exp, "1"]
            _log("CAMP", exp=exp, jobs=1, contract_sha256=sha(contract))
            proc = subprocess.Popen(cmd, cwd=cwd, stdin=subprocess.DEVNULL)
            code = bridge.drive(proc, self.invoke)
            if self.close_error is not None:
                raise self.close_error
            if code:
                raise subprocess.CalledProcessError(code, cmd)
        supervisor.verify(supervisor.run_root(exp), contract)
        _log("campaign verified", exp=exp, cells=len(contract["cells"]))


def _prerequisites(scope, doc):
    if not all(access.done("T-F0-" + f"{n:02}") for n in (*range(1, 12), 13, 14)):
        raise ValueError("missing technical prerequisites")
    if scope == "calibration" and not access.done("T-F0-12"):
        raise ValueError("technical campaigns not closed")
    needed = gates.required("F0-profile" if scope != "calibration" else "F0a")
    prior = records(gates.gate_log())
    for name in needed:
        if name in rt.GATES:
            continue
        rows = [r for r in prior if r["gate"] == name and r["command"] == gates.commands()[name]
                and (name in gates.HIST or r["code_rev"] == doc["source"]["code_rev"])]
        if not rows or rows[-1]["passed"] is not True:
            raise ValueError("missing local gate before allocation " + name)
    for exp in (TECHNICAL if scope != "calibration" else rt.SCOPE[2:]):
        if (integrity.experiment(exp) / "contract.json").is_file():
            old = campaign.load_contract(exp)
            if any(c.get("inventory_sha256") != sha(doc) for c in old["cells"].values()):
                raise ValueError("different already sealed inventory")
            if supervisor.state_of(supervisor.run_root(exp)) in {"failed", "running"}:
                raise ValueError("campaign cannot be resumed")


def launch(folder, digest, duration, hold_usd, scope):
    if scope not in {"technical", "calibration"}:
        raise ValueError("unknown cloud purpose")
    meta, doc = _package(folder, digest)
    _prerequisites(scope, doc)
    logs = Path(tempfile.mkdtemp(dir=folder.parent, prefix="offsite12-"))
    _log("local evidence directory", root=logs.name, digest=digest, scope=scope, seconds=duration,
         hold_usd=hold_usd, upper_usd=lease.bound(duration), bytes=meta["compressed"])
    with ExitStack() as session:
        client = session.enter_context(lease_client.session(folder / "code.tar.gz", meta["archive_sha256"],
                                                            duration=duration, hold_usd=hold_usd))
        _log("uploaded", hourly=client.rate, available_s=client.remaining_s)
        owner = Owner(client, folder, doc, logs)
        owner.finish = session.close
        owner.last = TECHNICAL[-1] if scope == "technical" else rt.SCOPE[-1]
        placement = owner.bootstrap()
        owner.gates()
        if scope == "technical":
            owner.startup()
        with _environment(**placement):
            for exp in (TECHNICAL if scope == "technical" else rt.SCOPE[2:]):
                owner.campaign(exp)
    _log("all requested returns verified and allocation removed", directory=logs.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", required=True, type=Path)
    parser.add_argument("--inventory-sha256", required=True)
    parser.add_argument("--duration", required=True, type=int)
    parser.add_argument("--hold-usd", required=True, type=float)
    parser.add_argument("--scope", required=True, choices=["technical", "calibration"])
    cli = parser.parse_args()
    launch(cli.folder, cli.inventory_sha256, cli.duration, cli.hold_usd, cli.scope)
