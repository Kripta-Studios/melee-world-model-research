"""Check the exact test coverage and the pre-run forecast for F0-D.

Use --local before the farm starts. Only the complete check may publish.
No tournament outcomes or trajectories are read.
"""
from argparse import ArgumentParser
import os
from pathlib import Path
import re

from dwm.cloud import gate_records, runtime
from dwm.farm.integrity import experiment, strict_json
from dwm.registry import gates
from dwm.registry.records import records, code_revision, canonical, sha, file_sha, publication

REV = "0bcb89218e133be898e75cb82ced7745d6d824584d11acd0f3c59ccdd37629d8"
INVENTORY = "f66c2351dfafde5e6f80d18eb745f0e6dcf700365bff60c8c09cacd608ebaeb8"
PREDICTION = "4841ef6cb27417881c07136e0a07d06efd1a5f49704d14372225b06c805f5655"
PREFLIGHT = "d0ded15425d6517adc9562094d5147b7f1fd1dff7932085f20bb455c8455ce54"
IDENTITY = dict(code_rev=REV, inventory_sha256=INVENTORY, image_sha256=runtime.IMAGE)
ON_SITE = {
    "G-SOMBRA": (37, "test-F0-12-gate12shadowC.drdblOkJ",
                    "7137f2fc301c1044d4f6ed3984a17636882d351c79125899461a0350b1670282"),
    "G-ESTADISTICA": (18, "test-F0-12-gate12estC.B0Qw1M3i",
                    "13ce811cfde201aef27033aab73fb36b28ded2ed9dcaf938aec314739c24ba91"),
    "G-SUPERVISOR": (39, "test-F0-12-gate12sup2C.acxbAV5x",
                    "9598d6743efc58bbbb088ff79c13ddb824e4b3ffc28c537db0c7c11f80e47265"),
}
CROSS = {"G-ARNES": (66, 14), "G-RNG": (4, 1), "G-ORACULOS": (4, 8)}
COUNT = re.compile(r"^=*\s*(\d+) passed(?:, \d+ (?:deselected|warnings?))* in ([\d.]+)s(?: \([\d:]+\))?\s*=*$")


def verify(ok, msg):
    if not ok:
        raise ValueError(msg)


def archive(exp):
    root = Path(__file__).resolve(strict=True).parents[1]
    target = experiment(exp)
    verify(target.resolve(strict=True) == root / exp, "unexpected experiment root")
    return root / exp


def checked(path, expected):
    verify(path.resolve(strict=True) == path and path.is_file(), "path")
    verify(file_sha(path) == expected, "mismatched hash " + path.name)
    return path.read_bytes()


def summary(s, expected):
    m = COUNT.fullmatch(s)
    verify(m is not None and int(m[1]) == expected and float(m[2]) > 0, "pytest count")
    return dict(passed=expected, elapsed_s=float(m[2]))


def site(name, row, root):
    n, log, digest = ON_SITE[name]
    raw = checked(root / log, digest).decode("utf-8").splitlines()
    verify(raw[-1] == f"{name} PASS {REV}", "terminal gate marker")
    verify([x for x in raw if gate_records._STATUS.search(x)] == row["summary"], "local report")
    verify(len(row["summary"]) == (2 if name == "G-ESTADISTICA" else 1), "summary count")
    if name == "G-ESTADISTICA":
        summary(row["summary"][0], 1)  # child pytest included in the parent count
    return [dict(origin="wsl", log_sha256=digest, **summary(raw[-2], n))]


def split(name, row, root):
    verify(row["identity"] == IDENTITY, "site")
    commands = gate_records.segment(row["command"])
    verify(row["summary"] == [x for part in row["segments"] for x in part["summary"]], "segments")
    evidence = []
    for p, cmd, count, source in zip(row["segments"], commands, CROSS[name], ("runpod", "wsl"), strict=True):
        verify(p["command_sha256"] == gate_records._digest(cmd), "split command")
        verify(p["origin"] == source and p["exit_code"] == 0 and p["passed"] is True, "failed stage")
        verify(len(p["summary"]) == 1 and runtime._hex(p["stdout_sha256"]), "split report")
        item = dict(origin=source, log_sha256=p["stdout_sha256"], **summary(p["summary"][0], count))
        if source == "runpod":
            receipt, = [f for f in root.glob("offsite12-*/???-" + name + ".receipt.json")
                        if file_sha(f) == p["receipt_sha256"]]
            delivery = strict_json(checked(receipt, p["receipt_sha256"]))
            verify(delivery["job"] == name and delivery["exit"] == 0, "receipt job")
            stdout = receipt.parent / receipt.name.removesuffix(".receipt.json") / "stdout.log"
            log = checked(stdout, p["stdout_sha256"]).decode("utf-8")
            report = dict(gate_records._result(source, cmd, 0, log), receipt_sha256=sha(delivery))
            verify(report == p, "receipt and report")
            item.update(receipt_sha256=sha(delivery))
        evidence.append(item)
    return evidence


def forecasts(root, local):
    pred = archive("F0") / ("prevision_" + PREDICTION[:16] + ".json")
    doc = strict_json(checked(pred, PREDICTION))
    verify(doc["code_rev"] == REV and doc["inventory_sha256"] == INVENTORY, "wrong forecast")
    verify(doc["receipt"] == PREFLIGHT and doc["utc"] == "2026-12-13T15:56:20Z", "prediction time")
    source, = [f for f in root.glob("offsite12-*/001-bootstrap.receipt.json") if file_sha(f) == PREFLIGHT]
    verify(file_sha(source.parent / "placement.json") == doc["place_sha256"] == sha(doc["placement"]), "placement")
    verify(set(doc["campaigns"]) == {"F0-smoke", "F0-profile"}, "forecast list")
    for exp, n, k in [("F0-smoke", 8, 1), ("F0-profile", 336, 7)]:
        meta = doc["campaigns"][exp]
        verify(meta["n"] == n and len(meta["cells"]) == k, "forecast coverage")
        verify(set(meta["files"]) == {"prereg.json", "contract.json", "PREREG.md"}, "forecast files")
        if not local:
            data = {x: checked(archive(exp) / x, v) for x, v in meta["files"].items()}
            verify(sorted(strict_json(data["contract.json"])["cells"]) == meta["cells"], "cells")
            verify(strict_json(data["prereg.json"])["games"] == n, "games")
    return doc["campaigns"]


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--local", action="store_true")
    local = parser.parse_args().local
    verify(code_revision() == REV, "current revision")
    commands, rows = gates.commands(), records(gates.gate_log())
    verify(set(gates.PROFILE) == set(ON_SITE) | set(CROSS), "required gates")
    root = Path(os.environ["DWM_DATA"]) / "technical"
    result = dict(schema="dwm/F0/profile-gates/1", identity=IDENTITY, prediction_sha256=PREDICTION,
                  forecasts=forecasts(root, local), gates={}, total=0)
    for name in (ON_SITE if local else gates.PROFILE):
        row = next(r for r in reversed(rows) if r["gate"] == name and r["code_rev"] == REV)
        verify(row["command"] == commands[name] and row["passed"] is True and row["exit_code"] == 0, name)
        items = (site if name in ON_SITE else split)(name, row, root)
        result["gates"][name] = dict(tests=items, evidence_sha256=sha(row), utc=row["fecha_utc"])
        print(name, "+".join(str(x["passed"]) for x in items), sha(row))
        result["total"] += sum(x["passed"] for x in items)
    verify(result["total"] == (94 if local else 191), "coverage")
    print("verified tests", result["total"])
    if not local:
        path = archive("F0") / ("puertas_" + sha(result)[:16] + ".json")
        if not path.exists():
            publication(path, canonical(result))
        checked(path, sha(result))
        print(path.name, sha(result))


if __name__ == "__main__":
    main()
