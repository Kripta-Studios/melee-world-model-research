"""Literal R3 test gates. A skipped case cannot earn a pass."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess

from dwm.registry.records import records, append, code_revision, utc
from dwm.farm.sites import TECHNICAL

PROFILE = ("G-ARNES", "G-ORACULOS", "G-SOMBRA", "G-RNG", "G-SUPERVISOR", "G-ESTADISTICA")
CAL = ("G-ARNES", "G-RNG", "G-SUPERVISOR", "G-ESTADISTICA", "G-HIST-FARM")
MECH = CAL + ("G-ORACULOS", "G-SOMBRA")
DIRECT = CAL + ("G-DATOS-OFFLINE", "G-ALUMNOS")
CLOSED = MECH + ("G-DINAMICA", "G-ALUMNOS", "G-CONGELACION", "G-HIST-REP")
HIST = {"G-HIST-FARM", "G-HIST-REP"}
FARM = {"G-ARNES-BASE", "G-ARNES", "G-ORACULOS", "G-SOMBRA", "G-RNG", "G-GRAFO",
        "G-HIST-FARM", "G-SUPERVISOR", "G-DATOS-SIM", "G-DINAMICA", "G-ALUMNOS",
        "G-BANCO", "G-CONSUMIDOR", "G-TIEMPO-REAL", "G-DOLPHIN"}


def required(exp, arms=()):
    table = {
        PROFILE: TECHNICAL,
        CAL: ("F0a", "F0b", "F0c"),
        ("G-DATOS-OFFLINE", "G-ENCODER-BASE"): ("F1",),
        ("G-DATOS-OFFLINE", "G-DINAMICA-BASE"): ("F2-1", "F2-3"),
        ("G-ARNES", "G-RNG", "G-SUPERVISOR", "G-DATOS-SIM"): ("SIMTRAJ",),
        ("G-SOMBRA", "G-BANCO"): ("SIM-BANK-v2",),
        MECH: ("F3a", "F3a-amp"), MECH + ("G-DINAMICA-BASE",): ("F3a-q",),
        DIRECT: ("F4a", "F4b", "F4c"),
        DIRECT + ("G-DATOS-SIM",): ("F4c-collect",),
        DIRECT + ("G-DATOS-SIM", "G-CONSUMIDOR"): ("F4d-collect",),
        CLOSED: ("F3b", "F3b-amp", "F3b-alt"),
        CLOSED + ("G-CONSUMIDOR",): ("F4d", "F4e"),
        CAL + ("G-RL",): ("F4f-eval",),
        ("G-DOLPHIN", "G-CONGELACION"): ("F5-4",),
        ("G-ARNES", "G-RNG", "G-SUPERVISOR", "G-ESTADISTICA", "G-DATOS-OFFLINE",
         "G-ALUMNOS", "G-DINAMICA-BASE"): ("F5-Y",),
        ("G-VIGIA",): ("Push-T",),
    }
    if exp in ("F5-1", "F5-2", "F5-3", "F5-N2", "F6-1", "F6-2", "F6-C", "F6-R"):
        return CLOSED + (("G-CONSUMIDOR",) if "P" in arms else ())
    for gates, ids in table.items():
        if exp in ids:
            return gates
    raise ValueError(f"unregistered campaign {exp!r}")


def gate_commands(catalog):
    return {line.split("**")[1]: line.split(" | ")[-1].split("`")[1]
            for line in catalog.splitlines() if line.startswith("| **G-")}


def commands():
    pinned = json.loads(Path(__file__).with_name("gate_commands.json").read_text())
    reference = Path(os.environ["DWM_REG"]).resolve().parents[1] / "plan_sota_melee/07_TESTS.md"
    if pinned != gate_commands(reference.read_text(encoding="utf-8")):
        raise ValueError("gate commands differ from 07 §14")
    return pinned


def gate_log():
    return Path(os.environ["DWM_REG"]) / "test_gates.jsonl"


def run(gate):
    command = commands()[gate]
    rev = code_revision()
    if gate in HIST and any(r["gate"] == gate and r["passed"] for r in records(gate_log())):
        raise RuntimeError("historical gate already closed")
    if gate in FARM:
        from dwm.registry.runtime import preflight
        preflight()
    arms = os.environ.get("DWM_ARMS", "")
    if gate.startswith("G-ARNES"):
        arms = "A"
    proc = subprocess.run(["bash", "-euo", "pipefail", "-c", command], cwd=os.environ["DWM"],
                          text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    print(proc.stdout, end="")
    summaries = [line for line in proc.stdout.splitlines()
                 if re.search(r"\b\d+ (passed|failed|skipped|errors?|xfailed|xpassed)\b", line)]
    passed = (proc.returncode == 0 and code_revision() == rev and
              len([s for s in summaries if re.search(r"\b[1-9]\d* passed\b", s)]) >= command.count("-m pytest")
              and not any(re.search(r"\b[1-9]\d* (failed|skipped|errors?|xfailed|xpassed)\b", s) for s in summaries))
    append(gate_log(), dict(gate=gate, fecha_utc=utc(), code_rev=rev, command=command, summary=summaries,
                            DWM_ARMS=arms, exit_code=proc.returncode, passed=passed))
    if not passed:
        raise SystemExit(proc.returncode or 1)
    print(gate, "PASS", rev)


def check(exp):
    path = Path(os.environ["DWM_EXP"]) / exp / "contract.json"
    contract = json.loads(path.read_text()) if path.exists() else {}
    if contract and contract["exp_id"] != exp:
        raise ValueError("wrong campaign in contract")
    arms = set(contract.get("arms", []))
    if exp.startswith(("F5-", "F6-")) and (Path(os.environ["DWM_EXP"]) / "F4d/CLOSED.json").is_file():
        arms.add("P")
    rev, rows, expected = code_revision(), records(gate_log()), commands()
    if os.environ.get("DWM_CLOUD_WORKER"):
        from dwm.cloud.runtime import SCOPE, worker
        doc = worker()
        if (exp not in SCOPE or rev != doc["worker_rev"]
                or not contract or contract["code_rev"] != doc["source"]["code_rev"]
                or any(c.get("worker_rev") != rev or c.get("inventory_sha256") != os.environ["DWM_RUNTIME_SHA"]
                       for c in contract["cells"].values())):
            raise ValueError("campaign and worker disagree on the tested source")
        rev = doc["source"]["code_rev"]
    missing = []
    for gate in required(exp, arms):
        candidates = [r for r in rows if r["gate"] == gate and
                      (gate in HIST or r["code_rev"] == rev) and r["command"] == expected[gate]]
        if not candidates or not candidates[-1]["passed"]:
            missing.append(gate)
        elif gate in {"G-DINAMICA", "G-ALUMNOS", "G-CONSUMIDOR"} and arms:
            if not set(contract.get("gated_arms", arms)) <= set(candidates[-1]["DWM_ARMS"].split(",")):
                missing.append(gate + " (arms)")
    if missing:
        raise RuntimeError("missing current gates " + ", ".join(missing))
    print(exp, "gates verified", rev)


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("run").add_argument("gate")
    sub.add_parser("check").add_argument("--exp", required=True)
    args = parser.parse_args()
    if args.action == "run":
        run(args.gate)
    else:
        check(args.exp)


if __name__ == "__main__":
    main()
