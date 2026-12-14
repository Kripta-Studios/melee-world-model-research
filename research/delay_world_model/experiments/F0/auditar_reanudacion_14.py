"""Recheck the 14 Dec WSL1 handoff on Windows or Linux, without starting WSL.

Use --local-logs from Ubuntu to include the original technical logs.
This is a read-only integrity check. The gate auditor remains authoritative.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ANCHOR = "f6bca8aada68886fa6a2b96b98cd269236e42ea516fc416012887aa05eb27334"
PROFILE = ("G-ARNES", "G-ORACULOS", "G-SOMBRA", "G-RNG", "G-SUPERVISOR", "G-ESTADISTICA")
AUXILIARY = "resguardos_tecnicos_033cc461488aba45.json"


def check(ok, label):
    if not ok:
        raise ValueError(label)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def encode(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False,
                      separators=(",", ":")).encode("utf-8")


def path_in(root, name):
    parts = name.split("/")
    check(all(part not in ("", ".", "..") and "\\" not in part and ":" not in part
              for part in parts), "invalid relative path")
    target = root.joinpath(*parts)
    check(target.resolve(strict=True) == target and target.is_file(), "not a regular local file")
    return target


def verified(root, name, expected):
    target = path_in(root, name)
    raw = target.read_bytes()
    check(digest(raw) == expected, "changed file " + name)
    return raw


def log_records(raw, pin):
    size = pin["bytes"]
    prefix = raw[:size]
    check(len(prefix) == size and digest(prefix) == pin["sha"], "log prefix mismatch")
    check(prefix.endswith(b"\n") and prefix.count(b"\n") == pin["rows"], "bad prefix line count")
    check(raw.endswith(b"\n"), "incomplete append")
    rows = []
    for line in raw.split(b"\n")[:-1]:
        obj = json.loads(line)
        check(isinstance(obj, dict) and encode(obj) == line, "non-canonical record")
        rows.append(obj)
    return rows


def progress(graph, rows):
    deps = {}
    for entry in graph:
        key = entry["id"]
        need = set(entry["depends_on"])
        check(key not in deps and need <= deps.keys(), "malformed graph")
        deps[key] = need
    done = set()
    for entry in rows:
        key = entry["task"]
        check(key in deps, "unknown task")
        if entry["estado"] == "DONE":
            check(deps[key] <= done, "approval before dependency " + key)
            done.add(key)
    ready = [key for key, need in deps.items() if key not in done and need <= done]
    return {"total": len(deps), "done": len(done), "dependencies_satisfied": ready}


def gate_records(rows, rev, commands):
    local = {}
    for row in rows:
        if row["code_rev"] != rev or "identity" in row:
            continue
        name = row["gate"]
        if name in PROFILE:
            check(row["command"] == commands[name], "gate command mismatch")
            local[name] = "pass_recorded" if (
                row["passed"] is True and row["exit_code"] == 0
            ) else "failed"
    return {key: local.get(key, "absent") for key in PROFILE}


def log_binding(root, attempt):
    name = attempt["log"]
    check(re.fullmatch(r"test-F0-12-[A-Za-z0-9_.-]+\.[A-Za-z0-9]{8}", name), "technical log name")
    if root is not None:
        raw = verified(root, name, attempt["digest"])
        check(len(raw) == attempt["nbytes"], "technical log size")
    return name


def audit(local_logs=False):
    data = json.loads(verified(HERE, "continuidad_" + ANCHOR[:16] + ".json", ANCHOR))
    check(data["schema"] == "dwm/F0/wsl1-continuity/1", "unknown snapshot")
    static = {}
    for rel, expected in data["fixed"].items():
        base = ROOT.parent if rel.startswith("plan_sota_melee/") else ROOT
        static[rel] = verified(base, rel, expected)
    ledgers = {}
    for name, anchor in data["ledgers"].items():
        raw = path_in(ROOT, "registry/" + name + ".jsonl").read_bytes()
        ledgers[name] = log_records(raw, anchor)
    tasks = progress(json.loads(static["registry/tasks.json"]), ledgers["task_log"])
    gates = gate_records(ledgers["test_gates"], data["revision"],
                         json.loads(static["dwm/registry/gate_commands.json"]))
    f1 = json.loads(static["experiments/F1/manifest.json"])
    check(f1["selection"] is None and f1["status"] == "provisional", "F1 authority")
    for rel, expected in f1["hashes"].items():
        verified(ROOT / "experiments" / "F1", rel, expected)
    tech = Path.home() / "melee-farm" / "dwm-data" / "technical" if local_logs else None
    if local_logs:
        check(tech == Path("/home/alvaro/melee-farm/dwm-data/technical")
              and tech.resolve(strict=True) == tech, "expected the isolated WSL tree")
    logs = set()
    successful = 0
    for name, expected in data["journals"].items():
        journal = json.loads(verified(HERE, name, expected))
        check(journal["schema"] == "dwm/F0/journal/1" and journal["scope"] == "T-F0-12",
              "wrong journal")
        for attempt in journal["attempts"]:
            log = log_binding(tech, attempt)
            check(log not in logs and type(attempt["exit"]) is int and attempt["command"],
                  "missing or duplicated log binding")
            logs.add(log)
            successful += int(attempt["exit"] == 0)
    aux = json.loads(static["experiments/F0/" + AUXILIARY])
    extras = set()
    for attempt in aux["records"]:
        log = log_binding(tech, attempt)
        check(log not in logs | extras and attempt["evidence_of_pass"] is False
              and attempt["exit_code"] is None, "orphan treated as proof")
        extras.add(log)
    check((tasks["total"], len(f1["hashes"]), len(logs), successful, len(extras))
          == (67, 38, 117, 93, 3), "incomplete baseline")
    return dict(schema="dwm/F0/continuity-check/1", anchor=ANCHOR,
                snapshot_utc=data["snapshot_utc"], revision_for_gate_lookup=data["revision"],
                tasks=tasks, ledgers={name: len(rows) for name, rows in ledgers.items()},
                last_local_records_without_gate_certification=gates,
                f1_files=len(f1["hashes"]), frozen_journals=len(data["journals"]),
                logged_commands=len(logs), command_exit_zero=successful,
                other_exit=len(logs)-successful, uncredited_orphans=len(extras),
                wsl_logs_checked=len(logs | extras) if local_logs else 0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-logs", action="store_true")
    print(encode(audit(parser.parse_args().local_logs)).decode("utf-8"))
