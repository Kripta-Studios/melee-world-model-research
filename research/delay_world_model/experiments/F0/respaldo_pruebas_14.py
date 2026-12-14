"""Preserve journalled F0 test output on W, byte for byte.

--publish is local to the isolated WSL tree. --verify SHA256 also works on
Windows without WSL. This is a copy of command output, not a gate certificate.
An attempt with nonzero exit, or a log with no command, never gains credit.
"""
import argparse
import json
from pathlib import Path
import re

from auditar_reanudacion_14 import (ANCHOR, AUXILIARY, HERE, check, digest, encode,
                                    log_binding, path_in, verified)

SCHEMA = "dwm/F0/technical-log-copy/1"
JOURNAL = re.compile(r"perfil_[A-Za-z0-9_-]+_[a-f0-9]{16}\.json")
SHA = re.compile("[a-f0-9]{64}")
PRIVATE = re.compile(rb"(?i)(?:rpa_[a-z0-9]{10}|(?:bearer|basic) [a-z0-9+/_-]{10,}|"
                     rb"(?:api_key|password)\s*=\s*[^\s]{4,}|-----BEGIN .*PRIVATE KEY)")
TECH = Path("/home/alvaro/melee-farm/dwm-data/technical")


def read_json(raw):
    obj = json.loads(raw)
    check(isinstance(obj, dict) and encode(obj) == raw, "non-canonical JSON")
    return obj


def source():
    check(Path.home() / "melee-farm/dwm-data/technical" == TECH and
          TECH.resolve(strict=True) == TECH, "requires local WSL source")
    return TECH


def safe_output(raw):
    check(not PRIVATE.search(raw), "sensitive output excluded")
    text = raw.decode("utf-8")
    check(text.encode("utf-8") == raw, "loss of original bytes")
    return text


def collect(journals, auxiliary):
    bindings, names = {}, set()

    def bind(row, code):
        name = log_binding(None, row)
        check(name.casefold() not in names and type(row["nbytes"]) is int and
              row["nbytes"] >= 0 and SHA.fullmatch(row["digest"]), "duplicate or invalid log")
        names.add(name.casefold())
        bindings[name] = (row["digest"], row["nbytes"], code)

    for name, pin in sorted(journals.items()):
        check(JOURNAL.fullmatch(name) and SHA.fullmatch(pin) and name.endswith(pin[:16] + ".json"),
              "journal name or checksum")
        doc = read_json(verified(HERE, name, pin))
        check(doc["schema"] == "dwm/F0/journal/1" and doc["scope"] == "T-F0-12",
              "foreign journal")
        for attempt in doc["attempts"]:
            check(type(attempt["exit"]) is int and attempt["command"] and attempt["id"],
                  "missing command status")
            bind(attempt, attempt["exit"])
    for row in auxiliary["records"]:
        check(row["evidence_of_pass"] is False and row["exit_code"] is None, "credited orphan")
        bind(row, None)
    return bindings


def bindings(pins):
    anchor = read_json(verified(HERE, "continuidad_" + ANCHOR[:16] + ".json", ANCHOR))
    check(anchor["journals"].items() <= pins.items(), "incomplete continuity baseline")
    auxiliary = read_json(verified(HERE, AUXILIARY, anchor["fixed"]["experiments/F0/" + AUXILIARY]))
    return collect(pins, auxiliary)


def check_outputs(outputs, expected, local):
    check(set(outputs) == set(expected), "extra or missing log")
    nbytes = 0
    exits = []
    for name, (pin, size, code) in expected.items():
        raw = outputs[name].encode("utf-8")
        check(len(raw) == size and digest(raw) == pin, "technical output changed")
        safe_output(raw)
        if local is not None:
            check(verified(local, name, pin) == raw, "source changed")
        exits.append(code)
        nbytes += size
    return dict(logs=len(outputs), bytes=nbytes, exit_zero=exits.count(0),
                other_exit=sum(e not in (0, None) for e in exits),
                uncredited=exits.count(None), compared_to_wsl=local is not None)


def filename(pin):
    check(SHA.fullmatch(pin), "expected a full SHA-256")
    return "respaldo_pruebas_" + pin[:16] + ".json"


def verify(pin, local=None):
    doc = read_json(verified(HERE, filename(pin), pin))
    check(set(doc) == {"schema", "anchor", "journals", "outputs", "regenerable"} and
          doc["schema"] == SCHEMA and doc["anchor"] == ANCHOR and
          doc["regenerable"] is False, "archive identity")
    stats = check_outputs(doc["outputs"], bindings(doc["journals"]), local)
    return dict(journals=len(doc["journals"]), sha256=pin, **stats)


def publish():
    from dwm.registry.records import publication

    local = source()
    pins = {}
    for file in sorted(HERE.glob("perfil_*.json")):
        if not JOURNAL.fullmatch(file.name):
            continue
        raw = path_in(HERE, file.name).read_bytes()
        if json.loads(raw).get("schema") == "dwm/F0/journal/1":
            pins[file.name] = digest(raw)
    refs = bindings(pins)
    outputs = {name: safe_output(verified(local, name, row[0])) for name, row in refs.items()}
    check_outputs(outputs, refs, local)
    payload = encode(dict(schema=SCHEMA, anchor=ANCHOR, journals=pins,
                          outputs=outputs, regenerable=False))
    pin = digest(payload)
    dest = HERE / filename(pin)
    if not dest.exists():
        publication(dest, payload)
    return verify(pin, local)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--publish", action="store_true")
    mode.add_argument("--verify", metavar="SHA256")
    parser.add_argument("--local-logs", action="store_true")
    args = parser.parse_args()
    stats = publish() if args.publish else verify(args.verify, source() if args.local_logs else None)
    print(encode(stats).decode("utf-8"))
