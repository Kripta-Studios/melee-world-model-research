"""Build the standalone T-F1-06 replay viewer from both audited TSVs."""

import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re

from dwm.eval.probes import publish_once
from dwm.registry.records import file_sha


STEPS = ("0", "500", "1000", "2000", "4000", "final")
KEYS = ("name", "step", "representation", "head", "role")
DOMAINS = (STEPS, ("h_pre", "z_post"), ("linear", "mlp"), ("own", "opponent"))
FUTURES = ("1", "2", "4", "6", "12")


def pack(first, second):
    data = {}
    seen = set()
    for i, contents in enumerate((first, second)):
        records = csv.DictReader(io.StringIO(contents), delimiter="\t")
        names = KEYS + (("method", "horizon") if i else ())
        if tuple(records.fieldnames[:len(names)]) != names:
            raise ValueError("unexpected audit table")
        for record in records:
            name, *axes = [record.pop(k) for k in KEYS]
            if (not re.fullmatch(r"[a-z][a-z0-9_]+", name) or
                    not all(a in values for a, values in zip(axes, DOMAINS))):
                raise ValueError("unexpected model or axis")
            k = "/".join([name, *axes])
            slot = "now"
            if i:
                mode = record.pop("method")
                h = record.pop("horizon")
                if mode not in ("ridge", "native") or h not in FUTURES or k not in data:
                    raise ValueError("unmatched forecast")
                slot = mode + h
            if (k, slot) in seen:
                raise ValueError("duplicate observation")
            seen.add((k, slot))
            values = {}
            for field, cell in record.items():
                if not re.fullmatch(r"[a-z][a-z0-9_]+", field):
                    raise ValueError("unexpected column")
                values[field] = number = float(cell) if cell != "" else None
                if number is not None and not math.isfinite(number):
                    raise ValueError("nonfinite metric")
            data.setdefault(k, {})[slot] = values
    return data


def render(data, digest):
    if not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise ValueError("invalid digest")
    blob = json.dumps(data, sort_keys=True, ensure_ascii=True, allow_nan=False, separators=(",", ":"))
    return (Path(__file__).with_name("gym_view.html").read_text(encoding="utf-8")
            .replace("@@SHA@@", digest).replace("@@DATA@@", blob.replace("<", r"\u003c")))


def build(exp):
    sources = [exp/f"GIMNASIO{tag}.tsv" for tag in ("", "_FUTUROS")]
    data = pack(*(p.read_text(encoding="utf-8") for p in sources))
    if (len(data) != 784 or sum(map(len, data.values())) != 784+4232
            or len({k.split("/")[0] for k in data}) != 18
            or any(not all("ridge"+h in v for h in FUTURES) for v in data.values())):
        raise ValueError("incomplete replay coverage")
    body = render(data, file_sha(exp/"gym.json")).encode("utf-8")
    publish_once(exp/"GIMNASIO.html", body)
    print("viewer", hashlib.sha256(body).hexdigest(), len(body), "bytes")


if __name__ == "__main__":
    build(Path(os.environ["DWM_EXP"])/"F1")
