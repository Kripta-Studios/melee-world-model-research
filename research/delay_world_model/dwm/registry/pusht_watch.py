"""Read bounded Push-T report trees. Only the local JSONL log is writable.

An assessment is bound to the exact digest read by the council. A changed
report cannot silently inherit a verdict from an older revision.
"""
import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import stat

from dwm.registry.records import append, records, utc
from dwm.registry.access import registry

J4 = "jepa_pura/ronda4"
JC = "continuacion_12dic"
ROOTS = (J4, JC)
CUTOFF = datetime.fromisoformat("2026-12-13T00:43:00+00:00").timestamp()
ALWAYS = {f"{J4}/{p}" for p in ("PUBLICAS.md", "COMPRESION.md", "tercera/decision.json",
                                 "RAMAS.md", "TRADUCCION.md")}
ALWAYS |= {f"{JC}/{p}" for p in (
    "ARMONICOS.md", "PARTICION.md", "TONOS.md", "GEOMETRIA_CONTACTO.md", "capacidad/desarrollo/decision.json",
    "particion_larga/desarrollo/decision.json", "intercambio_actor/decision.json", "actor/desarrollo/decision.json",
    "actor/desarrollo/fase/decision.json", "actor/RESULTADOS.md", "actor/CRUCE.md", "elites/desarrollo/decision.json",
    "publico_50/RESULTADOS.md", "BITACORA.md", "README.md")}
PANELS = {f"{JC}/{p}/decision.json" for p in ("panel_fase", "panel_actor")}


def bounded(directory, depth):
    if depth <= 0:
        return
    with os.scandir(directory) as entries:
        for entry in entries:
            if entry.is_symlink() or entry.name.startswith("."):
                continue
            if entry.is_dir(follow_symlinks=False):
                yield from bounded(Path(entry.path), depth - 1)
            elif entry.is_file(follow_symlinks=False):
                name = entry.name
                if name.endswith(".md") or (name.startswith("decision") and name.endswith(".json")) or name == "seleccion.json":
                    yield Path(entry.path)


def snapshot(root, maxdepth=5):
    root = Path(root).resolve(strict=True)
    if maxdepth != 5:
        raise ValueError("the R3 watcher requires depth 5")
    result = {}
    for folder in ROOTS:
        base = root / folder
        if base.resolve(strict=True) != base:
            raise ValueError("nested symlink in research root")
        for path in bounded(base, maxdepth):
            if path.resolve(strict=True) != path:
                raise ValueError("report escaped its original location")
            name = path.relative_to(root).as_posix()
            with path.open("rb") as src:
                first = os.fstat(src.fileno())
                if not stat.S_ISREG(first.st_mode):
                    raise ValueError("unexpected report type")
                data = src.read()
                last = os.fstat(src.fileno())
            if first.st_mtime_ns != last.st_mtime_ns or len(data) != first.st_size or path.stat().st_ino != first.st_ino:
                raise RuntimeError(f"report changed during read {name}")
            result[name] = dict(mtime_ns=first.st_mtime_ns, size=len(data),
                                sha256=hashlib.sha256(data).hexdigest())
    return dict(sorted(result.items()))


def changed(current, previous):
    if previous is None:
        return [name for name, info in current.items() if info["mtime_ns"] > CUTOFF * 1e9 or name in PANELS]
    return [name for name, info in current.items()
            if info["sha256"] != previous.get(name, {}).get("sha256")]


def watch(root, out, *, maxdepth=5, reviews=None, preview=False, insist=True):
    root = Path(root).resolve(strict=True)
    destination = registry() / "pusht_watch.jsonl"
    out = Path(out)
    if (out != destination or out.is_symlink() or out.resolve().is_relative_to(root)
            or (out.exists() and out.stat().st_nlink != 1)):
        raise ValueError("the only output is the local watcher log")
    previous = records(out) if out.exists() else []
    prior = previous[-1]["snapshot"] if previous else None
    stamp = utc()
    current = snapshot(root, maxdepth)
    missing = ALWAYS - current.keys()
    if insist and missing:
        raise RuntimeError(f"required reports missing {sorted(missing)}")
    modified = changed(current, prior)
    removed = sorted(set(prior or {}) - set(current))
    if removed:
        raise ValueError(f"review removed reports {removed}")
    if preview:
        return {key: current[key] for key in modified}
    if reviews is None:
        notes = registry() / "pusht_reviews.json"
        reviews = json.loads(notes.read_text()) if notes.is_file() else {}
    pending = []
    rows = []
    for path in modified:
        digest = current[path]["sha256"]
        assessment = reviews.get(path, {})
        if assessment.get("sha256") != digest:
            pending.append((path, digest))
            continue
        for verdict in assessment["verdicts"]:
            if (verdict.get("status") not in {"cerrado", "pendiente", "parcial"}
                    or not all(verdict.get(k) for k in ("research", "verdict", "melee_affected", "action"))
                    or "stop" not in verdict):
                raise ValueError(f"incomplete review {path}")
            rows.append({**verdict, "utc": stamp, "file": path, "sha256": digest})
    if pending:
        raise RuntimeError("unreviewed digests " + json.dumps(pending, ensure_ascii=False))
    if not rows:
        rows.append(dict(utc=stamp, status="sin_cambios", last_read_utc=stamp))
    rows[-1].update(snapshot=current, checked_panels={name: name in current for name in sorted(PANELS)},
                    reviewed_files=modified)
    for row in rows:
        append(out, row)
    return [{k:v for k,v in row.items() if k not in ("snapshot","reviewed_files")} for row in rows]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--maxdepth", type=int, default=5)
    parser.add_argument("--preview", action="store_true")
    args = parser.parse_args()
    print(json.dumps(watch(args.root, args.out, maxdepth=args.maxdepth, preview=args.preview),
                     ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
