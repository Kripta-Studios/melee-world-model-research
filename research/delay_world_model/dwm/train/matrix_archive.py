"""Read-only proof of the F1 source in use at the instant a worker was launched."""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import sys

from dwm.registry.records import records, sha, file_sha, tree


def approved(g: Path, revision: str) -> dict:
    if g != (Path.home() / "melee-farm") or g.resolve() != g or not re.fullmatch("[0-9a-f]{64}", revision):
        raise ValueError("unapproved archive location or revision")
    source = g / "w/research/delay_world_model"
    reg = source / "registry"
    exp = source / "experiments/F1"
    path = exp / "budget.json"
    document = json.loads(path.read_bytes())
    digest = file_sha(path)
    if (path.is_symlink() or digest != sha(document) or document["code_rev"] != revision or
            digest != (exp / "budget.json.sha256").read_text().strip()):
        raise ValueError("unsealed budget or different revision")
    rows = [r for r in records(reg / "runpod_costs.jsonl") if r["event"] == "reserved" and
            r["transfer"]["stage"] == "T-F1-04" and r["transfer"].get("budget_sha256") == digest]
    if not rows:
        raise ValueError("no original launch")
    launch = rows[0]["transfer"]
    gates = [r for r in records(reg / "test_gates.jsonl") if
             r["gate"] == "G-ENCODER-BASE" and r["code_rev"] == revision]
    if (launch["source_revision"] != revision or not gates or not gates[-1]["passed"] or
            not any(r["passed"] and sha(r) == launch["gate"] for r in gates)):
        raise ValueError("unauthorized revision")
    return launch


def check_directory(path: Path, revision: str, *, historical: bool):
    if path.resolve(strict=True) != path:
        raise ValueError("unapproved source link")
    roots = {"DWM": path / "dwm-code", "MD": path / "melee-llm-dwm"}
    if any(p.is_symlink() or not p.is_dir() for p in roots.values()):
        raise ValueError("incomplete source archive")
    if historical:
        if set(path.iterdir()) != set(roots.values()):
            raise ValueError("unexpected archive contents")
        for p in [path, *path.rglob("*")]:
            if (p.is_symlink() or p.stat().st_mode & 0o222 or not (p.is_file() or p.is_dir()) or
                    (p.parent in roots.values() and p.name in ("registry","experiments","data","vendor")) or
                    p.name in (".git",".venv","__pycache__",".pytest_cache",".env")):
                raise ValueError("archive must be immutable and contain only code")
    if sha({key: tree(p) for key,p in roots.items()}) != revision:
        raise ValueError("code revision changed")
    return roots["DWM"]


def archived(revision, *, g=None):
    """No entry point is ever executed from the historical tree."""
    if g is None:
        g = Path(os.environ["G"])
    approved(g, revision)
    return check_directory(g / "dwm-archives" / revision, revision, historical=True)


if __name__ == "__main__":
    g,rev = Path(sys.argv[1]),sys.argv[2]
    deployed = approved(g,rev)
    check_directory(g,rev,historical=False)
    if len(sys.argv) > 3:
        destination = Path(sys.argv[3])
        if destination.parent != g / "dwm-archives" or not (
                destination.name == rev or re.fullmatch(r"\.staging\.[A-Za-z0-9]{8}", destination.name)):
            raise ValueError("invalid archive path")
        check_directory(destination,rev,historical=True)
    print("verified source",rev,"worker",deployed["worker_sha256"])
