"""Fail-closed provisional F1 report gate. Never load a replay or deserialize weights."""
import re

from dwm.farm.integrity import strict_json
from dwm.registry import access
from dwm.registry.records import records, file_sha, sha
from dwm.registry.report import scan_held

REQUIRED = ("variants", "hashes", "probes", "perm_obs", "gym:replays")
PENDING = ("gym:simtraj", "gym:bank")
TASKS = tuple(f"T-F1-0{i}" for i in range(2, 7)) + ("T-F0-15b",)
COHORTS = {"rpar_train": "train", "train": "train", "rpar_val_a": "val_a",
           "val_a": "val_a", "V_a": "val_a", "train_yoshi": "train", "val_a_yoshi": "val_a"}


def sections(text):
    body = text.casefold()
    titles = list(re.finditer(r"^##[ \t]+(.+)$", body, re.M))
    for name in (*REQUIRED, "qué no se pudo verificar"):
        matches = [i for i, t in enumerate(titles) if t[1].split("·")[0].strip() == name]
        if len(matches) != 1:
            raise ValueError(f"expected exactly one F1 section {name}")
        i, = matches
        stop = titles[i+1].start() if i+1 < len(titles) else len(body)
        if not body[titles[i].end():stop].strip():
            raise ValueError(f"empty F1 section {name}")
    for item in PENDING:
        if not re.search(rf"(?m)^[ \t*-]*{item}\s+pendiente\b", body.replace(chr(96), "")):
            raise ValueError(f"missing pending item {item}")
    for token in ("diagnóstico", "sin selección", "t-f2-09a", "m-perm sintético", "compatible",
                  "manifest.json", "runs.json", "probes.json", "perm_obs.json", "gym.json"):
        if token not in body:
            raise ValueError("missing diagnostic disclosure " + token)


def access_audit():
    from dwm.data.leak import partition

    access.check_phase("F1", check_contract=False)
    for task in TASKS:
        if not access.done(task):
            raise ValueError("incomplete F1 dependency " + task)
    seen = set()
    for row in records(access.access_log()):
        phase = str(row.get("phase", ""))
        if row.get("event") != "read" or not phase.startswith(("F1", "T-F1-")):
            continue
        key = row["resource"]
        if key not in access.PUBLIC | {"e0_allowed", "F1"}:
            raise access.AccessDenied("F1 development only", key)
        scan_held(row, before_stop_b=True)
        digest = row.get("game_sha")
        if digest is not None:
            split = partition(digest)
            if split not in {"train", "val_a"} or COHORTS.get(key, split) != split:
                raise access.AccessDenied("F1 game partition", key)
        access.require(key, phase="F1", game_sha=digest, record=False)
        seen.add(key)
    if not {"train", "rpar_train", "rpar_val_a", "val_a"} <= seen:
        raise ValueError("incomplete F1 development access trail")


def audit_files(root):
    """Check all JSON evidence, including supplemental files and effective recipes."""
    # G/w is the configured WSL mount alias. Resolve its trusted parent once.
    # Never accept a link for F1 itself, a subdirectory or any individual file.
    root = root.parent.resolve(strict=True)/root.name
    if root.is_symlink() or not root.is_dir():
        raise ValueError("foreign F1 artifact")
    evidence = {}
    for path in root.rglob("*"):
        if path.is_symlink() or path.resolve(strict=True) != path.absolute():
            raise ValueError("foreign F1 artifact")
        if not path.is_file() or path == root/"manifest.json":
            continue
        if path.suffix == ".json" or path.name in {"REPORT.md", "AMENDMENTS.md"} or path.suffix == ".npz":
            rel = path.relative_to(root).as_posix()
            evidence[rel] = file_sha(path)
            if path.suffix == ".json":
                scan_held(strict_json(path.read_bytes()), path=(rel,), before_stop_b=True)
    return evidence


def assemble(root):
    from dwm.registry import report_f1_evidence as evidence
    access_audit()
    hashes = audit_files(root)
    sections((root/"REPORT.md").read_text(encoding="utf-8"))
    variants, weights = evidence.verify(root)
    if any(file_sha(root/name) != digest for name, digest in hashes.items()):
        raise ValueError("F1 evidence changed during verification")
    return dict(schema="dwm-f1-report/1", phase="F1", status="provisional", selection=None,
                selection_task="T-F2-09a", dependencies=list(TASKS), required=list(REQUIRED),
                pending=list(PENDING), variants=variants, weights=weights, hashes=hashes)


def verify(root, required, pending, *, write_manifest=False):
    from dwm.train import matrix_source, pilot
    # F1 always performs the full no-held check, including after any later opening.
    for supplied, expected in ((required, REQUIRED), (pending, PENDING)):
        if supplied and sorted(supplied) != sorted(expected):
            raise ValueError("unexpected F1 report scope")
    payload = assemble(root)
    path = root/"manifest.json"
    if write_manifest:
        pilot.sealed(path, payload)
    if matrix_source.sealed(path) != payload:
        raise ValueError("F1 manifest does not describe the current evidence")
    return sha(payload)
