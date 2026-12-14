"""Bind a transport projection to the two original source trees and the actual simulator."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import platform
import re

from dwm.registry.records import canonical, code_revision, file_sha, sha, tree

ROOT = Path("/workspace/session")
IMAGE = "3e874356857adfa3e8faa3fd913b65bd127f77a0fe2e489513e7775e1c1e16b1"
SOURCE = "b48b816746c0b189482ec7df7b37b6aae6a3faa07eb639e10fa2a1241b06d481"
BINARY = "86b945eb443334c85c3ef06a0f5463d7822ef5a50953f1c699b7ef9c295b4a3d"
SIM = "090e54b048b7d51e82f9f6b551046c2ca8b130c7"
DATA = "9b4d68f3606ff85d5f2efc1c896f0c49066b11019795367a9128d35999511d1c"
ADAPTER = "c30a15bb35aab12dc190e0cd52c1fd61340154b45b96041c26a3e8bcadc92d6d"
BASE = "dafec712215472b0659fe9a272ad0e77235a41d4ba68e6148b70afe5384a3f0b"
TRACE = "7b285146a1947a8e1b99d85d19609821db13f36bb116180dbfaa53e3402e003b"
LIB = "build/melee_core/python-release/libmelee_core.so"
SCOPE = ("F0-smoke", "F0-profile", "F0a", "F0b", "F0c")
GATES = ("G-ARNES", "G-RNG", "G-ORACULOS")
CHECKS = ("contract.json", "contract.sha256", "PREREG.md", "prereg.json", "PREREG.sha256")
MODEL_HASH = {"Arena": "e28a6101de0b1aa824bb687f419085e67e1d14f9830a506a2bcd8781a548cb2a",
              "Base": "0a47c84d123a58e6de14315e542276268d84558a126e0045ab84ab3014373d95"}


def projected(files):
    roots = {"DWM": "farm/dwm-code/", "MD": "farm/melee-llm-dwm/"}
    projected_trees = {}
    for key, prefix in roots.items():
        subset = {name[len(prefix):]: meta["sha256"] for name, meta in files.items() if name.startswith(prefix)}
        if not subset:
            raise ValueError("missing worker package")
        projected_trees[key] = subset
    return sha(projected_trees)


def _hex(value):
    return type(value) is str and bool(re.fullmatch("[a-f0-9]{64}", value))


def environment():
    return f"{platform.system()} {platform.machine()} Python {platform.python_version()}"


def validate_source(source):
    if (set(source) != {"code_rev", "sim_rev", "data_sha", "adapter_rev", "sim_binary_sha", "env"}
            or source["sim_rev"] != SIM or source["sim_binary_sha"] != SOURCE
            or source["data_sha"] != DATA or source["adapter_rev"] != ADAPTER
            or not _hex(source["code_rev"]) or not re.fullmatch(r"Linux x86_64 Python 3\.12\.\d+", source["env"])):
        raise ValueError("source revision differs from F0 inventory")


def validate_inventory(doc):
    if (set(doc) != {"schema", "source", "image_sha256", "worker_rev", "files"}
            or doc["schema"] != "dwm/cloud-runtime/1" or doc["image_sha256"] != IMAGE
            or doc["worker_rev"] != projected(doc["files"])):
        raise ValueError("wrong runtime identity")
    validate_source(doc["source"])
    for name, meta in doc["files"].items():
        if (not name or name.startswith("/") or not re.fullmatch(r"[a-zA-Z0-9_+.@,=/\-]+", name)
                or any(c in {"", ".", ".."} for c in name.split("/"))
                or set(meta) != {"size", "sha256"} or type(meta["size"]) is not int
                or meta["size"] < 0 or not _hex(meta["sha256"])):
            raise ValueError("invalid inventory record")
    if doc["files"]["farm/melee-brute/" + LIB]["sha256"] != BINARY:
        raise ValueError("wrong transport binary")
    return doc


def read_inventory(path, digest):
    if not _hex(digest) or path.resolve(strict=True) != path:
        raise ValueError("invalid inventory path")
    raw = path.read_bytes()
    doc = json.loads(raw)
    if raw != canonical(doc) or hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("inventory differs from authenticated request")
    return validate_inventory(doc)


def verify_files(root, doc):
    for name, meta in doc["files"].items():
        p = root / name
        if (p.resolve(strict=True) != p or not p.is_file() or p.stat().st_size != meta["size"]
                or file_sha(p) != meta["sha256"]):
            raise ValueError("mismatch in " + name)
    check_execution(doc)


def check_execution(doc):
    g = Path(os.environ["G"])
    if (code_revision() != doc["worker_rev"] or sha(tree(g / "melee-llm-base")) != BASE
            or file_sha(g / "melee-brute" / LIB) != BINARY):
        raise ValueError("executed code, historical tree or binary differs")


def worker():
    if (os.environ.get("DWM_CLOUD_WORKER") != "session"
            or Path(os.environ["G"]) != ROOT / "farm" or ROOT.resolve(strict=True) != ROOT
            or Path(__file__).resolve() != ROOT / "farm/dwm-code/dwm/cloud/runtime.py"
            or os.environ.get("DWM_CLOUD_QUEUE") or os.environ.get("DWM_CLOUD_CONTEXT")):
        raise ValueError("invalid physical worker context")
    doc = read_inventory(ROOT / "inventory.json", os.environ["DWM_RUNTIME_SHA"])
    check_execution(doc)
    return doc


def physical(doc, env):
    validate_inventory(doc)
    if not re.fullmatch(r"Linux x86_64 Python 3\.12\.\d+", env):
        raise ValueError("unexpected worker platform")
    return dict(doc["source"], sim_binary_sha=BINARY, sim_binary_source_sha=SOURCE, worker_rev=doc["worker_rev"],
                inventory_sha256=sha(doc), image_sha256=IMAGE, execution_site="RunPod-RTX4090", env=env)


def local_revisions(source):
    """Controller has all source files. A projection cannot stand in for a current local revision."""
    from dwm.registry import access
    access.need("STOP-3", "technical worker")
    path = Path(os.environ["DWM_CLOUD_CONTEXT"])
    base = Path(os.environ["G"]) / "dwm-data/technical"
    if (path.resolve(strict=True) != path or base not in path.parents or path.name != "placement.json"
            or os.environ.get("DWM_CLOUD_WORKER")):
        raise ValueError("unapproved placement path")
    raw = path.read_bytes()
    placement = json.loads(raw)
    if (raw != canonical(placement) or sha(placement) != os.environ["DWM_PLACEMENT_SHA"]
            or set(placement) != {"env", "inventory_sha256", "trace_sha256"}
            or placement["trace_sha256"] != TRACE):
        raise ValueError("changed placement")
    doc = read_inventory(path.parent / "inventory.json", placement["inventory_sha256"])
    if source != doc["source"]:
        raise ValueError("controller source changed since upload")
    return physical(doc, placement["env"])


def worker_revisions(actual):
    doc = worker()
    result = physical(doc, environment())
    if (actual["code_rev"] != result["worker_rev"] or
            any(actual[k] != result[k] for k in ("sim_rev", "adapter_rev", "sim_binary_sha", "data_sha", "env"))):
        raise ValueError("worker simulator, data or adapter changed")
    return result


def verify_trace():
    from dwm.fixtures import simulation, load_fixture, traj_hash
    library = Path(os.environ["MELEE_SIM"]) / LIB
    if library != Path(os.environ["MSL_CORE_LIBRARY"]) or file_sha(library) != BINARY:
        raise ValueError("wrong native library")
    baseline = load_fixture("trace_v1")
    actual = simulation()
    mapped = {line.split()[-1] for line in Path("/proc/self/maps").read_text().splitlines()
              if "libmelee_core.so" in line}
    if mapped != {str(library)} or file_sha(library) != BINARY:
        raise RuntimeError("actual simulator mapping differs")
    if set(actual) != set(baseline) or traj_hash(actual) != TRACE or traj_hash(baseline) != TRACE:
        raise ValueError("unexpected FX-TRACE")
    for key, value in actual.items():
        target = baseline[key]
        if (value.dtype != target.dtype or value.shape != target.shape or value.tobytes() != target.tobytes()):
            raise ValueError("mismatch in FX-TRACE field " + key)
    return TRACE
