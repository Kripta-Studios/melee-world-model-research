"""Assemble the explicit F0 projection offline, with a reproducible manifest and no provider calls."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tarfile

from dwm.cloud import deps, endpoint, runtime as rt
from dwm.data.leak import authority
from dwm.farm import campaign
from dwm.registry import access, gates, runtime
from dwm.registry.frozen import model_files
from dwm.registry.records import canonical, file_sha, publication, records, sha, tree

_PILOT = {
    "portable.py": "9908d3ff279320926e6d42d3e8c77ef2bd4b0d1709bbd5894e9ddc92c453d5bd",
    "e0/models/common.py": "785ae1ab06e269929766fd34cd631adb360958d0f80366e75976fd3572e5860b",
    "e0/models/metrics.py": "39c2176696654c4e59f62685346d22d1f33722bafbaaf8ea7eda33507f10f2ef",
    "e0/a6io.py": "0d99318d4fe213595a4af819ca0bd16928f1a8de8ad818541a8d9f46e537f636",
    "e0/splits.py": "ed014645e56ffc5b26b110061a996b401cfa2cb3dc3080cea5f97b04c9b139d4",
    "e1/adapter_faynt.py": rt.ADAPTER,
    "e1/e1common.py": "ed5c99d1a8264108ea10041f68d529ebde06d1dc79cd25654a8b7e2cf524ad66",
}
_REFERENCE = {
    "m_base_tree": "68758eae829cc41e52dd2309cc984c4a3ed4658a852e68afb5af303fabb31257",
    "T-D0-02": "7aef0014f7d45553410232980011c96e9424556926eb705f714f613e9317d686",
    "T-REG-02": "6740cb7f46dc12c3467841db74e8eac5ea75745c1b0991ff3028b23dfb9269fb",
    "trace_v1": "0490f726229c931be74b85041bacada05b9aa9f7b12c06e3ec6c9dca593fbe93",
    "tape_v1": "b27e4f622f33f894ef814c68d6fbc9154347f24cac3bc4193df3407dbd111bd8",
    "rfox_train_stats": "c544447b857440e85d8d1d138431ab80c406393dcaad6740f80074da813e1e03",
}
_LOCAL = set("""docs/neutral2.md docs/experiments/E45-own-rl-0-d2.md docs/experiments/README.md
melee_llm/players.py melee_llm/bench/entrants.py melee_llm/bots/__init__.py
melee_llm/bots/bot_faynt.py melee_llm/bots/bot_neutral2.py melee_llm/bots/neutral2_policy.py
tests/test_neutral2.py train/farm/faynt.py train/farm/run.py""".split())
_UPSTREAM = "ad90304efeb48e5d0b52a0fed23ceb0515957e99"
_DWM = """dwm/__init__.py dwm/contract.py dwm/fixtures.py dwm/farm/*.py
dwm/registry/__init__.py dwm/registry/access.py dwm/registry/records.py dwm/registry/runtime.py
dwm/registry/frozen.py dwm/registry/gates.py dwm/registry/gate_commands.json
dwm/registry/rival_history.py dwm/registry/rivals.py dwm/data/*.py
dwm/eval/__init__.py dwm/eval/prereg.py dwm/eval/probes.py dwm/eval/probe_heads.py
dwm/cloud/__init__.py dwm/cloud/runtime.py dwm/cloud/replay.py
dwm/cloud/resources.py dwm/cloud/gate_records.py dwm/cloud/worker.py
tests/conftest.py tests/test_arm_startup.py tests/test_profile_remote.py pytest.ini scripts/check_env.sh scripts/mem_guard.sh"""
_MD = """train/farm/*.py train/farm/native_image.c train/tests/conftest.py train/tests/oracle_cases.py
train/tests/adapter_cases.py train/tests/present_*.py train/tests/test_delay_queue.py train/tests/test_obsring_detail.py
train/tests/test_present_d0.py train/tests/test_present_parity.py train/tests/test_regression.py
train/tests/test_rng_tape.py tests/test_neutral2.py conftest.py pyproject.toml train/pyproject.toml
melee_llm/__init__.py melee_llm/sim/*.py melee_llm/players.py melee_llm/paths.py melee_llm/state.py
melee_llm/actions.py melee_llm/util.py melee_llm/agents/__init__.py melee_llm/agents/base.py
melee_llm/bench/__init__.py melee_llm/bench/entrants.py melee_llm/bots/__init__.py
melee_llm/bots/agent.py melee_llm/bots/bot_faynt.py melee_llm/bots/bot_neutral2.py
melee_llm/bots/bot_phillip.py melee_llm/bots/neutral2_policy.py melee_llm/bots/protocol.py melee_llm/bots/server.py"""
_MB = """melee_sim/__init__.py melee_sim/_native.py melee_sim/config.py melee_sim/dtypes.py
melee_sim/buffers.py melee_sim/env_batch.py melee_sim/controller.py"""
_REG = "farm/w/research/delay_world_model/registry/"
_PRIVATE = re.compile(rb"(?i)(?:[A-Z]:[\\/]+users[\\/]|/mnt/[a-z]/users/|/home/alvaro/|"
                      rb"kripta" rb"studios|schwie" rb"dop|rpa_[a-z0-9]{28,}|hf_[a-z0-9]{28,}|"
                      rb"-----BEGIN (?:OPENSSH |RSA |EC )?PRIVATE KEY-----)")


def _public(base, g):
    upstream = g / "dwm-data/upstream/melee-llm"
    listing = subprocess.check_output(["git", "-C", upstream, "ls-tree", "-r", _UPSTREAM], text=True)
    public = {line.split("\t")[1]: line.split("\t")[0].split()[2] for line in listing.splitlines()}
    files = tree(base)
    if len(files) != 359 or sha(files) != rt.BASE:
        raise ValueError("unapproved historical checkout")
    changed = set()
    for name in files:
        blob = (base / name).read_bytes()
        if not any(hashlib.sha1(b"blob " + str(len(x)).encode() + b"\0" + x).hexdigest() == public.get(name)
                   for x in (blob, blob.replace(b"\r\n", b"\n"))):
            changed.add(name)
    if changed != _LOCAL:
        raise ValueError("unreviewed difference to the public checkout")
    return files


def _check_path(name):
    endpoint._source(name)
    parts = name.lower().split("/")
    if (any(p.startswith(".") for p in parts) and name not in
            {"farm/melee-llm-base/.gitignore", "farm/melee-llm-base/.python-version"}):
        raise ValueError("hidden source")
    if (set(parts) & {"credentials", "secrets", "retired", "val_b", "rpar_val", "test_retired", "test_independent"}
            or parts[-1] in {"user.json", "credentials.json", "secrets.json", "id_rsa", "id_ed25519"}
            or Path(name).suffix.lower() in {".iso", ".gcm", ".slp", ".pem", ".key", ".pfx", ".p12", ".env"}):
        raise ValueError("ineligible source")


def _safe_content(name, raw):
    if name.startswith("deps/"):  # deps.files validates all source and derived bytes against its own ledger
        return
    if name.lower().endswith((".safetensors", ".onnx", ".so", ".npz", ".mp4", ".webp", ".usd", ".dol", ".dat")):
        # Independently pinned binary inventories. Bound the text scan to actual prefix hits.
        lower = raw.lower()
        for term in (b"users", b"/home/", b"kripta", b"schwie", b"rpa_", b"hf_", b"-----begin"):
            pos = lower.find(term)
            while pos != -1:
                if _PRIVATE.search(raw[max(pos-128, 0):pos+128]):
                    raise ValueError("private content in " + name)
                pos = lower.find(term, pos+1)
        return
    if _PRIVATE.search(raw):
        raise ValueError("private content in " + name)


def _put(files, name, value, digest=None):
    _check_path(name)
    if name in files:
        raise ValueError("duplicate " + name)
    if isinstance(value, Path):
        if not value.is_file() or value.is_symlink():
            raise ValueError("missing or linked " + name)
        value = value.resolve(strict=True)
        if digest is not None and file_sha(value) != digest:
            raise ValueError("input changed " + name)
    elif not isinstance(value, bytes):
        raise TypeError("expected bytes or an approved regular file")
    files[name] = value


def _code(files, root, prefix, patterns):
    for pattern in patterns.split():
        paths = sorted(root.glob(pattern))
        if not paths:
            raise ValueError("unmatched runtime input " + pattern)
        for p in paths:
            _put(files, prefix + "/" + p.relative_to(root).as_posix(), p)


def _metadata(files, g):
    from dwm import contract
    reg = access.registry()
    tasks = ["T-F0-" + f"{i:02}" for i in (*range(1, 12), 13, 14)]
    latest = {r["task"]: r for r in records(reg / "task_log.jsonl")}
    if not all(access.done(t) for t in tasks):
        raise ValueError("missing prerequisites")
    _put(files, _REG + "task_log.jsonl",
         b"".join(canonical(dict(task=t, estado="DONE", sha256=sha(latest[t]))) + b"\n" for t in tasks))
    if json.loads((reg / "arms.json").read_bytes()) != []:
        raise ValueError("unexpected registered learner in F0 runtime")
    _put(files, _REG + "arms.json", b"[]")
    rivals = json.loads((reg / "rivals.json").read_bytes())
    plat = rivals["plat"]
    if plat["delay"] != 21 or plat["reserved"] is not False or plat["games"] != 0:
        raise ValueError("invalid inspected plat")
    minimal = {"plat": plat}
    for name in contract.RESERVED_NAMES:
        if rivals[name]["reserved"] is not True:
            raise ValueError("missing protected identity")
        minimal[name] = dict(sha256=rivals[name]["sha256"], reserved=True)
    _put(files, _REG + "rivals.json", canonical(minimal))
    for name, digest in _REFERENCE.items():
        p = reg / "baselines" / (name + ".json")
        _put(files, _REG + "baselines/" + p.name, p, digest)
        if name in {"trace_v1", "tape_v1"}:
            meta = json.loads(p.read_bytes())
            if meta["seeds"] != [20008, 20009] or meta["frames"] != 2000 or meta["tree"] != rt.BASE:
                raise ValueError("unauthorized technical fixture")
            npz = g / "dwm-data/fixtures" / (name + ".npz")
            _put(files, "farm/dwm-data/fixtures/" + npz.name, npz, meta["sha256"])
    reference = reg.resolve().parents[1] / "plan_sota_melee/07_TESTS.md"
    lines = "\n".join(l for l in reference.read_text().splitlines() if l.startswith("| **G-")) + "\n"
    if gates.gate_commands(lines) != gates.commands():
        raise ValueError("invalid test catalog")
    _put(files, "farm/w/research/plan_sota_melee/07_TESTS.md", lines.encode())
    _put(files, "farm/melee-llm/vendor/slippi-ai/models/plat.onnx",
         g / "melee-llm/vendor/slippi-ai/models/plat.onnx", plat["sha256"])
    _put(files, "farm/dwm-phillip-batched/plat.onnx", g / "dwm-phillip-batched/plat.onnx", plat["batched_sha256"])
    for k in ("eval_lib.py", "nametags.py"):
        if file_sha(files["deps/slippi_ai/" + k]) != plat["vendor_sha256"][k]:
            raise ValueError("Phillip code differs from inspected release")


def inventory_inputs(portable):
    g = Path(os.environ["G"])
    dwm, md, sim = (Path(os.environ[k]) for k in ("DWM", "MD", "MELEE_SIM"))
    if (sim != g / "melee-brute" or g.resolve(strict=True) != g or portable.resolve(strict=True) != portable
            or g / "dwm-data/technical" not in portable.parents
            or portable.name != "libmelee_core.so" or Path(os.environ["MSL_DATA_DIR"]) != g / "msl-data"):
        raise ValueError("unexpected workspace")
    if subprocess.check_output(["git", "-C", sim, "status", "--porcelain", "--untracked-files=no"]).strip():
        raise ValueError("changed native sources")
    authority()
    files = {}
    _put(files, "bootstrap.py", dwm / "dwm/cloud/bootstrap.py")
    _code(files, dwm, "farm/dwm-code", _DWM)
    _code(files, md, "farm/melee-llm-dwm", _MD)
    _code(files, sim, "farm/melee-brute", _MB)
    _put(files, "farm/melee-brute/" + rt.LIB, portable, rt.BINARY)
    base = g / "melee-llm-base"
    for name, digest in _public(base, g).items():
        _put(files, "farm/melee-llm-base/" + name, base / name, digest)
    for name, digest in _PILOT.items():
        _put(files, "farm/w/pilot/" + name, g / "w/pilot" / name, digest)
    data = g / "msl-data"
    names = {}
    for p in (data / "raw").rglob("*"):
        if p.is_file() and p.suffix.lower() in {".dol", ".usd", ".dat", ".json"}:
            name = p.relative_to(data).as_posix()
            _put(files, "farm/msl-data/" + name, p)
            names[name] = file_sha(p)
    if len(names) != 300 or sha(names) != rt.DATA:
        raise ValueError("simulator data differs")
    for edition, expected in rt.MODEL_HASH.items():
        folder = "melee-llm/vendor/Faynt-Tournament/weights/Faynt-10M-" + edition
        root = g / folder
        if campaign.model_digest(root) != expected or len(model_files(root)) != 10:
            raise ValueError("unexpected foundation model " + edition)
        for p in model_files(root):
            _put(files, "farm/" + folder + "/" + p.name, p)
    for name, p in deps.files().items():
        _put(files, name, p)
    _metadata(files, g)
    return files


def _write(tar, name, raw):
    info = tarfile.TarInfo(name)
    info.size = len(raw)
    info.mtime, info.mode = 0, 0o600
    tar.addfile(info, io.BytesIO(raw))


def _verify_projection(items, source):
    def group(prefix):
        return {k[len(prefix):]: f["sha256"] for k, f in items.items() if k.startswith(prefix)}
    if (sha(group("farm/melee-llm-base/")) != rt.BASE
            or sha(group("farm/msl-data/")) != source["data_sha"]
            or items["farm/w/pilot/e1/adapter_faynt.py"]["sha256"] != source["adapter_rev"]):
        raise ValueError("runtime inputs changed during packaging")
    for edition, digest in rt.MODEL_HASH.items():
        if sha(group("farm/melee-llm/vendor/Faynt-Tournament/weights/Faynt-10M-" + edition + "/")) != digest:
            raise ValueError("weights changed during packaging")
    dep_lines = "".join(f"{k} {v['sha256']} {v['size']}\n" for k, v in sorted(items.items()) if k.startswith("deps/"))
    if hashlib.sha256(dep_lines.encode()).hexdigest() != "abfb18a12962072509a2fdcb53714ce6cec7298fbe0a0ecbae80e50c36b96b87":
        raise ValueError("dependency set differs from reviewed installation")


def build(dest, portable):
    runtime.preflight(1)
    g = Path(os.environ["G"])
    if (dest.resolve() != dest or dest.parent != g / "dwm-data/technical"
            or not re.fullmatch("payload12-[A-Za-z0-9_-]+", dest.name)
            or os.environ.get("DWM_CLOUD_WORKER") or os.environ.get("DWM_CLOUD_CONTEXT")):
        raise ValueError("new local package directory required")
    source = campaign.revisions()
    rt.validate_source(source)
    dest.mkdir(mode=0o700)
    files = inventory_inputs(portable)
    print("Selected", len(files), "files, source", source["code_rev"], flush=True)
    items = {}
    archive = dest / "code.tar.gz"
    with archive.open("xb") as on_disk, gzip.GzipFile(filename="", fileobj=on_disk, mode="wb",
            mtime=0, compresslevel=2) as compressed, tarfile.open(fileobj=compressed, mode="w|",
            bufsize=2**20, format=tarfile.PAX_FORMAT) as tar:
        for name, src in sorted(files.items()):
            raw = src.read_bytes() if isinstance(src, Path) else src
            _safe_content(name, raw)
            items[name] = dict(size=len(raw), sha256=hashlib.sha256(raw).hexdigest())
            _write(tar, name, raw)
        _verify_projection(items, source)
        doc = rt.validate_inventory(dict(schema="dwm/cloud-runtime/1", source=source, image_sha256=rt.IMAGE,
                                         worker_rev=rt.projected(items), files=items))
        _write(tar, "inventory.json", canonical(doc))
    if campaign.revisions() != source:
        raise ValueError("source changed while creating archive")
    total = endpoint.unpack(archive)
    if total != sum(x["size"] for x in items.values()) + len(canonical(doc)):
        raise ValueError("wrong expanded size")
    info = dict(inventory_sha256=sha(doc), code_rev=source["code_rev"], worker_rev=doc["worker_rev"],
                image_sha256=rt.IMAGE, archive_sha256=file_sha(archive), compressed=archive.stat().st_size,
                expanded=total, files=len(items))
    publication(dest / "inventory.json", canonical(doc))
    publication(dest / "package.json", canonical(info))
    print(canonical(info).decode(), flush=True)
    return info


def diagnostic(folder):
    authority()
    access.require("train", phase="F0")
    access.require_seeds("F0-smoke", 20008, 2, phase="T-F0-12")
    archive = folder / "code.tar.gz"
    info = json.loads((folder / "package.json").read_bytes())
    if file_sha(archive) != info["archive_sha256"]:
        raise ValueError("archive changed before local diagnostic")
    root, out = folder / "session", folder / "diagnostic"
    endpoint.unpack(archive, root)
    out.mkdir(mode=0o700)
    data = folder / "diagnostic.json"
    publication(data, canonical(dict(inventory_sha256=info["inventory_sha256"])))
    env = {"PATH": "/usr/local/bin:/usr/bin:/bin", "PYTHONDONTWRITEBYTECODE": "1", "CUDA_VISIBLE_DEVICES": "",
           "PYTHONNOUSERSITE": "1", "PYTHONUNBUFFERED": "1", "OMP_NUM_THREADS": "1",
           "OPENBLAS_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
           "CUBLAS_WORKSPACE_CONFIG": ":4096:8", "LANG": "C.UTF-8"}
    rc = subprocess.run([sys.executable, "-B", "bootstrap.py", "diagnostic", str(data), str(out)],
                        cwd=root, env=env, stdin=subprocess.DEVNULL).returncode
    print("diagnostic", rc, out, flush=True)
    if rc:
        raise RuntimeError("offline diagnostic failed")
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dest", type=Path, required=True)
    parser.add_argument("--portable", type=Path, required=True)
    args = parser.parse_args()
    build(args.dest, args.portable)
    diagnostic(args.dest)
