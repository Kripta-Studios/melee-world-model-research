"""T-F1-06. Prepare and independently verify a train-only readout job before rental."""
from __future__ import annotations
import argparse
import hashlib
import io
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import torch

from dwm.data import mirror, windows
from dwm.eval import field_scores, matrix_probes, panels, probes
from dwm.registry import access
from dwm.registry.records import append, canonical, code_revision, file_sha, publication, records, sha, utc
from dwm.train import lease, matrix_source, pack_worker, pilot, worker_gym
from dwm.train.pack_development import local_root


STEPS = ("step_0", "step_500", "step_1000", "step_2000", "step_4000")
ROOT = Path(__file__).resolve().parents[1]


def locations():
    return Path(os.environ["DWM_EXP"]) / "F1", local_root()


def sources():
    """Only numeric modules. No farm launch, corpus loader, API client or registry path."""
    keep = {k: v for k, v in pack_worker.sources().items()
            if k.startswith("mathlib/") or k in ("dwm/registry/records.py", "dwm/train/worker_bindings.py")}
    for package in ("dwm", "dwm/eval", "dwm/models", "dwm/train", "dwm/registry"):
        keep[package+"/__init__.py"] = b""
    def select(file, header, names):
        keep["dwm/"+file] = (header + pack_worker.select(ROOT/file, names)).encode()
    select("models/encoders.py", "import torch\nfrom torch import nn\n"
           "from mathlib.numerical import numerical_module as e1_module\n", "FrameEncoder")
    select("eval/probes.py", "import hashlib, torch\nfrom dwm.registry.records import canonical\n",
           "weight_digest")
    select("eval/probe_heads.py", "import torch\nfrom torch import nn\n", "IndependentAffine")
    for folder, name in (("train", "worker_gym"), ("train", "worker_gym_flow"),
                         ("eval", "field_heads"), ("eval", "batched_probes")):
        path = ROOT/folder/(name+".py")
        if path.is_symlink() or not path.is_file():
            raise ValueError("unapproved module")
        key = "workflow.py" if name.endswith("_flow") else "dwm/"+folder+"/"+path.name
        keep[key] = path.read_bytes()
    for path, body in keep.items():
        compile(body, path, "exec")
        if any(tag in body for tag in (b"/mnt/", b"/home/", b"C:\\", b"D:\\", b"RUNPOD_API", b"load_cache(",
                                       b"cloud.runpod", b"token=", b".env\"", b"urllib.request")):
            raise ValueError("unexpected source in worker")
    return keep


def training(panel, cfg, info):
    if panel.split != "rpar_train" or len(panel.games) != 512:
        raise ValueError("training panel required")
    anchors, meta = probes.fixed_anchors(panel, cfg)
    values = []
    for left in range(0, len(anchors), 128):
        g, f = anchors[left:left+128].T
        x = panel.gather(g, f[:, None]+np.arange(-15, 1))
        x = windows.perspective(np.repeat(x, 2, axis=0), np.tile(np.arange(2), len(g)))
        values.append(x)
    rows = np.concatenate(values)
    stage = np.repeat(panel.stages[anchors[:, 0]], 2).astype(np.int64)
    labels, classes = probes.targets(rows[:, -1, :, :33], field_scores.FIELDS+field_scores.EXTRA_FIELDS,
                                     info["vocab"], cfg, stage)
    # The encoder explicitly masks these inputs. No controller history is transferred.
    rows[..., 18:32] = 0.
    return dict(windows=torch.from_numpy(rows), stage=torch.from_numpy(stage),
                truth={k: torch.from_numpy(v).clone() for k, v in labels.items()}, classes=classes), meta


def payload(m, d, h, catalog, info):
    cfg = d["design"]
    for k in ("probes", "probe_heads", "field_heads", "batched_probes", "matrix_probes"):
        if h["context"]["routines"][k] != file_sha(ROOT/"eval"/(k+".py")):
            raise ValueError("changed reference measurement code")
    with mirror.load("rpar_train", catalog=catalog) as train:
        values, meta = training(train, cfg, info)
    if meta != d["train"] or values["classes"] != d["classes"]:
        raise ValueError("training labels or anchor identities do not match")
    models, links = {}, {}
    exp, _ = locations()
    configs = matrix_source.sealed(exp/"budget.json")["frozen"]["effective_configs"]
    from dwm.train.recipes import unflatten
    for name, row in sorted(m["runs"].items()):
        if row["control"]:
            continue
        config = unflatten(configs[row["alias"]])
        for step in STEPS:
            encoder = matrix_probes.encoder(name, row, info, m["inputs"], m["code_rev"], step)
            key = encoder.details["encoder_sha256"]
            links[name+"/"+step] = key
            if key not in models:
                weights = {k: v.detach().cpu().contiguous().clone()
                           for k, v in encoder.module.state_dict().items()}
                models[key] = dict(config={k: config[k] for k in ("encoder", "mask")}, weights=weights)
    if len(links) != 70 or not 1 <= len(models) <= 70:
        raise ValueError("incomplete set of intermediate encoders")
    design = {k: cfg[k] for k in ("device", "seed", "batch", "steps", "encoder_batch", "heads",
              "representations", "max_tasks_per_group", "hidden", "lr", "weight_decay")}
    design["max_models_per_group"] = cfg["execution"]["max_models_per_group"]
    # FrameEncoder uses only the action lookup. No vocabulary of controller combinations is needed.
    # Vocab expects at least one integer index. The neutral cell is a fixed
    # placeholder for both unused lookups, independent of all replay inputs.
    vocab = dict(actions=info["vocab"]["actions"], sticks=[12960], csticks=[12960])
    body = dict(values, schema="dwm-f1-gym-training/1", models=models, design=design, vocab=vocab,
                stats={k: info["stats"][k] for k in ("mu", "sd")})
    worker_gym.check(body)
    return body, links


def staged_sources():
    folder = Path(__file__).parent
    return {f: file_sha(folder/f) for f in ("worker_io.py", "pack_gym.py", "lease.py")}


def pack():
    exp, root = locations()
    if (exp/"gym_provider.json").exists() or (exp/"gym.json").exists():
        raise ValueError("gym readouts already registered")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    m, d, h, catalog, stats = panels.checked(exp/"runs.json")
    print("verified matrix and anchors", flush=True)
    data, mapping = payload(m, d, h, catalog, stats)
    files = sources()
    buf = io.BytesIO()
    envelope = worker_gym.compressed(data)
    torch.save(envelope, buf)
    print("lossless bytes", envelope["size"], "to", len(buf.getbuffer()), flush=True)
    del envelope
    digest = hashlib.sha256(buf.getbuffer()).hexdigest()
    train = root/("gym_"+digest+".pt")
    if len(buf.getbuffer()) > 300*2**20:
        raise ValueError("unexpected train-only transfer size")
    if not train.exists():
        publication(train, buf.getvalue())
    if train.is_symlink() or file_sha(train) != digest:
        raise ValueError("changed training input")
    print("train only", len(data["models"]), train.stat().st_size, flush=True)
    del buf
    ref = worker_gym.parity(data)
    with tempfile.TemporaryDirectory(dir=root) as scratch:
        pack_worker.emit(Path(scratch), files)
        env = dict(PATH=os.environ["PATH"], PYTHONPATH=scratch, DWM=scratch, CUDA_VISIBLE_DEVICES="",
                   PYTHONDONTWRITEBYTECODE="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                   OMP_NUM_THREADS="1", HF_HUB_OFFLINE="1")
        result = subprocess.run([sys.executable, "-B", "-m", "dwm.train.worker_gym", str(train)],
            cwd=scratch, env=env, stdout=subprocess.PIPE, check=True, timeout=1200)
        if result.stdout.decode().strip() != sha(ref):
            raise ValueError("isolated worker differs from local reference")
    revision = code_revision()
    doc = dict(stage="T-F1-06", data_sha256=digest, source_revision=revision, parity=ref,
               files={k: hashlib.sha256(v).hexdigest() for k, v in files.items()})
    files["worker.json"] = canonical(doc)
    archive = pack_worker.archive(root, files)
    evidence = dict(schema="dwm-gym-transfer/1", stage=doc["stage"], archive=archive,
            worker_sha256=sha(doc), development=digest, runs=panels.RUNS, probes=panels.PROBES,
            mapping=mapping, data_bytes=train.stat().st_size, sources=staged_sources(),
            source_revision=revision, anchor_sha256=d["train"]["anchor_manifest_sha256"],
            cohort="rpar_train", windows=16384)
    t = root/("gym_transfer_"+sha(evidence)+".json")
    pilot.sealed(t, evidence)
    append(access.access_log(), dict(event="staged", task="T-F1-06", stop="STOP-3", utc=utc(),
           sha256=sha(evidence), cohort="rpar_train", windows=16384))
    print("CPU parity", len(ref["forwards"]), len(ref["fits"]), "transfer", sha(evidence), flush=True)
    return sha(evidence)


def stage(key):
    import re
    import tarfile
    if not re.fullmatch("[a-f0-9]{64}", key):
        raise ValueError("invalid package identity")
    exp, root = locations()
    if (not access.done("T-F1-04") or (exp/"gym_provider.json").exists() or (exp/"gym.json").exists()
            or file_sha(exp/"runs.json") != panels.RUNS or file_sha(exp/"probes.json") != panels.PROBES):
        raise ValueError("unapproved stage")
    t = matrix_source.sealed(root/("gym_transfer_"+key+".json"))
    if (sha(t) != key or t["schema"] != "dwm-gym-transfer/1" or t["stage"] != "T-F1-06"
            or t["runs"] != panels.RUNS or t["probes"] != panels.PROBES or t["sources"] != staged_sources()
            or t["cohort"] != "rpar_train" or t["windows"] != 16384 or len(t["mapping"]) != 70
            or t["data_bytes"] > 300*2**20 or t["source_revision"] != code_revision()
            or not any(r.get("event") == "staged" and r.get("task") == "T-F1-06"
                       and r.get("stop") == "STOP-3" and r.get("sha256") == key for r in records(access.access_log()))):
        raise ValueError("unrecognized transfer")
    tar = root/("code_"+t["archive"]+".tar")
    data = root/("gym_"+t["development"]+".pt")
    if tar.is_symlink() or file_sha(tar) != t["archive"]:
        raise ValueError("changed archive")
    with tarfile.open(tar, mode="r:") as src:
        body = src.extractfile("worker.json").read(200000)
    import json
    doc = json.loads(body)
    files = sources()
    if (doc["stage"] != t["stage"] or doc["source_revision"] != t["source_revision"]
            or doc["data_sha256"] != t["development"] or sha(doc) != t["worker_sha256"]
            or set(doc["parity"]["forwards"]) != set(t["mapping"].values())
            or pack_worker.archive(root, {**files, "worker.json": canonical(doc)}) != t["archive"]):
        raise ValueError("different numerical worker")
    paths = [tar, data]
    items = [dict(lease.flat_file(root, p.name, size, digest), name=name)
             for p, size, digest, name in ((tar, tar.stat().st_size, t["archive"], "code.tar"),
                     (data, t["data_bytes"], t["development"], "data/gym_train.pt"))]
    for fn, size, digest in lease.WHEELS:
        name = "wheels/"+fn
        items.append(lease.flat_file(root, name, size, digest))
        paths.append(root/name)
    transfer = {k: t[k] for k in ("stage", "archive", "worker_sha256", "source_revision", "development")}
    return dict(transfer, evidence=key), paths, items


def check_request(transfer, paths, items):
    if (transfer, paths, items) != stage(transfer["evidence"]):
        raise ValueError("request does not match staging")
    _, root = locations()
    for item in records(access.registry()/"runpod_costs.jsonl"):
        if (item.get("event") == "reserved" and item.get("transfer", {}).get("evidence") == transfer["evidence"]):
            raise ValueError("transfer was already submitted")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    args = cli.add_mutually_exclusive_group(required=True)
    args.add_argument("--pack", action="store_true")
    args.add_argument("--check")
    args.add_argument("--execute")
    request = cli.parse_args()
    if request.pack:
        pack()
    elif request.check:
        launch = stage(request.check)
        check_request(*launch)
        print("staged", len(launch[2]), sum(r["size"] for r in launch[2]), flush=True)
    else:
        lease.deploy(*stage(request.execute))
