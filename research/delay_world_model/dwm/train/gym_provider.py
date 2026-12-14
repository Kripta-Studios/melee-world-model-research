"""Verify downloaded F1-4 training products. All evaluation remains local."""
from __future__ import annotations

import argparse
import functools
from itertools import product
import math
import os
from pathlib import Path
import re
import torch

from dwm.eval import field_heads, panels
from dwm.registry import access
from dwm.registry.records import records, append, sha, file_sha
from dwm.train import matrix_source, pilot, worker_gym, recipes
from dwm.train.pack_gym import STEPS, locations


def deployment(name):
    if not re.fullmatch(r"f1-[a-f0-9]{24}", name):
        raise ValueError("unapproved allocation")
    log = [r for r in records(access.registry()/"runpod_costs.jsonl") if r["lease"] == name]
    reserved, = [r for r in log if r["event"] == "reserved"]
    received, = [r for r in log if r["event"] == "received"]
    closed, = [r for r in log if r["event"] == "closed"]
    if (not closed["exited"] or not closed["removed"] or not closed["allocated"]
            or not received["success"] or reserved["transfer"]["stage"] != "T-F1-06"
            or sum(r["event"] == "uploaded" for r in log) != 1):
        raise ValueError("incomplete gym lease")
    root = Path(os.environ["DWM_CKPT"])/"offsite"/name
    if root.resolve(strict=True) != Path(os.environ["G"]).resolve()/"dwm-ckpt/offsite"/name:
        raise ValueError("foreign download directory")
    return root, reserved["transfer"], received, closed


def inventory(root, transfer, received):
    path = root/"received.json"
    if path.is_symlink() or file_sha(path) != received["sha256"]:
        raise ValueError("different download manifest")
    rows = recipes.parse(path)
    names = {r["name"] for r in rows}
    if (len(rows) != len(names) or not {"gym.json", "progress.log"} <= names or
            not all(re.fullmatch(r"fit_\d{3}\.pt|gym\.json|progress\.log", s) for s in names)
            or {p.name for p in root.iterdir()} != names | {"received.json"}):
        raise ValueError("unexpected set of gym downloads")
    for row in rows:
        f = root/row["name"]
        if (f.is_symlink() or not f.is_file() or f.stat().st_size != row["size"]
                or not 0 <= row["size"] <= 200*2**20 or file_sha(f) != row["sha256"]):
            raise ValueError("changed download")
    info = recipes.parse(root/"gym.json")
    if (info["schema"] != "dwm-gym-receipt/1" or info["worker"] != transfer["worker_sha256"]
            or set(info["files"]) != names-{"gym.json", "progress.log"}
            or info["device"] != "NVIDIA GeForce RTX 4090" or info["numpy"] != "2.5.5"
            or not 0 < info["vram"] <= 24*2**30):
        raise ValueError("unapproved gym receipt")
    return info


def bundle(path, record):
    if path.is_symlink() or file_sha(path) != record["sha256"]:
        raise ValueError("invalid readout container")
    body = torch.load(path, weights_only=True, map_location="cpu")
    keys = record["keys"]
    expected = set(product(keys, ("h_pre", "z_post"), ("linear", "mlp")))
    if (body["keys"] != keys or not 1 <= len(set(keys)) == len(keys) <= 4 or
            set(body["states"]) != expected or set(body["sample"]) != set(keys) or
            not math.isfinite(record["seconds"]) or not body["elapsed"] == record["seconds"] > 0):
        raise ValueError("incomplete fit block")
    return body


def validate(name, *, compare):
    if not access.done("T-F1-04"):
        raise ValueError("missing prior task")
    access.require("rpar_train", phase="F1")
    exp, storage = locations()
    root, transfer, received, closed = deployment(name)
    info = inventory(root, transfer, received)
    key = transfer["evidence"]
    if not re.fullmatch("[a-f0-9]{64}", key):
        raise ValueError("invalid staging receipt")
    t = matrix_source.sealed(storage/("gym_transfer_"+key+".json"))
    if (sha(t) != key or not all(t[k] == v for k, v in transfer.items() if k != "evidence")
            or t["runs"] != panels.RUNS or t["probes"] != panels.PROBES or t["cohort"] != "rpar_train"
            or t["windows"] != 16384 or file_sha(exp/"runs.json") != panels.RUNS):
        raise ValueError("foreign training job")
    m = matrix_source.sealed(exp/"runs.json")
    expected = {name+"/"+step: r["snapshots"][step]["encoder_sha256"]
                for name, r in m["runs"].items() if not r["control"] for step in STEPS}
    if t["mapping"] != expected or len(expected) != 70:
        raise ValueError("checkpoint identities do not match")
    unique = set(expected.values())
    if compare:
        path = storage/("gym_"+t["development"]+".pt")
        if path.is_symlink() or file_sha(path) != t["development"]:
            raise ValueError("training bytes changed")
        data = worker_gym.unpack(path)
        worker_gym.check(data)
        if set(data["models"]) != unique:
            raise ValueError("incomplete training tensors")
    order, seconds = {}, 0.
    max_error = 0.
    for file, record in sorted(info["files"].items()):
        result = bundle(root/file, record)
        seconds += record["seconds"]
        for k in result["keys"]:
            if k not in unique or k in order:
                raise ValueError("duplicate or foreign encoder")
            order[k] = file
            if compare:
                reference = worker_gym.features(data, k, "cpu", 32)
                for i, rep in enumerate(("h_pre", "z_post")):
                    training_features = result["sample"][k][i]
                    torch.testing.assert_close(training_features, reference[i], rtol=1e-4, atol=2e-4)
                    max_error = max(max_error, float((training_features-reference[i]).abs().max()))
                    for head in ("linear", "mlp"):
                        state = result["states"][k, rep, head]
                        if state["head"] != head or state["seed"] != 0 or state["hidden"] != 256:
                            raise ValueError("incorrect readout type, seed or width")
                        prediction = field_heads.predict(state, training_features)
                        if set(prediction) != set(data["truth"]):
                            raise ValueError("incomplete roles")
    if set(order) != unique or not math.isclose(seconds/3600., info["gpu_h"], rel_tol=1e-10):
        raise ValueError("missing encoders or inconsistent time")
    doc = dict(schema="dwm-gym-provider/1", allocation=name, worker=transfer, info=info, closure=closed,
               index=order, received_sha256=received["sha256"], runs_sha256=panels.RUNS, probes_sha256=panels.PROBES)
    return root, doc, max_error


def publish(name):
    torch.set_num_threads(1)
    root, doc, error = validate(name, compare=True)
    exp, _ = locations()
    info = doc["info"]
    log = access.registry()/"compute_log.jsonl"
    row = dict(schema="dwm-compute/1", phase="F1", mode="gym_readouts", allocation=name, output=str(root),
               utc=doc["closure"]["utc"], seed=0, updates=1500, games=0, frames=0, farm_h=0,
               gpu_h=info["gpu_h"], seconds=info["gpu_h"]*3600, success=True,
               runpod_usd=doc["closure"]["charged_upper_usd"], cost_mode="conservative upper bound")
    past = [r for r in records(log) if r.get("allocation") == name]
    if past and past != [row]:
        raise ValueError("conflicting cost evidence")
    if not past:
        append(log, row)
    payload = dict(doc, sample_check=dict(max_abs=error, rtol=1e-4, atol=2e-4, n=32))
    print("verified", pilot.sealed(exp/"gym_provider.json", payload), "unique", len(doc["index"]),
          "readouts", 4*len(doc["index"]), "gpu_h", info["gpu_h"], "sample max_abs", error, flush=True)


class Readouts:
    def __init__(self, h, provider=None):
        self.h = h
        self.root, self.doc = None, None
        if provider is not None:
            data = matrix_source.sealed(provider)
            self.root, self.doc, _ = validate(data["allocation"], compare=False)
            check = data.pop("sample_check")
            if (self.doc != data or check["n"] != 32 or check["rtol"] != 1e-4 or check["atol"] != 2e-4
                    or not math.isfinite(check["max_abs"])):
                raise ValueError("changed worker evidence")

    @functools.lru_cache(maxsize=1)
    def fitted(self, file):
        return bundle(self.root/file, self.doc["info"]["files"][file])["states"]

    def get(self, name, rep, head, enc_sha):
        key = "/".join((name, rep, head))
        if self.h["context"]["model_sha256"][name] == enc_sha:
            rec = self.h["heads"][key]
            path = Path(os.environ["DWM_CKPT"])/"probes"/sha(self.h["context"])/("_".join((name,rep,head))+".pt")
            if (path.is_symlink() or path.resolve() != path or rec["path"] != str(path)
                    or matrix_source.sealed(path.with_suffix(".json")) != rec or rec["context"] != self.h["context"]
                    or rec["key"] != [name, rep, head] or file_sha(path) != rec["sha256"]):
                raise ValueError("unverified final readout")
            return torch.load(path, weights_only=True, map_location="cpu"), dict(source="F1-3", sha256=rec["sha256"])
        if self.doc is None:
            raise ValueError("missing readouts for intermediate steps")
        file = self.doc["index"][enc_sha]
        state = self.fitted(file)[enc_sha, rep, head]
        return state, dict(source="F1-4", sha256=self.doc["info"]["files"][file]["sha256"], key=[enc_sha, rep, head])


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--allocation", required=True)
    publish(cli.parse_args().allocation)
