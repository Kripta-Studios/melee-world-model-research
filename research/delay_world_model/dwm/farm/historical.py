"""Once-only historical regressions. None of these rows are candidate evidence."""
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

from dwm.fixtures import replay_source
from dwm.registry import access, runtime
from dwm.registry.records import (canonical, code_revision, file_sha, publication, records,
                                  sha, tree, utc)
from dwm.registry.rivals import checked_paths


STAGES = ("BATTLEFIELD", "FINAL_DESTINATION", "YOSHIS_STORY", "DREAMLAND",
          "FOUNTAIN_OF_DREAMS", "POKEMON_STADIUM")
FOX = ("faynt:10M-Arena/FOX", "faynt:10M-Base/FOX", 20144)
YOSHI = ("faynt:10M-Arena/YOSHI", "phillip:fox_d18_vs_yoshi_v3/FOX", 10000)
CELLS = {"B": FOX, "P1": FOX, "P2": FOX, "P0": YOSHI}
_EXPECTED = {
    "Arena/config.json": "e8b97d0ceaf0d6a6f0a6f0b1532ece2fa4d720166407a5662a963867e2b69e81",
    "Arena/model.safetensors": "d3a841e6f18eb86ed86d1e94ad0ffc8decebf8dfbb26cc5e670c0fd68a5409b2",
    "Base/config.json": "ce43d644e527d130bdb9f377f14c825b0e4512cb404073ed5314772aeb4497c8",
    "Base/model.safetensors": "dc3185fbf6f681d4ad53c449250b27c06d1a0044cc0f67d2ef5d1fca5a004dd9",
    "original": "1127eda1611c1f2751ee039b37fe6e8239697be47a4c13e2b80ba4d47de3a0f9",
    "batched": "e986a76360d7a7bb0ee28ce08edaf2f2f8a0545c48b965de0ee4b90c87ba77ff",
    "MB": "b48b816746c0b189482ec7df7b37b6aae6a3faa07eb639e10fa2a1241b06d481",
}
_CORE = {"a", "b", "a_char", "b_char", "stage", "a_port", "seed", "sim", "ucf",
         "score", "stocks_a", "stocks_b", "frames", "timeout", "time"}


def normalize(rows, cell):
    a, b, seed = CELLS[cell]
    complete = []
    for i, r in enumerate(sorted(rows, key=lambda x: x["seed"])):
        if not _CORE <= r.keys() or not all((
                r["a"] == a, r["b"] == b, r["a_char"] == a.split("/")[-1],
                r["b_char"] == "FOX", type(r["seed"]) is int, r["seed"] == seed + i,
                r["stage"] == STAGES[i//2 % 6], type(r["a_port"]) is int,
                r["a_port"] == 1+i%2, r["ucf"] is True, r["sim"] is True,
                type(r["frames"]) is int and r["frames"] > 0,
                type(r["timeout"]) is bool, type(r["score"]) is float,
                r["score"] in (0., .5, 1.), math.isfinite(r["time"]),
                all(type(r[k]) is int and 0 <= r[k] <= 4 for k in ("stocks_a", "stocks_b")))):
            raise ValueError(f"{cell} invalid result at index {i}")
        lead = r["stocks_a"] - r["stocks_b"]
        if lead and r["score"] != float(lead > 0):
            raise ValueError("stock lead differs from score")
        complete.append({k: v for k, v in r.items() if k not in ("time", "telemetry")})
    if len(complete) != 48:
        raise ValueError(f"{cell} incomplete B48")
    canonical(complete)
    return complete


def _check_inputs():
    root = Path(os.environ["MD"])
    folder = root / "vendor/Faynt-Tournament/weights"
    models, cache = checked_paths()
    name = "fox_d18_vs_yoshi_v3"
    meta = json.loads((access.registry() / "rivals.json").read_bytes())[name]
    lib = Path(os.environ["MELEE_SIM"]) / "build/melee_core/python-release/libmelee_core.so"
    if (Path(os.environ.get("MSL_CORE_LIBRARY", lib)) != lib or meta["reserved"]
            or meta["delay"] != 18 or meta["sha256"] != _EXPECTED["original"]
            or meta["batched_sha256"] != _EXPECTED["batched"]
            or meta["profile_sha256"] != sha(meta["profile"]) or
            meta["profile_sha256"] != "1e0a46676960c7c29f5fedaf5b6b0c75e4f759a5f3f0411efc658c46956728bb"):
        raise ValueError("P0 requires the inspected profile and release simulator")
    paths = {k: folder / ("Faynt-10M-" + k) for k in _EXPECTED if "/" in k}
    paths.update(original=models/(name+".onnx"), batched=cache/(name+".onnx"), MB=lib)
    if {k: file_sha(path) for k, path in paths.items()} != _EXPECTED:
        raise ValueError("historical weights, conversion or simulator changed")
    for f, h in meta["vendor_sha256"].items():
        if file_sha(root / "vendor/slippi-ai/slippi_ai" / f) != h:
            raise ValueError("historical profile code changed")
    return meta["profile"]


def _root(name):
    return replay_source(Path(os.environ["G"]) /
                         ("melee-llm-base" if name == "B" else "melee-llm-dwm"))


def _argv(name):
    a, b, start = CELLS[name]
    return [os.environ["PY"], "-m", "farm.run", a, b, "--games", "48", "--lanes",
            "48", "--seed", str(start), "--out", name]


def _baselines():
    return access.registry() / "baselines"


def _specification():
    reg = access.registry()
    g = Path(os.environ["G"])
    access.check_phase("F0", check_contract=False)
    if (not all(access.done("T-F0-"+x) for x in ("03", "07", "09", "13")) or
            Path(os.environ["MD"]) != g/"melee-llm-dwm" or Path(os.environ["DWM"]) != g/"dwm-code"
            or Path(os.environ["PY"]) != Path(sys.executable)
            or any(t["gate"] == "G-HIST-FARM" and t["passed"] for t in records(reg/"test_gates.jsonl"))):
        raise RuntimeError("unapproved historical launch")
    if json.loads((reg/"seeds.json").read_bytes())["historical"]["range"] != [10000, 10199]:
        raise ValueError("historical interval changed")
    access.require_seeds("F0-profile", 20144, 48, phase="T-F0-14", record=False)
    return dict(order=list(CELLS), commands={k: _argv(k) for k in CELLS},
                base=sha(tree(_root("B"))), patched=sha(tree(_root("P1"))), code_rev=code_revision(),
                inputs=_EXPECTED, profile=_check_inputs(), stages=STAGES, order_by="seed",
                excluded=["time", "telemetry"], equal=["B", "P1"], graph_noise=["P1", "P2"],
                historical=dict(cell="P0", wins=11, net_stocks=-63), cwd="checkout/train",
                PYTHONPATH=".", no_graph=False, jobs=1, lanes=48, UCF=True,
                threads={k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS",
                         "OPENBLAS_NUM_THREADS", "CUBLAS_WORKSPACE_CONFIG")})


def register():
    runtime.preflight()
    spec = _specification()
    target = _baselines()/"G-HIST-FARM.json"
    publication(target, canonical(dict(utc=utc(), input_sha256=sha(spec), protocol=spec)))
    print("registered G-HIST-FARM", file_sha(target), sha(spec), spec["code_rev"])


def _protocol():
    spec = _specification()
    pinned = json.loads((_baselines()/"G-HIST-FARM.json").read_bytes())
    if pinned["input_sha256"] != sha(spec) or canonical(pinned["protocol"]) != canonical(spec):
        raise RuntimeError("historical protocol changed")
    return pinned["input_sha256"]


def _completed(name):
    path = _baselines() / (name+".history.json")
    if not path.is_file() or path.is_symlink():
        raise ValueError(f"{name} missing evidence")
    row = json.loads(path.read_bytes())
    if row["cell"] != name or row["input_sha256"] != _protocol():
        raise ValueError("historical evidence belongs to a different cell or protocol")
    rows = normalize(row["original"], name)
    if sha(rows) != row["canonical_sha256"]:
        raise ValueError(f"{name} evidence changed")
    return rows


def run_once(name, tmp):
    """Call from the official gate. A crash never refunds the historical seeds."""
    runtime.preflight()
    digest = _protocol()
    root = _root(name)
    for earlier in list(CELLS)[:list(CELLS).index(name)]:
        _completed(earlier)
    target = tmp / name
    if not tmp.is_relative_to(Path("/tmp")) or tmp.resolve() != tmp or target.exists():
        raise ValueError("new private output required")
    target.mkdir(mode=0o700)
    env = dict(os.environ, PYTHONPATH=".")
    env.pop("DWM_EXTRA_PYTHONPATH", None)
    args = _argv(name)
    args[-1] = str(target)
    receipt = dict(utc=utc(), cell=name, input_sha256=digest, command=args,
                   cwd=str(root / "train"), seed0=CELLS[name][-1], games=48)
    if name == "P0":
        if CELLS[name] != YOSHI or receipt["seed0"] != 10000:
            raise RuntimeError("historical seeds reserved to T-REG-01")
    else:
        access.require_seeds("F0-profile", 20144, 48, phase="T-F0-14", record=False)
    publication(_baselines()/(name+".history.claim"), canonical(receipt))
    access.log_read("historical" if name == "P0" else "F0-profile", "T-F0-14",
                    seed0=receipt["seed0"], games=48, cell=name, protocol=digest)
    start = time.monotonic()
    with (target/"stdout.txt").open("xb") as log:
        proc = subprocess.run(args, cwd=root/"train", env=env, stdout=log, stderr=subprocess.STDOUT)
    if proc.returncode:
        raise RuntimeError(f"{name} exited with {proc.returncode}, see {target}/stdout.txt")
    path = target/"results.jsonl"
    original = records(path)
    rows = normalize(original, name)
    elapsed = time.monotonic()-start
    if _protocol() != digest:
        raise RuntimeError("historical input changed while playing")
    publication(_baselines()/(name+".history.json"), canonical(dict(
        **receipt, elapsed_s=elapsed, original=original, results_sha256=file_sha(path),
        stdout_sha256=file_sha(target/"stdout.txt"), canonical_sha256=sha(rows))))
    print("history", name, "score", sum(r["score"] for r in rows), "of", len(rows),
          "frames", sum(r["frames"] for r in rows), "canonical", sha(rows), "seconds", round(elapsed, 2))
    return _completed(name)


def graph_noise(p1, p2):
    if len(p1) != 48 or [x["seed"] for x in p1] != [x["seed"] for x in p2]:
        raise ValueError("unpaired graph comparison")
    s1, s2 = [sum(x["score"] for x in rows) for rows in (p1, p2)]
    changes = [a["seed"] for a, b in zip(p1, p2, strict=True) if a["score"] != b["score"]]
    return dict(p1_score=s1, p2_score=s2, difference=s2-s1, absolute_pp=abs(s2-s1)*100/48,
                changed_scores=changes, changed_rows=sum(x != y for x, y in zip(p1, p2, strict=True)),
                p1_sha256=sha(p1), p2_sha256=sha(p2))


def record_noise(p1, p2):
    stats = graph_noise(p1, p2)
    publication(_baselines()/"T-DET-03.json", canonical(dict(
        utc=utc(), input_sha256=_protocol(), seed0=20144, games=48, **stats)))
    print("graph noise", stats)
    return stats


if __name__ == "__main__":
    register()
