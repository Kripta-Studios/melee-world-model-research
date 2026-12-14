"""Verify one F1 matrix run against its sealed recipe and development metadata.

The caller authenticates the transfer, source revision, budget and study. This
module never opens replay rows, starts an optimizer or evaluates a candidate.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import io
import json
import math
from pathlib import Path
import re

import numpy as np
import torch

from dwm.models.encoders import EncoderObjective, count_modules
from dwm.registry.records import canonical, sha
from dwm.train import recipes

__all__ = ["validate"]

_STEPS = [0, 500, 1000, 2000, 4000]
_ARGV = ["/workspace/f1/code/dwm/train/run_matrix.py", "--matrix", "configs/matrix_F1.json",
         "--out", "/workspace/f1/out/enc", "--manifest", "/workspace/f1/out/F1/runs.json"]


def _equal(actual, expected, what):
    # Also distinguish 0 from false and reject NaN/Inf throughout nested records.
    if canonical(actual) != canonical(expected):
        raise ValueError("matrix mismatch in " + what)


def _positive(x):
    return type(x) in (int, float) and math.isfinite(x) and x > 0


def _time(value):
    return dt.datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ")


def _environment(r, control):
    e = r["environment"]
    if (e["platform"] != "Linux" or e["device"] != "cuda" or e["deterministic"] is not True
            or e["gpu"] != "NVIDIA GeForce RTX 4090" or e["numpy"] != "2.5.5"
            or not re.fullmatch(r"3\.12\.\d+", e["python"])
            or not re.fullmatch(r"2\.9\.1(?:\+cu\d+)?", e["torch"])
            or not re.fullmatch(r"\d+\.\d+", e["cuda"])
            or type(e["cudnn"]) is not int or e["cudnn"] <= 0):
        raise ValueError("unexpected matrix environment")
    if (any(type(r[k]) is not int or r[k] <= 0
            for k in ("peak_vram_bytes", "peak_rss_bytes", "reserved_vram_bytes"))
            or r["reserved_vram_bytes"] < r["peak_vram_bytes"]
            or not _positive(r["elapsed_s"]) or not _positive(r["gpu_h"])
            or not math.isclose(r["gpu_h"] * 3600, r["elapsed_s"], rel_tol=1e-8)):
        raise ValueError("invalid matrix runtime or memory")
    seconds, rate = r["profile_seconds"], r["first_200_positions_s"]
    if control:
        if type(seconds) not in (int, float) or seconds != 0 or rate is not None:
            raise ValueError("random control cannot have a training profile")
    elif not (_positive(seconds) and seconds <= r["elapsed_s"] and _positive(rate)):
        raise ValueError("invalid training profile")


def _panel(study, sampling):
    inputs, info = study["inputs"], study["normalization"]
    train, val = study["train"], study["validation"]
    for split, expected, key in ((train, 512, "train"), (val, 128, "val")):
        if (len(split["lengths"]) != expected or len(split["stages"]) != expected
                or split["selection"] != inputs[key]["selection"]
                or any(type(n) is not int or n < 300 for n in split["lengths"])
                or any(type(s) is not int or not 0 <= s <= 5 for s in split["stages"])):
            raise ValueError("incomplete development cohort")
    if (inputs["queue_regime"] != "proxy offline" or info["train_games"] != 512
            or info["train_index_sha"] != train["selection"] or sha(info) != inputs["stats_sha256"]
            or info["train_rows"] != sum(train["lengths"])):
        raise ValueError("different training statistics")
    for name in ("mu", "sd", "dsd"):
        values = info["stats"][name]
        if (len(values) != 12 or any(type(x) not in (int, float) for x in values)
                or (name != "mu" and min(values) <= 0)):
            raise ValueError("invalid training normalization")

    # These are two independent generators in worker_bindings and encoder_data.
    seed = sampling["eval_seed"]
    rng = np.random.default_rng(seed)
    anchors = [[i, int(f)] for i, n in enumerate(val["lengths"])
               for f in rng.choice(np.arange(135, n - 139, 4), 16, replace=False)]
    if sha(anchors) != inputs["val_anchors"] or sha(study["anchors"]) != inputs["val_anchors"]:
        raise ValueError("different validation anchors")
    draws = np.random.default_rng(seed).choice(sampling["delays"], size=len(anchors),
                                               p=sampling["probabilities"])
    histogram = {str(d): 2 * int((draws == d).sum()) for d in sampling["delays"]}
    return dict(anchors=len(anchors), observations=2 * len(anchors), delays=histogram)


def _draw(lengths, sampling, seed, batch):
    rng = np.random.default_rng(seed)
    low = 15 + sampling["margin"]
    support = np.asarray(lengths, np.int64) - sampling["margin"] - max(sampling["delays"]) - 1 - low
    if (support <= 0).any():
        raise ValueError("empty training support")
    ends = support.cumsum()
    ids = rng.integers(ends[-1], size=batch)
    games = np.searchsorted(ends, ids, side="right")
    frames = low + ids - (ends - support)[games]
    ports = rng.integers(2, size=batch)
    rng.choice((4,), batch)  # draw() selects common support before assigning delays
    delays = rng.choice(sampling["delays"], size=batch, p=sampling["probabilities"])
    return sha([v.tolist() for v in (games, frames, ports, delays)])


def _metrics(values, terms, limit, training):
    rates = {"action_acc", "other_rate", "persistence"}
    expected = terms | rates | {"simultaneous", "total"} if terms else {"code_rms"}
    if training:
        expected.add("grad_norm")
    if (set(values) != expected or any(type(x) not in (int, float) or not math.isfinite(x) or x < 0
                                      for x in values.values())):
        raise ValueError("incomplete or invalid metrics")
    if terms:
        # Logged values are means of weighted losses accumulated in float32.
        if (any(values[k] > 1 for k in rates) or values["simultaneous"] > limit
                or (not training and not float(values["simultaneous"]).is_integer())
                or not math.isclose(values["total"], math.fsum(values[k] for k in terms),
                                    rel_tol=2e-6, abs_tol=1e-8)):
            raise ValueError("inconsistent logged metrics")


def _logs(folder, r, cfg):
    opt = cfg["optimization"]
    total, batch = opt["updates"], opt["batch"]
    profile = r["profile_steps"]
    period = max(1, total // opt["evaluation_count"])
    expected = [i for i in range(1, total + 1)
                if i in (1, total, profile) or i % period == 0 or i % opt["log_period"] == 0]
    if r["control"]:
        expected = [0]
    path = folder / "log.jsonl"
    if path.is_symlink() or not path.is_file():
        raise ValueError("missing matrix log")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != r["log_sha256"]:
        raise ValueError("changed matrix log")
    rows = [json.loads(line, object_pairs_hook=recipes.unique) for line in raw.splitlines()]
    _equal([row["iteration"] for row in rows], expected, "iteration coverage")
    terms = {name for name, value in cfg["weights"].items() if value > 0}
    previous, end = _time(r["started_utc"]), _time(r["finished_utc"])
    elapsed = 0.
    for i, row in zip(expected, rows, strict=True):
        keys = {"step", "iteration", "utc"}
        if i:
            keys.update(("positions_s", "train"))
        if i == total or i % period == 0:
            keys.add("val_a")
        now = _time(row["utc"])
        if (set(row) != keys or type(row["step"]) is not int or row["step"] != i
                or not previous <= now <= end):
            raise ValueError("wrong matrix log coverage or chronology")
        previous = now
        if i:
            speed = row["positions_s"]
            if not _positive(speed) or not elapsed < i * batch / speed <= r["elapsed_s"]:
                raise ValueError("invalid cumulative training speed")
            elapsed = i * batch / speed
            if i == profile and (not math.isclose(elapsed, r["profile_seconds"], rel_tol=1e-8)
                                 or speed != r["first_200_positions_s"]):
                raise ValueError("inconsistent first 200 steps")
            _metrics(row["train"], terms, batch, True)
        if "val_a" in row:
            _metrics(row["val_a"], terms, r["validation"]["observations"], False)


def _verified_files(folder, r):
    tags = {"step_" + str(step): step for step in _STEPS}
    tags["final"] = r["updates"]
    files = r["files"]
    if (set(files) != set(tags) or files["step_0"]["encoder_sha256"] != r["initial_encoder_sha256"]
            or files["final"]["encoder_sha256"] != r["final_encoder_sha256"]):
        raise ValueError("incomplete snapshot set or wrong endpoints")
    # Hold the six verified byte strings. Never reopen a path for deserialization.
    verified = {}
    for tag, step in tags.items():
        f = files[tag]
        path = folder / (tag + ".pt")
        if (f["file"] != path.name or path.is_symlink() or not path.is_file()
                or type(f["step"]) is not int or f["step"] != (0 if r["control"] else step)
                or type(f["bytes"]) is not int or not 0 < f["bytes"] <= 200 * 2**20
                or f["bytes"] != path.stat().st_size):
            raise ValueError("wrong snapshot identity " + tag)
        raw = path.read_bytes()
        if len(raw) != f["bytes"] or hashlib.sha256(raw).hexdigest() != f["sha256"]:
            raise ValueError("wrong snapshot digest " + tag)
        verified[tag] = raw
    return verified


def _state_digests(state, reference, buffers):
    """Recompute probes.weight_digest for both the full model and bare encoder."""
    if not isinstance(state, dict) or set(state) != set(reference):
        raise ValueError("wrong state_dict keys")
    full, encoder = hashlib.sha256(), hashlib.sha256()
    for name in sorted(reference):
        v, target = state[name], reference[name]
        if (type(v) is not torch.Tensor or v.device.type != "cpu" or v.layout != torch.strided
                or v.dtype != target.dtype or v.shape != target.shape or v.requires_grad):
            raise ValueError("wrong state tensor " + name)
        a = v.contiguous().numpy()
        if not np.isfinite(a).all() or (name in buffers and not torch.equal(v, target)):
            raise ValueError("nonfinite tensor or changed buffer " + name)
        data = a.tobytes()
        full.update(canonical([name, str(a.dtype), list(a.shape)]))
        full.update(data)
        if name.startswith("encoder."):
            encoder.update(canonical([name.removeprefix("encoder."), str(a.dtype), list(a.shape)]))
            encoder.update(data)
    return full.hexdigest(), encoder.hexdigest()


def _checkpoints(folder, r, cfg, info):
    verified = _verified_files(folder, r)
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        model = EncoderObjective(cfg, info, device="cpu")
    _equal(r["parameters"], count_modules(model), "module counts")
    reference = model.state_dict()
    buffers = set(dict(model.named_buffers()))
    metadata = dict(schema="dwm-encoder/1", config=recipes.plain(cfg), config_sha256=r["config_sha256"],
                    seed=r["seed"], code_rev=r["code_rev"], latent_dim=model.encoder.latent_dim,
                    rep_dim=model.encoder.rep_dim, train_index_sha=info["train_index_sha"],
                    vocab=info["vocab"], stats=info["stats"], inputs=r["inputs"])
    seen = {}
    for tag in tuple(verified):
        doc = torch.load(io.BytesIO(verified.pop(tag)), map_location="cpu", weights_only=True)
        state = doc.pop("model")
        full, encoder = _state_digests(state, reference, buffers)
        f = r["files"][tag]
        step = f["step"]
        _equal(doc, dict(metadata, step=step, encoder_sha256=encoder), "checkpoint " + tag)
        if f["encoder_sha256"] != encoder or seen.setdefault(step, full) != full:
            raise ValueError("changed encoder or inconsistent state at step " + str(step))


def validate(folder: Path, r, cfg, alias, seed, study, expected_sha, budget_sha, rev) -> None:
    """Validate a matrix run. cfg is the effective, nested recipe, not its source."""
    canonical(r)
    opt, sampling = cfg["optimization"], cfg["sampling"]
    control = alias in ("rnd64", "rnd128")
    total, batch = opt["updates"], opt["batch"]
    if (folder.is_symlink() or not folder.is_dir() or cfg["alias"] != alias or alias not in recipes.VARIANTS
            or type(seed) is not int or seed not in cfg["pilot"]["train_seeds"]
            or cfg["encoder"]["train"] is not (not control) or cfg["device"] != "cuda"
            or type(total) is not int or (total != 0 if control else total not in cfg["pilot"]["common_steps"])
            or opt["checkpoints"] != _STEPS or cfg["pilot"]["steps"] != 200
            or (cfg["training_games"], cfg["validation_games"], sampling["eval_anchors"]) != (512, 128, 16)
            or sampling["eval_seed"] != 20261212 or sampling["delays"] != [4, 6, 12]
            or any(not re.fullmatch("[a-f0-9]{64}", s) for s in (expected_sha, budget_sha, rev))):
        raise ValueError("unapproved matrix recipe or identity")
    expected = dict(schema="dwm-encoder-run/1", mode="matrix", alias=alias, seed=seed, code_rev=rev,
                    argv=_ARGV, config_sha256=sha(recipes.plain(cfg)), source_sha256=expected_sha,
                    budget_sha256=budget_sha, inputs=study["inputs"], train_index_sha=study["train"]["selection"],
                    control=control, updates=total, iterations=total, positions=total * batch,
                    profile_steps=min(200, total), gradient_medians={}, validation=_panel(study, sampling),
                    first_draw=None if control else _draw(study["train"]["lengths"], sampling, seed, batch))
    _equal({k: r[k] for k in expected}, expected, "run identity, sample or validation")
    if (r["initial_encoder_sha256"] == r["final_encoder_sha256"]) != control:
        raise ValueError("unexpected encoder change")
    _environment(r, control)
    _logs(folder, r, cfg)
    _checkpoints(folder, r, cfg, study["normalization"])
