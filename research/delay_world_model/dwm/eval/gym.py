"""T-F1-06. Five separate diagnostic axes at every prescribed replay checkpoint."""
from __future__ import annotations

import argparse
from pathlib import Path
import os
import resource
import time
import numpy as np
import torch

from dwm.data import mirror
from dwm.eval import gym_faynt, gym_geometry, gym_inputs, gym_future, gym_snapshot, panels, probes
from dwm.registry import access, runtime
from dwm.registry.records import append, code_revision, file_sha, sha, utc
from dwm.train import gym_provider, matrix_source, pilot, recipes


DESIGN = "9755a598db67f3ab5f71792762aa8cc71633a177dbde563b33e60dd81f7c37ec"
STEPS = ("0", "500", "1000", "2000", "4000", "final")


def protocol():
    path = Path(os.environ["DWM"])/"configs/gym_F1.json"
    cfg = recipes.parse(path)
    if (path.is_symlink() or sha(cfg) != DESIGN or tuple(cfg["steps"]) != STEPS
            or tuple(cfg["horizons"]) != gym_future.HORIZONS or gym_inputs.HORIZONS != (0, *gym_future.HORIZONS)
            or cfg["ridge"] != gym_future.RIDGE or cfg["noise"] != gym_geometry.NOISE_FRACTION):
        raise ValueError("unapproved gym design")
    return cfg


def setup(runs, dists, steps, out):
    if (tuple(dists) != ("replays",) or tuple(steps) != STEPS):
        raise ValueError("use the complete F1 replay schedule")
    exp = Path(os.environ["DWM_EXP"])/"F1"
    if (runs.is_symlink() or runs.resolve() != (exp/"runs.json").resolve()
            or out.is_symlink() or out.resolve() != (exp/"gym.json").resolve()):
        raise ValueError("unexpected gym location")
    access.check_phase("F1")
    if not access.done("T-F1-04"):
        raise ValueError("missing matrix")
    runtime.preflight()
    cfg = protocol()
    torch.set_num_threads(cfg["workers"])
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    if not torch.cuda.is_available():
        raise ValueError("measured gym device unavailable")
    return exp, cfg


def read_panels(catalog, info, d):
    with mirror.load("rpar_train", catalog=catalog) as train:
        a = gym_inputs.panel(train, d["design"], info)
    with mirror.load("val_a", catalog=catalog, limit=128) as valid:
        b = gym_inputs.panel(valid, d["design"], info)
    for panel, key in ((a, "train"), (b, "validation")):
        if panel["classes"] != d["classes"] or panel["meta"] != d[key]:
            raise ValueError("gym panel differs from paired probes")
    return a, b


def endpoints(m, info, catalog, d):
    official = Path(os.environ["DWM_CKPT"])/"l0/w1l_actions_s1.pt"
    for enc in probes.l0_encoders(official, catalog, d["design"]):
        yield enc, None, "final", enc.details["checkpoint_sha256"], enc.details["step"]
    for name in sorted(m["runs"]):
        for step in STEPS:
            enc, predictor = gym_snapshot.snapshot(m, info, name, step)
            yield enc, predictor, step, enc.details["checkpoint_sha256"], enc.details["step"]


def context(revision, d, cfg, provider):
    return dict(schema="dwm-gym-binding/1", runs_sha256=panels.RUNS, probes_sha256=panels.PROBES,
                readouts_sha256=panels.HEADS, provider_sha256=file_sha(provider), code_rev=revision,
                protocol_sha256=sha(cfg), device=torch.cuda.get_device_name(), torch=str(torch.__version__),
                numpy=np.__version__, train=d["train"]["anchor_manifest_sha256"],
                validation=d["validation"]["anchor_manifest_sha256"])


def measure_one(cache, ctx, enc, native, ro, train, valid, d, policy, cfg):
    identity = gym_snapshot.identity(enc, native, d)
    key = sha(dict(context=ctx, identity=identity))
    file = cache/(key+".json")
    if file.exists():
        doc = matrix_source.sealed(file)
        if doc["context"] != ctx or doc["identity"] != identity:
            raise ValueError("stale gym entry")
        return doc["result"], key, True
    start = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    result = gym_snapshot.axes(enc, native, ro, train, valid, d, policy, cfg)
    torch.cuda.synchronize()
    seconds = time.monotonic()-start
    stats = dict(elapsed=seconds, max_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                 allocated_bytes=torch.cuda.max_memory_allocated(), reserved_bytes=torch.cuda.max_memory_reserved())
    doc = dict(schema="dwm-gym-entry/1", identity=identity, context=ctx, result=result, measured=stats)
    pilot.sealed(file, doc)
    append(access.registry()/"compute_log.jsonl", dict(schema="dwm-compute/1", phase="F1", mode="gym_replays",
           utc=utc(), context_sha256=sha(ctx), alias=enc.name, seed=enc.details["seed"],
           encoder_sha256=identity["encoder_sha256"], gpu_h=seconds/3600., seconds=seconds, farm_h=0.,
           games=0, frames=0, runpod_usd=0, output=str(file), success=True, **stats))
    print("measured", enc.name, enc.details["step"], round(seconds, 3), stats["max_rss_bytes"],
          stats["allocated_bytes"], flush=True)
    return result, key, False


def campaign(runs, dists, steps, out):
    from dwm.eval.gym_schema import validate

    exp, cfg = setup(runs, dists, steps, out)
    revision = code_revision()
    m, d, h, catalog, info = panels.checked(runs)
    provider = exp/"gym_provider.json"
    readouts = gym_provider.Readouts(h, provider)
    ctx = context(revision, d, cfg, provider)
    if out.exists():
        old = matrix_source.sealed(out)
        if old["context"] != ctx:
            raise ValueError("a sealed gym study exists for different inputs")
        validate(old)
        print("verified", out.name, sha(old), flush=True)
        return
    cache = Path(os.environ["DWM_CKPT"])/"gym"/sha(ctx)
    if cache.resolve() != Path(os.environ["G"]).resolve()/"dwm-ckpt/gym"/sha(ctx):
        raise ValueError("unapproved cache location")
    cache.mkdir(parents=True, exist_ok=True)
    train, valid = read_panels(catalog, info, d)
    print("verified", sha(ctx), len(train["games"]), len(valid["games"]), flush=True)
    start = time.monotonic()
    b, s, policy = gym_faynt.decisions(valid["rows"][:, :16], valid["external"], valid["frames"], cfg["device"])
    seconds = time.monotonic()-start
    if b.shape != (4096, 728) or s.shape != (4096, 85):
        raise ValueError("incomplete policy reference")
    from hashlib import sha256
    policy["probability_sha256"] = [sha256(a.tobytes()).hexdigest() for a in (b, s)]
    append(access.registry()/"compute_log.jsonl", dict(schema="dwm-compute/1", phase="F1", mode="gym_faynt",
        utc=utc(), context_sha256=sha(ctx), seconds=seconds, gpu_h=seconds/3600, farm_h=0., games=0,
        frames=0, runpod_usd=0, success=True, output=str(out)))
    print("verified policy", policy["weights_sha256"], policy["anchors"], round(seconds, 3), flush=True)
    binding = dict(ctx, policy_sha256=sha(policy))
    measurements = {}
    seen = set()
    for enc, native, step, digest, measured_step in endpoints(m, info, catalog, d):
        if (step == "final" and enc.details["encoder_sha256"] != h["context"]["model_sha256"][enc.name]):
            raise ValueError("unrecognized final encoder")
        if (enc.name, step) in seen:
            raise ValueError("duplicate evaluation")
        result, key, reused = measure_one(cache, binding, enc, native, readouts, train, valid, d, (b, s), cfg)
        seen.add((enc.name, step))
        measurements.setdefault(enc.name, {})[step] = dict(
            encoder_sha256=enc.details["encoder_sha256"], checkpoint_sha256=digest, data_step=measured_step,
            config_sha256=enc.details["config_sha256"], seed=enc.details["seed"],
            predictor_sha256=native["sha256"] if native else None, evaluation_key=key, **result)
        print("progress", len(seen), 98, enc.name, step, "reused" if reused else "computed", flush=True)
    if (len(seen) != 98 or code_revision() != revision or file_sha(runs) != panels.RUNS
            or file_sha(exp/"probes.json") != panels.PROBES or file_sha(provider) != ctx["provider_sha256"]):
        raise ValueError("incomplete results or different revision")
    human = dict(status="done", measurements=measurements, train=train["meta"],
                 validation=valid["meta"], policy=policy, protocol=cfg)
    doc = dict(schema="dwm-gym/1", phase="F1", code_rev=revision, context=ctx,
               distributions=dict(replays=human, simtraj=dict(status="pending", task="T-F2-06"),
                                  bank=dict(status="pending", task="T-F2-06")))
    validate(doc)
    print("verified", out.name, pilot.sealed(out, doc), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", required=True, type=Path)
    parser.add_argument("--dists", required=True, type=lambda s: s.split(","))
    parser.add_argument("--steps", required=True, type=lambda s: s.split(","))
    parser.add_argument("--out", required=True, type=Path)
    campaign(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
