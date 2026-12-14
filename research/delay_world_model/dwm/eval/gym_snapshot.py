"""Frozen endpoints and native one-step predictors for the F1 replay gym."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import torch

from dwm.data import leak
from dwm.eval import gym_inputs, matrix_probes, probes
from dwm.registry.records import file_sha
from dwm.train import recipes


def snapshot(manifest, info, name, step):
    entry = manifest["runs"][name]
    which = "final" if step == "final" else "step_"+step
    enc = matrix_probes.encoder(name, entry, info, manifest["inputs"], manifest["code_rev"], which)
    product = entry["snapshots"][which]
    path = Path(entry["directory"])/product["file"]
    if path.is_symlink() or file_sha(path) != product["sha256"]:
        raise ValueError("unapproved snapshot")
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    cfg = recipes.unflatten(ckpt["config"])
    weights = {k.removeprefix("predictor."): v for k, v in ckpt["model"].items() if k.startswith("predictor.")}
    if bool(cfg["weights"]["latent"]) != bool(weights):
        raise ValueError("predictor availability differs from recipe")
    if not weights:
        return enc, None
    d, c, k = enc.module.rep_dim, cfg["heads"], cfg["horizon"]["latent"]
    if k != (4 if name == "inv_k4_s0" else 1):
        raise ValueError("unexpected native horizon")
    md = leak.e1_module("models")
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(0)
        model = md.LW.ARPredictor(num_frames=1, depth=c["ar_depth"], heads=c["ar_heads"],
                mlp_dim=c["ar_width"], input_dim=d, hidden_dim=d, output_dim=d,
                dim_head=d//c["ar_heads"])
    model.load_state_dict(weights, strict=True)
    model.requires_grad_(False).eval()
    return enc, dict(horizon=k, module=model, sha256=probes.weight_digest(model))


@torch.no_grad()
def encode(endpoint, rows, stages, device, batch):
    """Match the encoder, endpoint and batch size of the frozen T-F1-04 probes."""
    if (len(rows) != len(stages) or rows.shape[1:] != (16, 2, 61) or
            rows.dtype != np.float32 or stages.shape != (len(rows),) or not len(rows)):
        raise ValueError("a complete causal endpoint is required")
    pair = [], []
    for left in range(0, len(rows), batch):
        part = slice(left, left+batch)
        x = torch.from_numpy(np.ascontiguousarray(rows[part])).to(device)
        stage = torch.from_numpy(stages[part]).long().to(device)
        outputs = endpoint.encode(x, stage)
        for out, slot in zip(outputs, pair, strict=True):
            if out.ndim != 2 or len(out) != len(x):
                raise ValueError("unaligned representation")
            slot.append(out.float().cpu().numpy())
    results = tuple(np.concatenate(s) for s in pair)
    if not all(np.isfinite(v).all() for v in results):
        raise FloatingPointError("nonfinite endpoint")
    return results


def features(endpoint, train, valid, device, batch):
    endpoint.module.to(device)
    try:
        # Each future window is encoded as an observed target. Only x[0] and
        # y[0] are given to the transition at prediction time.
        def all_horizons(data):
            return {h: encode(endpoint, data["rows"][:, h:h+16], data["stage"], device, batch)
                    for h in gym_inputs.HORIZONS}
        x = all_horizons(train)
        y = all_horizons(valid)
        changed = {key: encode(endpoint, rows, valid["stage"], device, batch)
                   for key, rows in gym_inputs.perturbed(valid["rows"][:, :16])}
    finally:
        endpoint.module.to("cpu")
    if probes.weight_digest(endpoint.module) != endpoint.details["encoder_sha256"]:
        raise ValueError("encoder mutated during the gym")
    return x, y, changed


@torch.no_grad()
def forecast(predictor, source, device, batch):
    """Only z at the anchor is available, with the original null conditioning."""
    if predictor is None:
        return None
    model = predictor["module"].to(device)
    try:
        result = []
        for left in range(0, len(source), batch):
            z = torch.from_numpy(source[left:left+batch]).to(device)[:, None]
            raw = model(z, torch.zeros_like(z))[:, 0]
            result.append(raw.float().cpu().numpy())
        pred = np.concatenate(result)
    finally:
        model.cpu()
    if (pred.shape != source.shape or not np.isfinite(pred).all() or
            probes.weight_digest(model) != predictor["sha256"]):
        raise ValueError("invalid native prediction")
    return dict(raw=pred, horizon=predictor["horizon"])


def verify_points(axes, name, rep, d):
    """Cross-check the unperturbed final readout against the independent T104 report."""
    count = 0
    for head, metrics in axes["information"].items():
        for label, scores in metrics.items():
            field, role = label.split("/")
            key = "/".join([name, rep, head, role, field])
            baseline = d["table"][key]["scores"]
            if scores["n"] != 4096 or set(scores) != set(baseline) | {"n"}:
                raise ValueError("different field inventory")
            for metric, reference in baseline.items():
                a, b = scores[metric], reference["value"]
                if a is None or b is None:
                    if a is not b:
                        raise ValueError("missing final metric")
                elif not np.isclose(a, b, atol=1e-6, rtol=1e-6):
                    raise ValueError(f"{key} {metric} differs from T-F1-04 ({a} vs {b})")
            count += 1
    if count != 60:
        raise ValueError("incomplete final readouts")
    return count


def axes(endpoint, predictor, readouts, train, valid, d, policy, protocol):
    from dwm.eval import gym_axes
    cfg = d["design"]
    device = protocol["device"]
    batch = cfg["encoder_batch"]
    buttons, sticks = policy
    columns = tuple(leak.authority().CONT)
    name = endpoint.name
    digest = endpoint.details["encoder_sha256"]
    x, y, changed = features(endpoint, train, valid, device, batch)
    native = forecast(predictor, y[0][1], device, batch)
    representations, receipts = {}, {}
    for i, rep in enumerate(cfg["representations"]):
        subset = lambda data: {k: v[i] for k, v in data.items()}
        heads, sources = {}, {}
        for head in cfg["heads"]:
            heads[head], sources[head] = readouts.get(name, rep, head, digest)
        axes = gym_axes.measure(train, valid, subset(x), subset(y), subset(changed), heads,
                                buttons, sticks, columns, device, native=native if rep == "z_post" else None)
        if digest == d["models"][name]["encoder_sha256"]:
            verify_points(axes, name, rep, d)
        representations[rep] = axes
        receipts[rep] = sources
    return dict(representations=representations, readouts=receipts)


def identity(endpoint, predictor, d):
    """Training endpoints and predictors are identified independently.

    Matching random weights fitted on different devices are kept separate.
    No cross-step pooling of scores, models or normalizers is performed.
    """
    digest = endpoint.details["encoder_sha256"]
    final = d["models"][endpoint.name]["encoder_sha256"] == digest
    return dict(encoder_sha256=digest, kind=endpoint.details["kind"],
                original=endpoint.name if final else None,
                predictor_sha256=None if predictor is None else predictor["sha256"],
                horizon=None if predictor is None else predictor["horizon"])
