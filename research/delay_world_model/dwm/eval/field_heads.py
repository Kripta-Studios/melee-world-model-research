"""Reusable T-F1-02 readouts for one encoder, representation and head type.

Features have shape [observations, width]. Targets and predictions use (field,
role) keys. classes[field] is zero for regression or the full vocabulary size.
Only fit sees training targets. Its result can be saved with torch.save and
loaded with weights_only=True for the gym's frozen-readout measurements.
"""
from collections import defaultdict
from numbers import Integral

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .probe_heads import IndependentAffine


SCHEMA = "dwm-field-heads/1"


def _features(x):
    x = torch.as_tensor(x, dtype=torch.float32).detach()
    if x.ndim != 2 or min(x.shape) < 1 or not torch.isfinite(x).all():
        raise ValueError("expected a finite nonempty feature matrix")
    return x


def _model(tasks, width, classes, head, hidden, seed):
    # IndependentAffine copies the same CPU initialization to every task.
    # Rebuilding a fitted model for inference must also preserve caller RNG.
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(seed)
        if head == "linear":
            return IndependentAffine(tasks, width, classes or 1)
        if head == "mlp":
            return nn.Sequential(IndependentAffine(tasks, width, hidden), nn.GELU(),
                                 IndependentAffine(tasks, hidden, classes or 1))
    raise ValueError("unsupported probe head")


def _groups(y_train, classes, limit):
    if not y_train or limit < 1:
        raise ValueError("empty probe set or invalid group limit")
    by_classes = defaultdict(list)
    for key in y_train:
        if not isinstance(key, tuple) or len(key) != 2 or key[0] not in classes:
            raise ValueError("expected (field, role) with a declared cardinality")
        k = classes[key[0]]
        if not isinstance(k, Integral) or k < 0:
            raise ValueError("invalid probe cardinality")
        by_classes[int(k)].append(key)
    for k, keys in by_classes.items():
        for start in range(0, len(keys), limit):
            yield k, keys[start:start + limit]


def _train_group(x, order, y_train, keys, k, head, cfg):
    y = torch.stack([torch.as_tensor(y_train[key]).detach() for key in keys]).to(x.device)
    if y.shape != (len(keys), len(x)) or not torch.isfinite(y).all():
        raise ValueError("expected one finite target per training row")
    group = dict(keys=keys, classes=k)
    if k:
        if not ((y == y.long()) & (y >= 0) & (y < k)).all():
            raise ValueError("invalid categorical target")
        y = y.long()
    else:
        y = y.float()
        center = y.mean(1, keepdim=True)
        scale = y.std(1, correction=0, keepdim=True).clamp_min(1e-6)
        group.update(y_center=center.cpu(), y_scale=scale.cpu())
        y = (y - center) / scale

    model = _model(len(keys), x.shape[1], k, head, cfg["hidden"], cfg["seed"]).to(x.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    for idx in order:
        batch = x.index_select(0, idx).unsqueeze(0).expand(len(keys), -1, -1)
        labels = y.index_select(1, idx)
        out = model(batch)
        # Sum task means. Each independent parameter slice gets exactly its
        # own gradient, regardless of the number of tasks sharing this bmm.
        if k:
            loss = F.cross_entropy(out.flatten(0, 1), labels.reshape(-1), reduction="sum") / idx.numel()
        else:
            loss = (out[..., 0] - labels).square().mean(1).sum()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    if not torch.isfinite(loss):
        raise FloatingPointError("nonfinite final training loss")
    group["state_dict"] = {name: value.cpu() for name, value in model.state_dict().items()}
    if not all(torch.isfinite(v).all() for v in group["state_dict"].values()):
        raise FloatingPointError("nonfinite fitted probe")
    return group


def fit(train, y_train, classes, head, cfg):
    """Fit one independent readout per field and role. Return CPU state only."""
    if head not in ("linear", "mlp") or min(cfg["steps"], cfg["batch"]) < 1:
        raise ValueError("invalid head or training schedule")
    train = _features(train)
    center = train.mean(0)
    scale = train.std(0, correction=0).clamp_min(1e-6)
    x = ((train - center) / scale).to(cfg["device"])
    rng = np.random.default_rng(cfg["seed"])
    order = torch.as_tensor(rng.integers(len(x), size=(cfg["steps"], cfg["batch"])), device=x.device)
    groups = [_train_group(x, order, y_train, keys, k, head, cfg)
              for k, keys in _groups(y_train, classes, cfg["max_tasks_per_group"])]
    return dict(schema=SCHEMA, head=head, hidden=cfg["hidden"], seed=cfg["seed"],
                x_center=center.cpu(), x_scale=scale.cpu(), groups=groups)


@torch.no_grad()
def predict(state, valid, device="cpu", *, logits=False):
    """Return NumPy [N] physical values and [N,C] probabilities or logits."""
    valid = _features(valid)
    if (state["schema"] != SCHEMA or not state["groups"] or
            state["x_center"].shape != (valid.shape[1],) or
            state["x_scale"].shape != state["x_center"].shape):
        raise ValueError("incompatible probe state or feature width")
    x = ((valid - state["x_center"].to(valid.device)) / state["x_scale"].to(valid.device)).to(device)
    result = {}
    for group in state["groups"]:
        keys, k = group["keys"], group["classes"]
        model = _model(len(keys), x.shape[1], k, state["head"], state["hidden"], state["seed"])
        model.load_state_dict(group["state_dict"], strict=True)
        model.to(x.device).eval()
        raw = torch.cat([model(part[None].expand(len(keys), -1, -1)) for part in x.split(512)], 1)
        if k:
            values = raw if logits else raw.softmax(-1)
        else:
            values = raw[..., 0] * group["y_scale"].to(x.device) + group["y_center"].to(x.device)
        if not torch.isfinite(values).all():
            raise FloatingPointError("nonfinite probe predictions")
        for key, pred in zip(keys, values.float().cpu().numpy()):
            if key in result:
                raise ValueError("duplicate probe key")
            result[key] = pred
    return result


def fit_predict(train, valid, y_train, classes, head, cfg):
    """Return (predictions, reusable state) without receiving validation labels."""
    state = fit(train, y_train, classes, head, cfg)
    return predict(state, valid, device=cfg["device"]), state
