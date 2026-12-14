"""Optional model-parallel execution of independent T-F1-04 field probes.

All matrices must refer to the same ordered training anchors and roles. Only
the minibatch indices and target data are shared. Each returned state works
with field_heads.predict, including after saving it independently on CPU.
"""
from numbers import Integral

import numpy as np
import torch
from torch.nn import functional as F

from . import field_heads


def _fit_group(x, order, y_train, fields, k, head, cfg, states):
    rows, models, width = x.shape
    tasks = len(fields)
    y = torch.stack([torch.as_tensor(y_train[key]).detach() for key in fields]).to(x.device)
    if y.shape != (tasks, rows) or not torch.isfinite(y).all():
        raise ValueError("expected one finite target per training row")
    if k:
        labels = y.long()
        if not ((y == labels) & (labels >= 0) & (labels < k)).all():
            raise ValueError("invalid categorical target")
        y = labels
    else:
        y = y.float()
        center = y.mean(1, keepdim=True)
        scale = y.std(1, correction=0, keepdim=True).clamp_min(1e-6)
        y = (y - center) / scale
        center, scale = center.cpu(), scale.cpu()

    # IndependentAffine replicates a single seeded draw across the leading
    # axis. Its consecutive slices here are (model, field/role), in that order.
    model = field_heads._model(models * tasks, width, k, head, cfg["hidden"], cfg["seed"]).to(x.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    for idx in order:
        # Gather each feature row once. Expand over fields only for this batch.
        xb = x.index_select(0, idx).transpose(0, 1)
        batch = xb[:, None].expand(-1, tasks, -1, -1).flatten(0, 1)
        target = y.index_select(1, idx)
        out = model(batch)
        if k:
            loss = F.cross_entropy(out.flatten(0, 1), target.flatten().repeat(models),
                                   reduction="sum") / idx.numel()
        else:
            error = out[..., 0].view(models, tasks, -1) - target[None]
            loss = error.square().mean(-1).sum()
        # No averaging over tasks or models. AdamW has independent moments
        # per parameter, with the same step count for every slice.
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    if not torch.isfinite(loss):
        raise FloatingPointError("nonfinite final training loss")
    weights = {name: v.cpu() for name, v in model.state_dict().items()}
    if not all(torch.isfinite(v).all() for v in weights.values()):
        raise FloatingPointError("nonfinite fitted probe")
    for i, state in enumerate(states):
        # A view would serialize every other model's backing storage too.
        sl = slice(i * tasks, (i + 1) * tasks)
        group = dict(keys=list(fields), classes=k,
                     state_dict={name: v[sl].clone() for name, v in weights.items()})
        if not k:
            group.update(y_center=center.clone(), y_scale=scale.clone())
        state["groups"].append(group)


def _fit_block(train, keys, shape, y_train, classes, head, cfg):
    rows, width = shape
    x = torch.empty((rows, len(keys), width), device=cfg["device"], dtype=torch.float32)
    states = {}
    for i, key in enumerate(keys):
        features = field_heads._features(train[key])
        # Keep reductions on the input device, exactly as in field_heads.fit.
        center = features.mean(0)
        scale = features.std(0, correction=0).clamp_min(1e-6)
        x[:, i].copy_((features - center) / scale)
        states[key] = dict(schema=field_heads.SCHEMA, head=head, hidden=cfg["hidden"],
                           seed=cfg["seed"], x_center=center.cpu(), x_scale=scale.cpu(), groups=[])
    rng = np.random.default_rng(cfg["seed"])
    order = torch.as_tensor(rng.integers(rows, size=(cfg["steps"], cfg["batch"])), device=x.device)
    for k, fields in field_heads._groups(y_train, classes, cfg["max_tasks_per_group"]):
        _fit_group(x, order, y_train, fields, k, head, cfg, states.values())
    return states


def fit_many(train, y_train, classes, head, cfg):
    """Return {(model, representation): CPU state} for equal-shape [N,W] inputs.

    max_models_per_group (default 4) bounds resident standardized matrices.
    max_tasks_per_group still caps the fields of each cardinality per model.
    A singleton block uses the original fit path.
    """
    limit = cfg.get("max_models_per_group", 4)
    if not train or not isinstance(limit, Integral) or limit < 1:
        raise ValueError("empty matrix set or invalid model group limit")
    if head not in ("linear", "mlp") or min(cfg["steps"], cfg["batch"]) < 1:
        raise ValueError("invalid head or training schedule")
    keys = list(train)
    shape = train[keys[0]].shape
    if len(shape) != 2 or min(shape) < 1 or any(train[key].shape != shape for key in keys):
        raise ValueError("training matrices must share a nonempty [N,W] shape")
    states = {}
    for first in range(0, len(keys), limit):
        block = keys[first:first + limit]
        if len(block) == 1:
            states[block[0]] = field_heads.fit(train[block[0]], y_train, classes, head, cfg)
        else:
            states.update(_fit_block(train, block, shape, y_train, classes, head, cfg))
    return states
