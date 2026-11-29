"""Causal controller paths and metrics for the persistence adapter."""
from __future__ import annotations

import hashlib
from typing import Dict, Iterable, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from meleebot import features as fe
from meleebot.model import HEADS


def physical_old_pad(batch: dict[str, torch.Tensor], centers: np.ndarray) -> dict[str, torch.Tensor]:
    """Quantize the observed physical pad at t into the checkpoint's four heads."""
    own = batch["num"][..., 2 * fe.PLAYER_NUM:2 * fe.PLAYER_NUM + fe.PAD_NUM].cpu().numpy()
    triggers = own[..., 4:6] * 140
    shoulder = (triggers.max(-1) >= 43).astype(np.int64) + (triggers.max(-1) >= 130)
    cs = own[..., 2:4]
    angle = np.round(np.arctan2(cs[..., 1], cs[..., 0]) / (np.pi / 4)).astype(np.int64) % 8
    cstick = np.where(np.hypot(cs[..., 0], cs[..., 1]) > .5, angle + 1, 0)
    xy = own[..., :2] * 80
    stick = ((xy[..., None, :] - centers) ** 2).sum(-1).argmin(-1)
    z = own[..., 6:14] > .5
    buttons = (z[..., 0].astype(np.int64) | (z[..., 1].astype(np.int64) << 1)
               | (z[..., 4].astype(np.int64) << 2) | ((z[..., 2] | z[..., 3]).astype(np.int64) << 3)
               | ((z[..., 5] | z[..., 6]).astype(np.int64) << 4))
    return dict(zip(HEADS, map(torch.from_numpy, (shoulder, cstick, stick, buttons))))


@torch.inference_mode()
def causal_paths(model, batch: dict[str, torch.Tensor], old: dict[str, torch.Tensor]):
    """Return greedy BC path, log p(greedy), and log p(old), with causal head conditioning."""
    trunk = model.trunk(batch)
    greedy_h, old_h = trunk, trunk
    greedy, logp_g, logp_old = {}, torch.zeros(trunk.shape[:2], device=trunk.device), torch.zeros(trunk.shape[:2], device=trunk.device)
    for i, name in enumerate(HEADS):
        gl = model.out[i](greedy_h).float()
        ol = model.out[i](old_h).float()
        choice = gl.argmax(-1)
        greedy[name] = choice
        logp_g += F.log_softmax(gl, -1).gather(-1, choice[..., None]).squeeze(-1)
        old_value = old[name].to(trunk.device)
        logp_old += F.log_softmax(ol, -1).gather(-1, old_value[..., None]).squeeze(-1)
        if i < len(model.given):
            greedy_h = greedy_h + model.given[i](choice)
            old_h = old_h + model.given[i](old_value)
    return greedy, logp_g - logp_old


def joint_equal(a: dict[str, torch.Tensor], b: dict[str, torch.Tensor]) -> torch.Tensor:
    result = torch.ones_like(next(iter(a.values())), dtype=torch.bool)
    for name in HEADS:
        result &= a[name].to(result.device) == b[name].to(result.device)
    return result


def choose(old, candidate, score: torch.Tensor, tau: float):
    different = ~joint_equal(old, candidate)
    switch = different.to(score.device) & (score >= tau)
    output = {h: torch.where(switch, candidate[h], old[h].to(score.device)) for h in HEADS}
    return output, switch


def target_hash(batch: dict[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for name in HEADS:
        digest.update(batch[name].cpu().numpy().tobytes())
    return digest.hexdigest()


def flatten_train_record(old, candidate, target, score):
    old_ok = joint_equal(old, target).cpu().numpy().reshape(-1)
    candidate_ok = joint_equal(candidate, target).cpu().numpy().reshape(-1)
    different = (~joint_equal(old, candidate)).cpu().numpy().reshape(-1)
    return score.cpu().numpy().reshape(-1)[different], (candidate_ok.astype(np.int8) - old_ok.astype(np.int8))[different]

