"""Tiny in-game wrapper for the frozen persistence decision rule.

The caller supplies the same one-token batch and RoPE caches used by
``Policy.step``, plus the quantized controller actually sent last frame.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from meleebot.model import HEADS


class CausalPersistenceAdapter:
    def __init__(self, tau: float):
        self.tau = float(tau)

    @torch.inference_mode()
    def step(self, model, batch, pos: int, caches, old: dict[str, torch.Tensor]):
        h = model.trunk(batch, torch.as_tensor([pos], device=batch["num"].device), caches)[:, -1]
        new_h, old_h = h, h
        new, score = {}, torch.zeros(len(h), device=h.device)
        for i, name in enumerate(HEADS):
            new_logits = model.out[i](new_h).float()
            old_logits = model.out[i](old_h).float()
            candidate = new_logits.argmax(-1)
            previous = old[name].to(h.device)
            score += (F.log_softmax(new_logits, -1).gather(1, candidate[:, None])[:, 0]
                      - F.log_softmax(old_logits, -1).gather(1, previous[:, None])[:, 0])
            new[name] = candidate
            if i < len(model.given):
                new_h = new_h + model.given[i](candidate)
                old_h = old_h + model.given[i](previous)
        different = torch.zeros(len(h), dtype=torch.bool, device=h.device)
        for name in HEADS:
            different |= new[name] != old[name].to(h.device)
        switch = different & (score >= self.tau)
        return {name: torch.where(switch, new[name], old[name].to(h.device)) for name in HEADS}

