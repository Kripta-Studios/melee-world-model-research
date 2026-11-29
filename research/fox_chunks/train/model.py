"""Matched causal Fox policy with eight physical-controller output slots."""
from __future__ import annotations

from dataclasses import asdict
import torch
import torch.nn as nn
import torch.nn.functional as F

from meleebot import features as fe
from meleebot.model import Config, HEADS, Policy

HORIZONS = 8
SIZES = (fe.N_SHOULDER, fe.N_CSTICK, 40, fe.N_BUTTONS)


def _head(width: int, size: int) -> nn.Module:
    return nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.GELU(), nn.Linear(width, size))


class ChunkPolicy(nn.Module):
    """One causal trunk and eight identically shaped autoregressive controllers."""

    def __init__(self, config: Config, horizons: int = HORIZONS):
        super().__init__()
        self.config, self.horizons = config, horizons
        self.trunk_model = Policy(config)
        # The stock controller heads are removed so every trainable parameter is
        # used identically by both arms.
        del self.trunk_model.out
        del self.trunk_model.given
        self.out = nn.ModuleList(nn.ModuleList(_head(config.width, n) for n in SIZES)
                                 for _ in range(horizons))
        self.given = nn.ModuleList(nn.ModuleList(nn.Embedding(n, config.width) for n in SIZES[:-1])
                                   for _ in range(horizons))

    @property
    def stick_centers(self):
        return self.trunk_model.stick_centers

    def hidden(self, batch):
        return self.trunk_model.trunk(batch)

    def forward(self, batch):
        base, all_logits = self.hidden(batch), []
        for horizon in range(self.horizons):
            h, logits = base, []
            for i, name in enumerate(HEADS):
                logits.append(self.out[horizon][i](h))
                if i < 3:
                    h = h + self.given[horizon][i](batch[f"target_{name}"][..., horizon])
            all_logits.append(logits)
        return all_logits

    @torch.inference_mode()
    def greedy_plan_from_hidden(self, hidden):
        plans, confidences = [], []
        for horizon in range(self.horizons):
            h, choices, conf = hidden, [], []
            for i in range(4):
                logits = self.out[horizon][i](h).float()
                prob = F.softmax(logits, -1)
                choice = logits.argmax(-1)
                choices.append(choice)
                conf.append(prob.gather(-1, choice[..., None]).squeeze(-1))
                if i < 3:
                    h = h + self.given[horizon][i](choice)
            plans.append(torch.stack(choices, -1))
            confidences.append(torch.stack(conf, -1).mean(-1))
        return torch.stack(plans, -2), torch.stack(confidences, -1)


def save_checkpoint(path, model: ChunkPolicy, extra: dict):
    torch.save({"schema": "fox_chunks_checkpoint_v1", "config": asdict(model.config),
                "horizons": model.horizons, "state": model.state_dict(), **extra}, path)


def load_checkpoint(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    model = ChunkPolicy(Config(**ck["config"]), ck["horizons"]).to(device)
    model.load_state_dict(ck["state"])
    return model.eval(), ck

