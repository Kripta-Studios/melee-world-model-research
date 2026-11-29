"""Causal autoregressive decoders for the own-Fox controller heads."""
from __future__ import annotations

from dataclasses import dataclass
import torch
import torch.nn.functional as F

HEADS = ("shoulder", "cstick", "stick", "buttons")


@dataclass(frozen=True)
class Proposal:
    action: dict[str, int]
    logp: float


def action_key(action: dict[str, int]) -> tuple[int, ...]:
    return tuple(int(action[h]) for h in HEADS)


def _truncated_probs(logits: torch.Tensor, temperature: float, top_p: float) -> tuple[torch.Tensor, torch.Tensor]:
    if temperature <= 0 or not 0 < top_p <= 1:
        raise ValueError("temperature must be positive and top_p in (0, 1]")
    logp = F.log_softmax(logits.float() / temperature, -1)
    probs = logp.exp()
    if top_p < 1:
        sorted_p, order = probs.sort(descending=True)
        remove = sorted_p.cumsum(-1) - sorted_p >= top_p
        sorted_p = sorted_p.masked_fill(remove, 0)
        probs = torch.zeros_like(probs).scatter(0, order, sorted_p)
        probs /= probs.sum()
    return probs, logp


@torch.inference_mode()
def sample_proposal(model, hidden: torch.Tensor, generator: torch.Generator,
                    temperature: float = 1.0, top_p: float = 1.0) -> Proposal:
    """Sample the four heads in model order and return the joint model log-p."""
    action, score, h = {}, 0.0, hidden
    for i, name in enumerate(HEADS):
        logits = model.out[i](h[None])[0]
        probs, model_logp = _truncated_probs(logits, temperature, top_p)
        value = int(torch.multinomial(probs, 1, generator=generator).item())
        action[name] = value
        score += float(model_logp[value])
        if i < len(model.given):
            h = h + model.given[i](torch.as_tensor(value, device=h.device))
    return Proposal(action, score)


@torch.inference_mode()
def decode(model, hidden: torch.Tensor, generator: torch.Generator, arm: str,
           previous: dict[str, int] | None, k: int = 4, change_bonus: float = 0.35,
           switch_margin: float = 0.5) -> tuple[Proposal, dict]:
    """Decode causally; conservative ranking may keep proposal zero unchanged."""
    if arm == "baseline":
        p = sample_proposal(model, hidden, generator)
        return p, {"proposals": 1, "selected": 0, "intervened": False}
    if arm == "top_p":
        p = sample_proposal(model, hidden, generator, temperature=0.85, top_p=0.92)
        return p, {"proposals": 1, "selected": 0, "intervened": False}
    if arm != "change_ranked" or k < 2:
        raise ValueError(f"unsupported arm/config: {arm}, k={k}")
    proposals = [sample_proposal(model, hidden, generator) for _ in range(k)]
    if previous is None:
        return proposals[0], {"proposals": k, "selected": 0, "intervened": False}
    old = action_key(previous)
    scores = [p.logp + change_bonus * sum(a != b for a, b in zip(action_key(p.action), old))
              for p in proposals]
    best = max(range(k), key=lambda i: (scores[i], -i))
    # Proposal zero is the matched upstream sample. Do not switch on a tie or a
    # tiny shaped-score difference.
    selected = best if best and scores[best] >= scores[0] + switch_margin else 0
    return proposals[selected], {"proposals": k, "selected": selected,
                                 "intervened": selected != 0,
                                 "score_margin": scores[selected] - scores[0]}


@torch.inference_mode()
def decode_contact(model, hidden: torch.Tensor, generator: torch.Generator,
                   previous: dict[str, int] | None, centers, dx: float, dy: float,
                   press_phase: bool, k: int = 8) -> tuple[Proposal, dict, bool]:
    """Causal approach then alternating attack press/release candidate ranking."""
    proposals = [sample_proposal(model, hidden, generator) for _ in range(k)]
    close = abs(dx) <= 18 and abs(dy) <= 12
    direction = 1.0 if dx >= 0 else -1.0
    scores = []
    for p in proposals:
        if close:
            attack = bool(int(p.action["buttons"]) & 0b00011 or int(p.action["cstick"]) != 0)
            desired = attack if press_phase else not attack
            shaped = 1.25 * int(desired)
        else:
            stick_x = float(centers[int(p.action["stick"])][0]) / 80.0
            shaped = 0.9 * direction * stick_x
        scores.append(p.logp + shaped)
    best = max(range(k), key=lambda i: (scores[i], -i))
    selected = best if best and scores[best] >= scores[0] + 0.25 else 0
    next_phase = (not press_phase) if close else True
    return proposals[selected], {"proposals": k, "selected": selected,
                                 "intervened": selected != 0, "close": close,
                                 "press_phase": press_phase,
                                 "score_margin": scores[selected] - scores[0]}, next_phase
