"""R3 §3.9 Philox random tape. A seat is keyed by game identity, never batch position."""
from functools import lru_cache
import hashlib
from numbers import Integral

import numpy as np
from dwm.registry.records import canonical

ROLES = ("policy", "rival", "q", "telemetry")
HEADS = ("buttons", "main_stick", "c_stick", "shoulder", "q_chain", "tele")
SAMPLE_HEADS = HEADS[:2]
_SCALE = 2.0**-53


def integer(value):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or not 0 <= int(value) < 2**64:
        raise ValueError("Philox key component outside uint64")
    return int(value)


@lru_cache(maxsize=256)
def _key(seed, role, head):
    if role not in ROLES or head not in HEADS:
        raise ValueError("unregistered random stream")
    return int.from_bytes(hashlib.sha256(canonical([seed, role, head])).digest()[:16], "little")


def tape_uniform(campaign_seed, game_seed, logical_frame, policy_role, sampling_head, sampling_index):
    """First float64 at the specified 256-bit Philox counter, exactly as in FX-TAPE."""
    key = _key(integer(campaign_seed), policy_role, sampling_head)
    counter = tuple(map(integer, (game_seed, logical_frame, sampling_index, 0)))
    return np.random.Generator(np.random.Philox(key=key, counter=counter)).random()


class Tape:
    """Gather the first word of each four-word block for neighboring game seeds."""

    def __init__(self, campaign_seed, game_seeds, policy_role):
        self.campaign_seed = integer(campaign_seed)
        self.game_seeds = tuple(map(integer, game_seeds))
        if not self.game_seeds:
            raise ValueError("empty tape")
        self.role = policy_role
        self.keys = tuple(_key(self.campaign_seed, self.role, name) for name in SAMPLE_HEADS)
        self.base = min(self.game_seeds)
        self.width = max(self.game_seeds) - self.base + 1
        self.pick = (np.array([s-self.base for s in self.game_seeds],np.intp)
                     if self.width <= 1024 else None)

    def at(self, frames):
        frames = np.asarray(frames)
        if frames.shape != (len(self.game_seeds),) or frames.dtype.kind not in "iu" or np.any(frames < 0):
            raise ValueError("invalid logical frames")
        buffer = np.empty((len(frames), len(self.keys)), dtype=np.float64)
        if self.pick is not None and np.all(frames == frames[0]):
            # Only the low counter word varies. The indexing retains a permutation of seats.
            for i,key in enumerate(self.keys):
                stream = np.random.Philox(key=key, counter=(self.base, int(frames[0]), 0, 0))
                block = stream.random_raw(4*self.width).reshape(-1,4)
                buffer[:,i] = (block[self.pick,0] >> np.uint64(11)).astype(np.float64) * _SCALE
        else:
            for i,(seed,frame) in enumerate(zip(self.game_seeds,frames)):
                buffer[i] = [tape_uniform(self.campaign_seed,seed,frame,self.role,head,0)
                             for head in SAMPLE_HEADS]
        return buffer


def choose(logits, uniforms, temperature):
    """Same float32 softmax as Faynt, with right-open CDF intervals and an FP64 prefix."""
    import torch

    if logits.ndim != 2 or uniforms.shape != logits.shape[:-1] or not 0 < temperature < float("inf"):
        raise ValueError("expected one positive temperature and one uniform per seat")
    p = torch.softmax(logits.float() / temperature, -1)
    # cumsum on CUDA can be disallowed by use_deterministic_algorithms.
    # A host prefix in FP64 has a fixed order on every supported backend.
    probs = p.detach().cpu().numpy()
    if not np.isfinite(probs).all() or not ((uniforms >= 0) & (uniforms < 1)).all():
        raise FloatingPointError("invalid policy distribution or tape value")
    cdf = probs.cumsum(axis=1, dtype=np.float64)
    index = (cdf <= (uniforms * cdf[:,-1])[:,None]).sum(1)
    if np.any(index >= p.shape[1]):
        raise FloatingPointError("empty probability interval")
    return torch.as_tensor(index,dtype=torch.long,device=p.device)
