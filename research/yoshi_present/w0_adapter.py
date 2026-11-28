"""Causal h=1 adapter for the frozen E1 W0-S Direct checkpoint.

This module does not run the farm.  It prepares the deployment-equivalent
input and returns only the rival coordinates that the W0 arm is allowed to
replace in Faynt's observation.
"""
from __future__ import annotations

import hashlib
import json
import sys
from collections import deque
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
E1 = ROOT / "pilot" / "e1"
if str(E1) not in sys.path:
    sys.path.insert(0, str(E1))


VARIANT = "present_persist"
HORIZON = 1
POLICY_MASK = ("p1.x", "p1.y")


def stack_stream_histories(streams, stream_ids, hist: int) -> np.ndarray:
    """Independently materialize a batch from ordered per-stream deques."""
    rows = []
    for stream_id in stream_ids:
        q = streams.get(stream_id)
        if q is None or len(q) != int(hist):
            raise RuntimeError(f"stream {stream_id!r} has no complete {hist}-frame history")
        rows.append(np.stack(tuple(q)).astype(np.float32, copy=True))
    return np.stack(rows)


def sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def causal_h1_controls(own_f1, opponent_f, h_max: int) -> np.ndarray:
    """Build [h_max, 2, 15] without consulting opponent state/control at F+1.

    The h=1 GRU output can read only step zero.  Later positions are zeroed so
    an accidental change to a later realized controller cannot enter this arm.
    """
    own = np.asarray(own_f1, np.float32)
    opp = np.asarray(opponent_f, np.float32)
    if own.shape != (14,) or opp.shape != (14,):
        raise ValueError(f"expected two ctrl14 vectors, got {own.shape} and {opp.shape}")
    if h_max < 1:
        raise ValueError("h_max must include h=1")
    out = np.zeros((int(h_max), 2, 15), np.float32)
    out[0, 0, :14], out[0, 1, :14] = own, opp
    out[0, :, 14] = 1.0
    return out


def flatten(value, prefix="") -> dict:
    if hasattr(value, "_fields"):
        out = {}
        for name, child in zip(value._fields, value):
            out.update(flatten(child, f"{prefix}{name}."))
        return out
    return {prefix[:-1]: value}


def replace_rival_xy(game, x: float, y: float):
    """Return a structural copy whose only changed leaves may be p1.x/y."""
    out = game._replace(p1=game.p1._replace(x=float(x), y=float(y)))
    before, after = flatten(game), flatten(out)
    changed = {k for k in before if before[k] != after[k]}
    if not changed.issubset(set(POLICY_MASK)):
        raise AssertionError(f"W0 intervention escaped x/y mask: {sorted(changed)}")
    return out


def stage_index(stage_external: int) -> int:
    import e1common as E
    try:
        return E.STAGES.index(int(stage_external))
    except ValueError as exc:
        raise ValueError(f"unsupported external stage id: {stage_external}") from exc


class DirectH1Predictor:
    """Frozen CPU W0-S Direct h=1 predictor with a per-stream causal history."""

    def __init__(self, checkpoint: str | Path, vocab_json: str | Path, threads: int = 2):
        import torch
        import data as DT
        import train as TR

        torch.set_num_threads(int(threads))
        ck = torch.load(str(checkpoint), map_location="cpu", weights_only=False)
        cfg = dict(ck["config"])
        if cfg.get("arm") != "w0s_direct":
            raise ValueError(f"not W0SDirect: {cfg.get('arm')}")
        with Path(vocab_json).open(encoding="utf-8") as fh:
            vocab = DT.Vocab(json.load(fh), device="cpu")
        args = SimpleNamespace(**cfg)
        model = TR.build_model(args, vocab, torch.zeros(12), torch.ones(12), torch.ones(12),
                               torch.ones(len(args.offsets), 12))
        model.load_state_dict(ck["model"], strict=True)
        model.eval()
        if HORIZON not in model.offsets:
            raise ValueError(f"checkpoint lacks h=1: offsets={model.offsets}")
        self.checkpoint = Path(checkpoint)
        self.checkpoint_sha256 = sha256(checkpoint)
        self.step = int(ck["step"])
        self.cfg, self.vocab, self.model = cfg, vocab, model
        self.hist = int(cfg["hist"])
        self.streams: dict[object, deque[np.ndarray]] = {}

    def reset(self, stream_id) -> None:
        self.streams.pop(stream_id, None)

    def push(self, stream_id, row) -> bool:
        row = np.asarray(row, np.float32)
        if row.shape != (2, 33):
            raise ValueError(f"expected row [2,33], got {row.shape}")
        q = self.streams.setdefault(stream_id, deque(maxlen=self.hist))
        q.append(row.copy())
        return len(q) == self.hist

    def predict(self, stream_id, own_f1, opponent_f, stage_external: int) -> tuple[float, float]:
        import torch

        q = self.streams.get(stream_id)
        if q is None or len(q) != self.hist:
            raise RuntimeError(f"stream {stream_id!r} has no complete {self.hist}-frame history")
        win = torch.from_numpy(np.stack(q))[None]
        u = torch.from_numpy(causal_h1_controls(own_f1, opponent_f, self.model.h_max))[None]
        stage = torch.tensor([stage_index(stage_external)], dtype=torch.long)
        with torch.inference_mode():
            parts = self.model(win, u, stage, False)
            j = self.model.offsets.index(HORIZON)
            pj = [part[:, j] for part in parts]
            row = self.model.heads.next_raw(win[:, -1], pj, u[:, 0, :, :14], self.vocab,
                                            self.model.dsd_h[j])
        xy = row[0, 1, :2].float().cpu().numpy()
        if not np.isfinite(xy).all():
            raise FloatingPointError(f"non-finite W0 rival position: {xy.tolist()}")
        return float(xy[0]), float(xy[1])

    def predict_batch(self, stream_ids, own_f1, opponent_f, stage_external: int) -> np.ndarray:
        """Same deployment construction as ``predict``, batched without sharing reference tensors."""
        import torch

        ids = list(stream_ids)
        own, opp = np.asarray(own_f1, np.float32), np.asarray(opponent_f, np.float32)
        if own.shape != (len(ids), 14) or opp.shape != (len(ids), 14):
            raise ValueError("batched controls must have shape [B,14]")
        win = torch.from_numpy(stack_stream_histories(self.streams, ids, self.hist))
        u = torch.from_numpy(np.stack([causal_h1_controls(own[k], opp[k], self.model.h_max)
                                       for k in range(len(ids))]))
        stage = torch.full((len(ids),), stage_index(stage_external), dtype=torch.long)
        with torch.inference_mode():
            parts = self.model(win, u, stage, False)
            j = self.model.offsets.index(HORIZON)
            pj = [part[:, j] for part in parts]
            row = self.model.heads.next_raw(win[:, -1], pj, u[:, 0, :, :14], self.vocab,
                                            self.model.dsd_h[j])
        xy = row[:, 1, :2].float().cpu().numpy()
        if not np.isfinite(xy).all():
            raise FloatingPointError("non-finite W0 rival positions")
        return xy

    def metadata(self) -> dict:
        return {
            "variant": VARIANT,
            "horizon": HORIZON,
            "policy_mask": list(POLICY_MASK),
            "checkpoint": str(self.checkpoint),
            "checkpoint_sha256": self.checkpoint_sha256,
            "checkpoint_step": self.step,
            "offsets": list(self.model.offsets),
            "history_frames": self.hist,
            "opponent_control": "persist u_opp(F)",
            "own_control": "already-decided queue u_self(F+1)",
            "later_control_steps": "zero; unreachable from causal h=1 GRU output",
        }
