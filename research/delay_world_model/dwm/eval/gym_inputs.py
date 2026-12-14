"""Replay windows for the F1 gym. Histories and labels share the F1-3 anchors."""
from __future__ import annotations

import numpy as np

from dwm.data import leak, windows
from dwm.eval import field_scores, probes
from dwm.registry import access


HORIZONS = (0, 1, 2, 4, 6, 12)
_SIZES = {"rpar_train": 512, "val_a": 128}
_OFFSETS = np.arange(-15, 13, dtype=np.int64)
_ROLES = ("own", "opponent")


def _gather(blk, anchors):
    """Keep both the physical gather and doubled NC61 batch within MAX_CHUNK."""
    limit = windows.MAX_CHUNK // (2 * len(_OFFSETS))
    if limit < 1:
        raise ValueError("chunk cannot fit two perspectives of one gym window")
    rows = np.empty((2 * len(anchors), len(_OFFSETS), 2, 61), dtype=np.float32)
    for start in range(0, len(anchors), limit):
        games, frames = anchors[start:start+limit].T
        physical = blk.gather(games, frames[:, None] + _OFFSETS)
        if physical.shape != (len(games), len(_OFFSETS), 2, 61) or physical.dtype != np.float32:
            raise ValueError("unexpected NC61 replay rows")
        # Use the same slot swap and projectile owner mapping as probes.extract.
        views = np.tile(np.arange(2), len(games))
        rows[2*start:2*(start+len(games))] = windows.perspective(np.repeat(physical, 2, axis=0), views)
    return rows


def _assemble(blk, cfg, info, anchors, meta):
    games = np.repeat(anchors[:, 0], 2).astype(np.int64, copy=False)
    frames = np.repeat(anchors[:, 1], 2).astype(np.int64, copy=False)
    stage = np.asarray(blk.stages, dtype=np.int64)[games]
    if (stage < 0).any() or (stage >= len(windows.STAGES)).any():
        raise ValueError("invalid stage index")
    external = np.asarray(windows.STAGES, dtype=np.int64)[stage]
    if not np.array_equal(external, np.asarray([g["stage"] for g in blk.games])[games]):
        raise ValueError("stage index disagrees with game metadata")
    rows = _gather(blk, anchors)

    # One call to the existing audited label path for all six endpoints. The
    # NC33 labels are already in memory and require no further replay gathers.
    endpoints = np.stack([rows[:, 15+h, :, :33] for h in HORIZONS])
    fields = field_scores.FIELDS + field_scores.EXTRA_FIELDS
    labels, classes = probes.targets(endpoints.reshape(-1, 2, 33), fields, info["vocab"], cfg,
                                     np.tile(stage, len(HORIZONS)))
    n = len(rows)
    if (set(labels) != {(field, role) for field in fields for role in _ROLES}
            or any(v.shape != (len(HORIZONS)*n,) for v in labels.values())):
        raise ValueError("incomplete gym labels")
    truth = {h: {key: y[i*n:(i+1)*n] for key, y in labels.items()} for i, h in enumerate(HORIZONS)}
    return dict(rows=rows, stage=stage, external=external, frames=frames, games=games,
                truth=truth, classes=classes, meta=meta)


def panel(blk, cfg, info):
    """Build the approved F1 replay panel, ordered by game, anchor and view.

    rows has shape [N, 28, 2, 61]. Frame F is at offset 15. Use rows[:, :16]
    for present-only inputs and rows[:, h:h+16] for the observed future at h.
    frames contains selection-local NC61 row numbers within each game. No
    countdown correction or physical SIM frame ID is inferred from this cache.
    """
    split = blk.split
    if split not in _SIZES:
        raise access.AccessDenied("F1 gym development cohorts only", split)
    access.require(split, phase="F1")
    size = _SIZES[split]
    if (not blk.real or blk.closed or len(blk.games) != size
            or cfg["training_games"] != 512 or cfg["validation_games"] != 128
            or cfg["anchors_per_game"] != 16 or cfg["perspectives"] != [0, 1]
            or tuple(cfg["roles"]) != _ROLES or tuple(cfg["fields"]) != field_scores.FIELDS):
        raise ValueError("incompatible F1 gym panel or probe design")
    expected = blk.catalog.selection(split, size)
    if leak.cohort_key(expected) != blk.index_sha or leak.cohort_key(blk.games) != blk.index_sha:
        raise ValueError("F1 gym cohort differs from the frozen selection")
    leak.compare_train_key(info, blk.catalog.selection("rpar_train"))
    anchors, meta = probes.fixed_anchors(blk, cfg)
    if (anchors.shape != (size * 16, 2) or meta["observations"] != size * 32
            or not np.array_equal(anchors[:, 0], np.repeat(np.arange(size), 16))):
        raise ValueError("missing or reordered F1 gym anchors")
    return _assemble(blk, cfg, info, anchors, meta)


def perturbed(rows):
    """Yield separate final-frame interventions on present-only [N,16,2,61]."""
    x = np.asarray(rows)
    if x.ndim != 4 or not len(x) or x.shape[1:] != (16, 2, 61) or x.dtype != np.float32:
        raise ValueError("expected float32 NC61 histories ending at F")
    e = leak.authority()
    phase, facing = e.CONT.index("action_frame"), e.I_FAC
    for slot, role in enumerate(_ROLES):
        changed = x.copy()
        changed[:, -1, slot, phase] += 1.
        yield "action_frame/" + role, changed
        del changed
        changed = x.copy()
        direction = changed[:, -1, slot, facing]
        # A null facing is unchanged, including its sign bit.
        np.negative(direction, out=direction, where=direction != 0)
        yield "facing/" + role, changed
        del direction, changed
