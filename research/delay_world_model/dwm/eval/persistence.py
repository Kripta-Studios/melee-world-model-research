"""M-PERM-obs. Pool same-port temporal pairs over resampled training games.

One add() consumes a single game. Only centered moments and sparse transition
counts survive that call. evaluate() uses the same game multiplicities for all
fields, ports and lags, including the caller's row for the observed panel.
"""
from __future__ import annotations

from numbers import Integral

import numpy as np


LAGS = (1, 2, 4, 8, 16)


def _integer(x):
    return isinstance(x, Integral) and not isinstance(x, (bool, np.bool_))


def _segments(frame_ids, shape):
    """Consecutive samples must differ by +1 at *every* step of the pair."""
    if frame_ids is None:
        return None
    ids = np.asarray(frame_ids)
    if ids.shape == (shape[0],):
        ids = ids[:, None]
    if (ids.shape not in (shape, (shape[0], 1)) or ids.dtype.kind not in "iuf"
            or not np.isfinite(ids).all() or not (ids == np.floor(ids)).all()):
        raise ValueError("expected integer frame IDs along the game's time axis")
    breaks = np.diff(ids.astype(np.int64), axis=0) != 1
    if not breaks.any():
        return None
    segments = np.zeros(ids.shape, dtype=np.int64)
    np.cumsum(breaks, axis=0, out=segments[1:])
    return np.broadcast_to(segments, shape)


def _sides(x, lag, valid):
    """Slice on time before pooling ports, retaining any trailing field axis."""
    if valid is not None:
        return x[:-lag][valid], x[lag:][valid]
    shape = (-1, *x.shape[2:])
    return x[:-lag].reshape(shape), x[lag:].reshape(shape)


def _moments(x, y):
    # Subtract a sample before taking means, so a constant game has exactly
    # zero within-game variation even for a nonrepresentable decimal mean.
    dx, dy = x - x[0], y - y[0]
    mx, my = dx.mean(0), dy.mean(0)
    dx -= mx
    dy -= my
    return np.stack((x[0] + mx, y[0] + my,
                     np.einsum("gc,gc->c", dx, dx), np.einsum("gc,gc->c", dy, dy),
                     np.einsum("gc,gc->c", dx, dy)))


def _pearson(weights, pairs, stats):
    """Combine within-game sums with variation between game means."""
    games, _, fields = stats.shape
    result = np.full((len(weights), fields), np.nan)
    within = np.ascontiguousarray(stats[:, 2:].reshape(games, -1))
    for start in range(0, len(weights), 256):
        w = weights[start:start+256]
        mass = w * pairs
        total = mass.sum(1).clip(min=1)
        reference = mass.argmax(1)
        # Center on a represented game for each draw. Repeated copies of a
        # single constant game must stay undefined even in a variable panel.
        dx = stats[None, :, 0] - stats[reference, 0][:, None]
        dy = stats[None, :, 1] - stats[reference, 1][:, None]
        for delta in (dx, dy):
            avg = np.einsum("bg,bgc->bc", mass, delta) / total[:, None]
            delta -= avg[:, None, :]
        pooled = (w @ within).reshape(len(w), 3, fields)
        vx, vy, cov = pooled[:, 0], pooled[:, 1], pooled[:, 2]
        vx += np.einsum("bg,bgc,bgc->bc", mass, dx, dx)
        vy += np.einsum("bg,bgc,bgc->bc", mass, dy, dy)
        cov += np.einsum("bg,bgc,bgc->bc", mass, dx, dy)
        den = np.sqrt(vx * vy)
        np.divide(cov, den, out=result[start:start+len(w)], where=den > 0)
    return np.clip(result, -1., 1.)


def _histogram(x, y, classes):
    hist = np.bincount(x * classes + y)
    indices = np.flatnonzero(hist)
    # For 179 animations the transition index fits in 16 bits. Pick a count
    # width from the number of eligible pairs, even for unusually long games.
    return (indices.astype(np.min_scalar_type(classes**2 - 1)),
            hist[indices].astype(np.min_scalar_type(len(x))))


def _xlogx_sum(counts):
    log = np.maximum(counts, 1.)
    np.log(log, out=log)
    return np.einsum("ij,ij->i", counts, log)


def _discrete(weights, rows, classes):
    """Compute 1 - H(Y|X)/H(Y) from pooled transition counts."""
    result = np.full(len(weights), np.nan)
    used = np.zeros(classes**2, bool)
    for ids, _ in rows:
        used[ids] = True
    width = int(used.sum())
    if not width:
        return result
    columns = np.cumsum(used) - 1
    joint = np.zeros((len(rows), width), dtype=np.float64)
    current = np.empty((len(rows), classes), dtype=np.float64)
    future = np.empty_like(current)
    for i, (ids, counts) in enumerate(rows):
        joint[i, columns[ids]] = counts
        current[i] = np.bincount(ids // classes, weights=counts, minlength=classes)
        future[i] = np.bincount(ids % classes, weights=counts, minlength=classes)

    # At most 32 MiB for the resampled joint table and 32 MiB for its logs.
    # Never materialize [replicates, games, transitions] or a full panel of
    # 10,001 dense 179 x 179 histograms.
    block = min(1024, max(1, (1 << 22) // width))
    for start in range(0, len(weights), block):
        w = weights[start:start+block]
        y = w @ future
        total = y.sum(1)
        scale = total * np.log(np.maximum(total, 1.))
        entropy = scale - _xlogx_sum(y)
        conditional = _xlogx_sum(w @ current) - _xlogx_sum(w @ joint)
        good = ((y > 0).sum(1) > 1) & (entropy > 0)
        out = result[start:start+len(w)]
        np.divide(conditional, entropy, out=out, where=good)
        np.subtract(1., out, out=out)
    return np.clip(result, 0., 1.)


class Persistence:
    """Per-game sufficient statistics for scalar fields of a training panel.

    classes maps each field to 0 for Pearson or to its categorical vocabulary
    size. Its insertion order determines the last axis of evaluate(). Positive
    lags retain their given order. No game is joined to its neighbors.
    """

    def __init__(self, classes: dict[str, int], lags=LAGS):
        self.classes = dict(classes)
        self.lags = tuple(lags)
        if not self.classes or any(not _integer(k) or k < 0 or k == 1 for k in self.classes.values()):
            raise ValueError("use zero for a continuous field or at least two classes")
        if (not self.lags or any(not _integer(d) or d <= 0 for d in self.lags)
                or len(set(self.lags)) != len(self.lags)):
            raise ValueError("expected distinct positive integer lags")
        self.lags = tuple(map(int, self.lags))
        self._continuous = [i for i, k in enumerate(self.classes.values()) if not k]
        self._discrete = {i: int(k) for i, k in enumerate(self.classes.values()) if k}
        self._pairs = []
        self._moments = []
        self._counts = {(j, i): [] for j in range(len(self.lags)) for i in self._discrete}

    @property
    def pairs(self) -> np.ndarray:
        """Return [game, lag] eligible pair counts summed over physical ports."""
        return np.asarray(self._pairs, dtype=np.int64).reshape(-1, len(self.lags))

    def add(self, data: dict[str, np.ndarray], frame_ids=None) -> None:
        """Consume aligned fields [T] or [T, 2] in fixed physical port order.

        frame_ids can be shared [T] or per port [T, 2]. Omit only when every
        frame of the game is present. A gap, duplicate or reset cuts a segment.
        """
        if data.keys() != self.classes.keys():
            raise ValueError("game fields differ from the declared panel")
        values = []
        for name, k in self.classes.items():
            x = np.asarray(data[name])
            if x.ndim == 1:
                x = x[:, None]
            if (x.ndim != 2 or not len(x) or x.shape[1] not in (1, 2)
                    or (values and x.shape != values[0].shape)
                    or x.dtype.kind not in "biuf" or not np.isfinite(x).all()):
                raise ValueError(f"{name} must be finite and aligned by frame and port")
            if k:
                if (x < 0).any() or (x >= k).any() or not (x == np.floor(x)).all():
                    raise ValueError(f"invalid categorical labels in {name}")
                x = x.astype(np.intp, copy=False)
            values.append(x)
        shape = values[0].shape
        segments = _segments(frame_ids, shape)
        if self._continuous:
            continuous = np.stack([values[i] for i in self._continuous], axis=-1, dtype=np.float64)
        pairs = np.zeros(len(self.lags), dtype=np.int64)
        moments = np.zeros((len(self.lags), 5, len(self._continuous)), dtype=np.float64)
        counts = {}
        for j, lag in enumerate(self.lags):
            valid = None if segments is None else segments[:-lag] == segments[lag:]
            pairs[j] = max(0, shape[0] - lag) * shape[1] if valid is None else valid.sum()
            if self._continuous and pairs[j]:
                moments[j] = _moments(*_sides(continuous, lag, valid))
            for i, k in self._discrete.items():
                counts[j, i] = _histogram(*_sides(values[i], lag, valid), k)
        self._pairs.append(pairs)
        self._moments.append(moments)
        for key, row in counts.items():
            self._counts[key].append(row)

    def evaluate(self, weights) -> np.ndarray:
        """Return float64 [draw, lag, field], preserving the caller's draw order.

        weights[draw, game] is a nonnegative integer multiplicity. For the F1
        analysis row 0 is all ones and the next 10,000 rows are bootstrap draws.
        Undefined correlations or future entropies yield NaN.
        """
        w = np.asarray(weights)
        if (not self._pairs or w.ndim != 2 or not len(w) or w.shape[1] != len(self._pairs)
                or w.dtype.kind not in "iuf" or not np.isfinite(w).all()
                or (w < 0).any() or not (w == np.floor(w)).all()):
            raise ValueError("expected nonnegative integer multiplicities [draw, game]")
        w = np.ascontiguousarray(w, dtype=np.float64)
        pairs = self.pairs
        moments = np.stack(self._moments)
        out = np.empty((len(w), len(self.lags), len(self.classes)), dtype=np.float64)
        for j in range(len(self.lags)):
            if self._continuous:
                out[:, j, self._continuous] = _pearson(w, pairs[:, j], moments[:, j])
            for i, k in self._discrete.items():
                out[:, j, i] = _discrete(w, self._counts[j, i], k)
        return out
