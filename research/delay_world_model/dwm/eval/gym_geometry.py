"""NumPy geometry for the Melee representation gym, one snapshot and H/Z at a time.

All distances are Euclidean in the original latent coordinates. The caller
selects the reference anchors and supplies the shared standard noise draws.
The numerical routines read no files, fit no probe and sample no random state.
"""
from __future__ import annotations

import numpy as np


NOISE_FRACTION = .05
_BLOCK = 256


def _rows(x, name):
    a = np.asarray(x)
    if a.ndim != 2 or not min(a.shape) or a.dtype.kind not in "iuf" or not np.isfinite(a).all():
        raise ValueError(f"{name} must be a nonempty finite matrix")
    return np.ascontiguousarray(a, dtype=np.float64)


def _training(train, values):
    train, values = _rows(train, "train"), _rows(values, "values")
    if train.shape[1] != values.shape[1]:
        raise ValueError("latent widths differ")
    return train, values


def _center(x):
    # Subtract a sample first. A constant code then has exactly zero variance.
    centered = x - x[0]
    shift = centered.mean(axis=0)
    centered -= shift
    return x[0] + shift, centered


def _scale(centered):
    return float(np.sqrt(np.einsum("ij,ij->", centered, centered) / len(centered)))


def pca(train, values):
    """Reconstruct values at 90% and 99% cumulative training variance.

    Fit a single centered PCA without whitening, standardization or validation
    inputs. Project back to full-width float32 for the original frozen probe.
    The covariance uses the population divisor N. A constant training matrix
    yields its mean at both thresholds and an undefined retained fraction.
    """
    train, values = _training(train, values)
    center, x = _center(train)
    eig, basis = np.linalg.eigh((x.T @ x) / len(x))
    cumulative = np.cumsum(np.maximum(eig[::-1], 0.))
    total = float(cumulative[-1])
    scale = _scale(x)
    result = {}
    for level in (90, 99):
        target = level / 100
        k = int(np.searchsorted(cumulative, target * total, side="left")) + 1 if total else 0
        if not k:
            rebuilt = np.broadcast_to(center, values.shape)
        elif k == values.shape[1]:
            rebuilt = values
        else:
            axes = basis[:, -k:]
            rebuilt = ((values - center) @ axes) @ axes.T + center
        meta = dict(components=k, retained=float(cumulative[k-1] / total) if k else None,
                    total_variance=total, train_scale=scale, train_n=len(train), width=train.shape[1])
        result[str(level)] = (rebuilt.astype(np.float32, order="C", copy=True), meta)
    return result


def sensitivity(x, changed):
    """Mean paired displacement and its ratio to the clean panel's RMS radius.

    Pass one field intervention and one player role at a time, keeping row
    order and the full set of clean anchors, including zero displacements.
    """
    x, changed = _rows(x, "x"), _rows(changed, "changed")
    if x.shape != changed.shape:
        raise ValueError("sensitivity needs equally shaped paired observations")
    displacement = np.linalg.norm(changed - x, axis=1)
    absolute = float(displacement.mean())
    scale = _scale(_center(x)[1])
    return dict(n=len(x), absolute=absolute, relative=absolute / scale if scale else None,
                scale=scale, unchanged=int(np.count_nonzero(displacement == 0)))


def noise(train, values, standard_noise):
    """Inject supplied unit-normal draws at 5% of the training RMS radius.

    Per-coordinate sigma = 0.05 * RMS_train / sqrt(width). Reuse the same
    standard_noise for matching anchors and widths across snapshots and arms.
    """
    train, values = _training(train, values)
    z = _rows(standard_noise, "standard_noise")
    if z.shape != values.shape:
        raise ValueError("one standard noise draw required per latent coordinate")
    sigma = NOISE_FRACTION * _scale(_center(train)[1]) / np.sqrt(train.shape[1])
    return (values + sigma * z).astype(np.float32)


def _games(ids, n, name):
    ids = np.asarray(ids)
    if ids.shape != (n,) or ids.dtype.kind not in "iuUSO":
        raise ValueError(f"{name} needs one game ID per row")
    keys = ids.tolist()
    if not all(isinstance(k, (int, str, bytes)) and not isinstance(k, bool) for k in keys):
        raise ValueError(f"invalid game IDs in {name}")
    return keys


def _nearest(train, center, x, norm2, by_game, queries, query_games):
    """Exhaustive blocked search. Exclude all training rows of each source game."""
    largest = norm2.max()
    distances = np.empty(len(queries), dtype=np.float64)
    if query_games is not None and len(by_game) == 1 and next(iter(by_game)) in query_games:
        raise ValueError("no other training game available for a neighbor")
    if not largest:
        return np.linalg.norm(queries - train[0], axis=1)

    for start in range(0, len(queries), _BLOCK):
        raw = queries[start:start+_BLOCK]
        q = raw - center
        # ||q||² is common to the entire row, so it cannot affect argmin.
        score = q @ x.T
        score *= -2.
        score += norm2
        if query_games is not None:
            for i, game in enumerate(query_games[start:start+len(raw)]):
                if game in by_game:
                    score[i, by_game[game]] = np.inf
        nearest = np.argmin(score, axis=1)
        # Recompute the distance directly, including exact zeros. Around a
        # cancellation tie, also check every candidate within roundoff of it.
        best = np.linalg.norm(raw - train[nearest], axis=1)
        idx = np.arange(len(raw))
        tolerance = 16 * x.shape[1] * np.finfo(float).eps * (largest + np.einsum("ij,ij->i", q, q))
        limit = score[idx, nearest] + tolerance
        score[idx, nearest] = np.inf
        for i in np.flatnonzero((best > 0) & (score.min(axis=1) <= limit)):
            candidates = train[score[i] <= limit[i]]
            best[i] = min(best[i], np.linalg.norm(candidates - raw[i], axis=1).min())
        distances[start:start+len(raw)] = best
    return distances


def plausibility(train, values, observed, train_games, observed_games, *, value_games=None):
    """Measure nearest-training distances against a frozen observed reference.

    For replays, observed contains both perspectives of one predetermined
    anchor per training game. Exclude its whole source game from the search.
    values is disjoint by default. Supply value_games in the training ID space
    if evaluating rows from potentially overlapping games. The search always
    uses all eligible training rows. Only reference distances set the threshold.
    """
    train, values = _training(train, values)
    observed = _rows(observed, "observed")
    if observed.shape[1] != train.shape[1]:
        raise ValueError("observed reference has a different width")
    train_games = _games(train_games, len(train), "train_games")
    observed_games = _games(observed_games, len(observed), "observed_games")
    if value_games is not None:
        value_games = _games(value_games, len(values), "value_games")
    by_game = {}
    for i, game in enumerate(train_games):
        by_game.setdefault(game, []).append(i)
    by_game = {game: np.asarray(idx, dtype=np.intp) for game, idx in by_game.items()}
    center, x = _center(train)
    norm2 = np.einsum("ij,ij->i", x, x)
    reference = _nearest(train, center, x, norm2, by_game, observed, observed_games)
    p95 = float(np.quantile(reference, .95, method="linear"))
    dist = _nearest(train, center, x, norm2, by_game, values, value_games)
    outside = int(np.count_nonzero(dist > p95))
    return dict(n=len(dist), mean=float(dist.mean()), median=float(np.median(dist)), p95=p95,
                outside=outside, fraction_outside=outside / len(dist),
                train_n=len(train), train_games=len(by_game), reference_n=len(reference),
                reference_games=len(set(observed_games)), reference_mean=float(reference.mean()),
                reference_median=float(np.median(reference)))
