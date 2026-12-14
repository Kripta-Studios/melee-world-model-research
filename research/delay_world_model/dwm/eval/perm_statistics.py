"""M-PERM-obs rank associations for aligned point estimates and bootstrap draws."""
import numpy as np

from .field_scores import FAMILIES, FIELDS, interval


_DISCRETE = ("action", "facing", "jumps_left")
_DISCRETE_IDX = tuple(tuple(FAMILIES).index(name) for name in _DISCRETE)
_CONTINUOUS_IDX = tuple(i for i, name in enumerate(FAMILIES) if name not in _DISCRETE)


def _ranks(x):
    """Twice the centered midrank, with exact comparisons in the input dtype."""
    width = x.shape[-1]
    rows = x.reshape(-1, width)
    order = rows.argsort(axis=1)
    sorted_x = np.take_along_axis(rows, order, axis=1)
    equal = sorted_x[:, 1:] == sorted_x[:, :-1]
    positions = np.arange(width)
    ranks = np.empty(rows.shape, dtype=np.float64)
    np.put_along_axis(ranks, order, 2 * positions - (width - 1), axis=1)

    # Most continuous bootstrap draws have no ties. Only form run endpoints
    # for the rows that need corrections. A run [lo, hi] gets lo + hi before
    # centering, regardless of the ordering within the run.
    tied = np.flatnonzero(equal.any(axis=1))
    if tied.size:
        edges = equal[tied]
        lo = np.zeros((len(tied), width), dtype=np.intp)
        hi = np.full_like(lo, width - 1)
        lo[:, 1:] = np.where(edges, 0, positions[1:])
        hi[:, :-1] = np.where(edges, width - 1, positions[:-1])
        np.maximum.accumulate(lo, axis=1, out=lo)
        reverse = hi[:, ::-1]
        np.minimum.accumulate(reverse, axis=1, out=reverse)
        ranks[tied[:, None], order[tied]] = lo + hi - (width - 1)
    ranks[~np.isfinite(rows).all(axis=1)] = np.nan
    return ranks.reshape(x.shape)


def rankcorr(x, y):
    """Spearman's rho over the last axis. Never drop or impute fields.

    Rank before broadcasting the leading axes so a gap vector shared by
    several lags is sorted only once.
    """
    x, y = np.asarray(x), np.asarray(y)
    if not x.ndim or not y.ndim or x.dtype.kind not in "biuf" or y.dtype.kind not in "biuf":
        raise ValueError("expected numeric vectors on the last axis")
    shape = np.broadcast_shapes(x.shape, y.shape)
    if min(x.shape[-1], y.shape[-1]) < 2:
        return np.full(shape[:-1], np.nan)
    a, b = _ranks(x), _ranks(y)
    ab = np.einsum("...i,...i->...", a, b)
    aa = np.einsum("...i,...i->...", a, a)
    bb = np.einsum("...i,...i->...", b, b)
    den = np.sqrt(aa * bb)
    return np.divide(ab, den, out=np.full(shape[:-1], np.nan), where=den > 0)


def family_means(x):
    # FIELDS is the ordered concatenation of the members of FAMILIES.
    result = np.empty((*x.shape[:-1], len(FAMILIES)), dtype=np.float64)
    start = 0
    for i, members in enumerate(FAMILIES.values()):
        end = start + len(members)
        block = x[..., start:end]
        if len(members) == 1:
            result[..., i] = block[..., 0]
        else:
            # Preserve exact ties when all components equal the same scalar.
            with np.errstate(invalid="ignore"):
                mean = block.mean(axis=-1, dtype=np.float64)
            result[..., i] = np.where((block == block[..., :1]).all(axis=-1), block[..., 0], mean)
        start = end
    return result


def associations(fields, persistence, gaps, lags):
    """Summarize [N,L,F] persistence versus [N,F] random-minus-model gaps.

    Row zero is the point estimate. Each later row pairs one training draw
    with one validation draw. The caller supplies the same ordered fields for
    both arrays and the same replicate ordering for all encoders.
    """
    fields, lags = tuple(fields), tuple(lags)
    if fields != FIELDS or lags != (1, 2, 4, 8, 16):
        raise ValueError("unexpected M-PERM-obs fields or lags")
    p, g = np.asarray(persistence), np.asarray(gaps)
    if (p.ndim != 3 or not p.shape[0] or p.shape[1:] != (len(lags), len(fields))
            or g.shape != (p.shape[0], len(fields))):
        raise ValueError("expected aligned persistence [N,L,F] and gaps [N,F]")
    if p.dtype.kind not in "biuf" or g.dtype.kind not in "biuf":
        raise ValueError("expected numeric fields")

    def summarize(x, y):
        rho = rankcorr(x, y[:, None, :])
        return {str(lag): interval(rho[0, j], rho[1:, j]) for j, lag in enumerate(lags)}

    fp, fg = family_means(p), family_means(g)
    return {
        "families": summarize(fp, fg),
        "continuous": summarize(fp[..., _CONTINUOUS_IDX], fg[..., _CONTINUOUS_IDX]),
        "discrete": summarize(fp[..., _DISCRETE_IDX], fg[..., _DISCRETE_IDX]),
        "scalars": summarize(p, g),
    }
