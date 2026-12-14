"""Rao-Wu sampling of matched blocks. No inference depends on input order."""
from functools import lru_cache
import hashlib
import numpy as np
from scipy import stats


@lru_cache(maxsize=256)
def counts(keys, draws, seed, stream=0):
    """Seed list is the identity of the resampling unit across arms, delays and rivals."""
    m = len(keys)
    if m < 2:
        raise ValueError("too few blocks in stratum")
    digest = hashlib.sha256(repr((seed, stream, tuple(map(int, keys)))).encode()).digest()
    rng = np.random.default_rng(int.from_bytes(digest[:16], "little"))
    result = rng.multinomial(m - 1, np.full(m, 1 / m), size=draws).astype(np.float32)
    result.flags.writeable = False
    return result


def weight_matrix(pools, design, stream=0):
    """Rows are replicates, columns are independent units, in pool order.

    All groups of equal size are accumulated as small exact integer counts and
    divided only after matmul. The Rao-Wu m/(m-1) weight cancels the 1/m mean.
    """
    rw = design["resampling"]
    sizes = {len(x) for x in pools}
    raw = [counts(tuple(x), rw["draws"], rw["seed"], stream) for x in pools]
    if len(sizes) == 1:
        return np.concatenate(raw, axis=1), (sizes.pop() - 1) * len(pools)
    return np.concatenate([m.astype(float) / (m.shape[1]-1) for m in raw], axis=1), len(pools)


def replicate(plan, observations):
    """One or more samples, one column per seed. Scores are multiples of 1/4."""
    matrix, divisor = plan
    x = np.asarray(observations)
    return (x.astype(matrix.dtype, copy=False) @ matrix.T).astype(float) / divisor


def intervals(reps, level):
    q = (1-level)/2
    return np.quantile(reps, [q, 1-q], axis=-1)


def tail(reps, null=0, alternative="greater"):
    b = reps.shape[-1]
    left = (1 + (reps <= null).sum(axis=-1)) / (b+1)
    if alternative == "greater":
        return left
    right = (1 + (reps >= null).sum(axis=-1)) / (b+1)
    if alternative == "less":
        return right
    if alternative != "two-sided":
        raise ValueError("unknown alternative")
    return np.minimum(1, 2*np.minimum(left, right))


def one_sided(samples, reps, level, null=0):
    lo = intervals(reps, level)[0]
    p = tail(reps, null)
    return dict(estimate=samples.mean(axis=-1), lo=lo, p=np.where(np.ptp(reps, axis=-1) == 0, 1., p))


def hierarchical(samples, pools, design, stream=0):
    """Shape [study, training seed, game seed]. Each draw of a checkpoint has
    independent inner draws. Studentization removes the double-counting of
    game noise implicit in using the raw nested percentile interval.
    """
    x = np.asarray(samples)
    n, k, units = x.shape
    if k < 3 or units != sum(map(len, pools)) or len(set(map(len, pools))) != 1:
        raise ValueError("expected balanced hierarchy with at least three checkpoints")
    rw = design["resampling"]
    b = rw["draws"]
    rng = np.random.default_rng([rw["seed"], stream, k])
    draws = rng.integers(0, k, size=(k-1, b))
    means = x.mean(axis=-1)
    estimate = means.mean(axis=1)
    se = means.std(axis=1, ddof=1) / np.sqrt(k)
    total = np.zeros((n, b))
    squares = np.zeros_like(total)
    # Grouping by checkpoint avoids computing the unselected inner draws.
    for position, selected in enumerate(draws):
        plan, denom = weight_matrix(pools, design, stream=(stream, "inner", position))
        for index in range(k):
            mask = selected == index
            w = plan[mask]
            values = (x[:, index].astype(w.dtype) @ w.T).astype(float) / denom
            total[:, mask] += values
            squares[:, mask] += np.square(values)
    inner = total / (k-1)
    sd2 = np.maximum(0, (squares - total * inner) / (k-2))
    t = np.divide((inner - estimate[:, None]) * np.sqrt(k-1), np.sqrt(sd2),
                  out=np.zeros_like(inner), where=sd2 > 0)
    level = design["nominal_level"]
    lb, ub = intervals(t, level)
    width = stats.t.ppf((1 + level)/2, k-1) * se
    return dict(estimate=estimate, means=means, se=se, t_ci=np.stack([estimate-width, estimate+width]),
                t_p=stats.ttest_1samp(means, popmean=0, axis=-1).pvalue,
                ci=np.stack([estimate-ub*se, estimate-lb*se]), reps=inner, student=t)
