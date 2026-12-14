"""F1 probe scores, with paired percentile intervals over entire replays.

Use one key per (model, representation, head, role, scalar field). The caller
supplies predictions on the same frozen anchors in the same game order. Both
perspectives are already relative to the focal player. They always travel
together when resampling a game. No encoders, labels or game IDs are loaded here.

The per-game arrays returned by grouped can be saved as key/stat in an NPZ.
Keep the ordered game and anchor manifest alongside it. For the F1 panel pass
the same [10000, games] draw counts from probe_heads.bootstrap_weights to every
summary. No random numbers are drawn here and the training reference is fixed.
"""
from __future__ import annotations

import numpy as np


FAMILIES = {
    "action": ("action",),
    "action_frame": ("action_frame",),
    "hitlag_left": ("hitlag_left",),
    "hitstun_left": ("hitstun_left",),
    "facing": ("facing",),
    "jumps_left": ("jumps_left",),
    "shield": ("shield",),
    "position": ("pos_x", "pos_y"),
    "velocity": ("vel_air_x_self", "vel_y_self", "vel_x_attack", "vel_y_attack",
                 "vel_ground_x_self"),
}
FIELDS = tuple(field for members in FAMILIES.values() for field in members)
EXTRA_FIELDS = ("recovery",)
REPLICATES = 10_000


def _numeric(x, name):
    a = np.asarray(x)
    if a.dtype.kind not in "biuf" or not np.isfinite(a).all():
        raise ValueError(f"{name} must be finite and numeric")
    return a


def _labels(x, classes):
    if x.ndim != 1 or not x.size:
        raise ValueError("one nonempty vector of labels is required")
    if classes == 0:
        return x.astype(np.float64, copy=False)
    if (x < 0).any() or (x >= classes).any() or not (x == np.floor(x)).all():
        raise ValueError("invalid categorical labels")
    return x.astype(np.intp, copy=False)


def grouped(y_train, y, pred, game, classes=0, other=False, *, perspective=None):
    """Return additive float64 statistics for one scalar and role.

    y_train contains the fit labels only. For regression, pred and y must be
    unstandardized vectors. For classification, provide integer labels and an
    [N, classes] probability matrix, including both columns for binary recovery.
    With other=True the last action class denotes OTHER. Known excludes only
    OTHER, whereas unseen tracks all classes absent from the fitting anchors.

    game is the zero-based index into the ordered replay manifest. Optional
    perspective (0 or 1) retains a separate column per view, shape [games, 2].
    Otherwise the output shape is [games]. No rows are selected or dropped.
    """
    if (not isinstance(classes, (int, np.integer)) or isinstance(classes, bool)
            or classes < 0 or classes == 1 or (other and not classes)):
        raise ValueError("expected 0 for regression or at least two classes")
    classes = int(classes)
    train = _labels(_numeric(y_train, "training labels"), classes)
    y = _labels(_numeric(y, "evaluation labels"), classes)
    pred = _numeric(pred, "predictions")
    game = np.asarray(game)
    if game.shape != y.shape or game.dtype.kind not in "iu":
        raise ValueError("invalid game indices")
    ids = np.unique(game)
    if not np.array_equal(ids, np.arange(len(ids))):
        raise ValueError("game indices must cover a contiguous panel starting at zero")
    index = game.astype(np.intp, copy=False)
    shape = (len(ids),)
    if perspective is not None:
        view = np.asarray(perspective)
        if (view.shape != y.shape or view.dtype.kind not in "biu"
                or not ((view == 0) | (view == 1)).all()):
            raise ValueError("invalid perspective")
        index = 2 * index + view.astype(np.intp, copy=False)
        shape = (len(ids), 2)

    cols = {"n": np.ones(y.size)}
    if classes:
        if (pred.shape != (y.size, classes) or (pred < 0).any() or (pred > 1).any()
                or not np.allclose(pred.sum(1, dtype=np.float64), 1., atol=2e-6, rtol=0)):
            raise ValueError("invalid categorical probabilities")
        prior = np.bincount(train, minlength=classes) / train.size
        extra = (y == classes - 1) if other else np.zeros(y.size, dtype=bool)
        correct = pred.argmax(1) == y
        # Full multiclass Brier, not a mean over classes or a binary half-score.
        residual = pred.astype(np.float64, copy=True)
        residual[np.arange(y.size), y] -= 1.
        np.square(residual, out=residual)
        reference = ((prior - np.eye(classes))**2).sum(1)
        cols.update(correct=correct, known=~extra, correct_known=correct & ~extra,
                    other=extra, unseen=prior[y] == 0, loss=residual.sum(1),
                    base_loss=reference[y])
    else:
        if pred.shape != y.shape:
            raise ValueError("regression requires one prediction per label")
        error = pred.astype(np.float64, copy=False) - y
        # An exactly constant floating-point training vector must have exactly
        # zero loss on the same constant, even if its sum incurs roundoff.
        reference = train[0] if (train == train[0]).all() else train.mean()
        # Preserve the T-F1-02 raw moments and also accumulate shifted ones to
        # avoid cancellation in R² for nearly constant physical coordinates.
        shifted = y - y[0]
        cols.update(abs_error=np.abs(error), loss=error**2, base_loss=(y-reference)**2,
                    y=y, y2=y**2, shifted=shifted, shifted2=shifted**2)

    result = {k: np.bincount(index, weights=v, minlength=int(np.prod(shape))).reshape(shape)
              for k, v in cols.items()}
    if perspective is not None and not np.array_equal(result["n"][:, 0], result["n"][:, 1]):
        raise ValueError("each game must contain both views of every anchor")
    return result


def _ratio(num, den):
    return np.divide(num, den, out=np.full_like(num, np.nan, dtype=np.float64), where=den > 0)


def metrics(sums):
    """Compute natural scores and train-relative skill from pooled sums.

    Supports scalars or vectors of bootstrap totals. Undefined ratios are NaN
    internally. Skill and R² retain negative values without clipping.
    """
    n = sums["n"]
    result = {"skill": 1. - _ratio(sums["loss"], sums["base_loss"])}
    if "correct" in sums:
        result.update(accuracy=_ratio(sums["correct"], n),
                      accuracy_known=_ratio(sums["correct_known"], sums["known"]),
                      brier=_ratio(sums["loss"], n), other_rate=_ratio(sums["other"], n),
                      unseen_rate=_ratio(sums["unseen"], n))
    else:
        # T-F1-02 archives have just the unshifted moments.
        moment = "shifted" if "shifted" in sums else "y"
        first, second = sums[moment], sums[moment+"2"]
        variance = second - _ratio(first**2, n)
        # A draw consisting of a repeated constant can leave a rounding residue.
        variance = np.where(variance <= 64 * np.finfo(float).eps * second, 0., variance)
        result.update(r2=1. - _ratio(sums["loss"], variance),
                      mae=_ratio(sums["abs_error"], n), rmse=np.sqrt(_ratio(sums["loss"], n)))
    return result


def interval(value, samples):
    """T-F1-02 JSON convention, with counts of all attempted replicates."""
    samples = np.asarray(samples)
    valid = np.isfinite(samples)
    count = int(valid.sum())
    bounds = None
    if np.isfinite(value) and count:
        bounds = np.quantile(samples[valid], [.025, .975]).tolist()
    return dict(value=float(value) if np.isfinite(value) else None, ci95=bounds,
                valid=count, undefined=int(valid.size-count))


def _weights(weights, *, complete=True):
    w = _numeric(weights, "bootstrap weights")
    if (w.ndim != 2 or not w.shape[0] or w.shape[1] < 2
            or (complete and w.shape[0] != REPLICATES) or (w < 0).any()
            or not (w == np.floor(w)).all() or not (w.sum(1) == w.shape[1]).all()):
        raise ValueError("expected game multiplicities for the paired bootstrap")
    return w.astype(np.float64, copy=False)


def _scores(groups, weights):
    """Compute the observed result followed by all draws for each key.

    Counts, targets and constant losses often repeat across many probes. A
    single matrix product per block evaluates each distinct column only once.
    """
    columns, lookup, indices = [], {}, {}
    for key, group in groups.items():
        n = _numeric(group["n"], "observation counts")
        games = weights.shape[1]
        if n.shape not in ((games,), (games, 2)) or (n <= 0).any():
            raise ValueError("group or bootstrap length mismatch")
        indices[key] = {}
        for stat, values in group.items():
            x = _numeric(values, stat).astype(np.float64, copy=False)
            if x.shape != n.shape:
                raise ValueError("unaligned per-game statistics")
            if x.ndim == 2:
                x = x.sum(axis=1)
            if stat in ("y", "y2") and "shifted" in group:
                continue
            index = lookup.setdefault(x.tobytes(), len(columns))
            if index == len(columns):
                columns.append(x)
            indices[key][stat] = index
    data = np.column_stack(columns)
    totals = np.empty((len(weights)+1, len(columns)), dtype=np.float64)
    totals[0] = data.sum(axis=0)
    np.matmul(weights, data, out=totals[1:])
    result = {}
    for key, which in indices.items():
        sums = {k: totals[:, i] for k, i in which.items()}
        result[key] = metrics(sums)
    return result


def resampled(group, weights, metric):
    """Return (observed float, draw vector) for a metric, with NaN if undefined.

    Allows a row slice of the bootstrap weights for downstream block processing.
    Reported percentile summaries require all 10,000 rows.
    """
    values = _scores({0: group}, _weights(weights, complete=False))[0][metric]
    return float(values[0]), values[1:]


def _blocks(groups, means, contrasts, block_size):
    """Keep linked seed means and paired contrasts in the same working set."""
    links = {key: [] for key in groups}
    for mapping, is_pair in ((means, False), (contrasts, True)):
        allowed = set(links)
        for key, members in mapping.items():
            if (key in links or isinstance(members, (str, bytes)) or not members
                    or (is_pair and len(members) != 2) or not set(members) <= allowed
                    or (not is_pair and len(set(members)) != len(members))):
                raise ValueError("invalid mean or contrast definition")
            links[key] = list(members)
            for member in members:
                links[member].append(key)
    seen, block = set(), []
    for key in groups:
        if key in seen:
            continue
        component, pending = [], [key]
        while pending:
            member = pending.pop()
            if member not in seen:
                seen.add(member)
                component.append(member)
                pending.extend(links[member])
        if block and len(block) + len(component) > block_size:
            yield block
            block = []
        block.extend(component)
    if block:
        yield block


def summarize_many(groups, weights, *, means=None, contrasts=None, block_size=32):
    """Return key -> metric -> interval for raw groups and derived scores.

    means maps new keys to distinct input keys for equal-weight averages of
    *scores*, e.g. all preregistered seeds. contrasts maps new keys to pairs
    of input or mean keys, ordered first minus second. Never average interval
    endpoints. Each draw uses all members, including an undefined member.
    block_size bounds unrelated work. A connected set of comparisons stays
    together even if it is larger. The train reference is never refitted.
    """
    if not groups or not isinstance(block_size, int) or block_size < 1:
        raise ValueError("expected groups and a positive block size")
    means = {} if means is None else means
    contrasts = {} if contrasts is None else contrasts
    w = _weights(weights)
    output = {}
    for block in _blocks(groups, means, contrasts, block_size):
        scores = _scores({k: groups[k] for k in block if k in groups}, w)
        counts = {k: groups[k]["n"] for k in scores}
        for mapping in (means, contrasts):
            for key in block:
                if key not in mapping:
                    continue
                first, *rest = mapping[key]
                if any(scores[k].keys() != scores[first].keys()
                       or not np.array_equal(counts[k], counts[first]) for k in rest):
                    raise ValueError("paired results require the same panel and metric types")
                counts[key] = counts[first]
                if mapping is means:
                    scores[key] = {m: np.mean([scores[k][m] for k in mapping[key]], axis=0)
                                   for m in scores[first]}
                else:
                    scores[key] = {m: values - scores[rest[0]][m]
                                   for m, values in scores[first].items()}
        for key, row in scores.items():
            output[key] = {m: interval(values[0], values[1:]) for m, values in row.items()}
    return {key: output[key] for mapping in (groups, means, contrasts) for key in mapping}


def summarize(group, weights):
    """Intervals for one grouped field. Use summarize_many for the full panel."""
    return summarize_many({0: group}, weights)[0]


def paired_difference(first, second, weights, metric):
    """Percentile interval for first minus second on shared game draws."""
    return summarize_many({0: first, 1: second}, weights, contrasts={2: (0, 1)})[2][metric]
