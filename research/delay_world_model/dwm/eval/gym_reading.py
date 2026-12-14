"""Replay gym readouts, physical diagnostics and paired distance associations."""
import numpy as np

from .field_scores import FAMILIES, metrics
from .perm_statistics import rankcorr


_ROLES = ("own", "opponent")
_FAMILIES = (*FAMILIES.values(), ("recovery",))
_PANEL = {(field, role) for group in _FAMILIES for field in group for role in _ROLES}


def _scalar(value):
    return float(value) if np.isfinite(value) else None


def _k(classes, field):
    k = classes[field]
    if not isinstance(k, (int, np.integer)) or isinstance(k, bool) or k < 0 or k == 1:
        raise ValueError("expected 0 for regression or at least two classes")
    return int(k)


def _array(x):
    x = np.asarray(x)
    if not x.size or x.dtype.kind not in "biuf" or not np.isfinite(x).all():
        raise ValueError("expected finite numeric observations")
    return x


def _labels(x, n, k):
    x = _array(x)
    if x.shape != (n,):
        raise ValueError("expected one label per observation")
    if k and ((x < 0).any() or (x >= k).any() or not (x == np.floor(x)).all()):
        raise ValueError("invalid categorical labels")
    return x.astype(np.intp if k else np.float64, copy=False)


def _probabilities(x, n, k=None):
    p = _array(x)
    if (p.ndim != 2 or p.shape[0] != n or p.shape[1] < 2 or (k is not None and p.shape[1] != k)
            or (p < 0).any() or (p > 1).any()
            or not np.allclose(p.sum(axis=1, dtype=np.float64), 1., atol=2e-6, rtol=0)):
        raise ValueError("expected normalized probability rows")
    return p


def _length(panel):
    first = np.asarray(next(iter(panel.values())))
    if first.ndim < 1 or not len(first):
        raise ValueError("empty observations")
    return len(first)


def _sums(train, y, pred, k, action):
    if not k:
        diff = _labels(pred, len(y), 0) - y
        ref = y - (train[0] if (train == train[0]).all() else train.mean())
        shifted = y - y[0]
        return dict(n=len(y), loss=np.sum(diff**2), base_loss=np.sum(ref**2),
                    abs_error=np.abs(diff).sum(), shifted=shifted.sum(), shifted2=np.sum(shifted**2))

    p = _probabilities(pred, len(y), k)
    prior = np.bincount(train, minlength=k) / len(train)
    correct = p.argmax(axis=1) == y
    other = y == k - 1 if action else np.zeros(len(y), bool)
    residual = p.astype(np.float64, copy=True)
    residual[np.arange(len(y)), y] -= 1.
    # Each constant-predictor Brier score needs only one lookup. Avoid a
    # class-by-class identity matrix and sorting all labels to count unseen IDs.
    reference = np.sum(prior**2) + 1. - 2. * prior[y]
    return dict(n=len(y), loss=np.einsum("ij,ij->", residual, residual), base_loss=reference.sum(),
                correct=correct.sum(), known=(~other).sum(), correct_known=(correct & ~other).sum(),
                other=other.sum(), unseen=(prior[y] == 0).sum())


def evaluate(truth, predicted, classes, training_truth):
    """Pool rows once, using T-F1-04 metrics and only training references."""
    if not truth or not (truth.keys() == predicted.keys() == training_truth.keys()):
        raise ValueError("different field or role inventories")
    n, m = _length(truth), _length(training_truth)
    result = {}
    for key in truth:
        field, role = key
        if role not in _ROLES:
            raise ValueError("unknown probe role")
        k = _k(classes, field)
        sums = _sums(_labels(training_truth[key], m, k), _labels(truth[key], n, k),
                     predicted[key], k, field == "action")
        result[f"{field}/{role}"] = dict(n=n, **{name: _scalar(v) for name, v in metrics(sums).items()})
    return result


def constraints(truth_or_predictions, classes):
    """Count violations without clipping. Unchecked fields have null counts.

    E1 adapter_faynt bounds shield strength to [0,60]. The two remaining-time
    counters are nonnegative (A6 schema and melee-sim api.h). Discrete checks
    cover the label codec only, including OTHER and all supported jump codes.
    """
    if not truth_or_predictions:
        raise ValueError("empty field inventory")
    n = _length(truth_or_predictions)
    result = {}
    for (field, role), values in truth_or_predictions.items():
        if role not in _ROLES:
            raise ValueError("unknown probe role")
        k = _k(classes, field)
        x = _array(values)
        if k and x.ndim == 2:
            x = _probabilities(x, n, k).argmax(axis=1)
        if x.shape != (n,):
            raise ValueError("invalid observation count")
        if k:
            rule = f"integer_code_0_to_{k-1}"
            bad = (x < 0) | (x >= k) | (x != np.floor(x))
        elif field == "shield":
            rule, bad = "shield_0_to_60", (x < 0) | (x > 60)
        elif field in ("hitlag_left", "hitstun_left"):
            rule, bad = "remaining_frames_nonnegative", x < 0
        else:
            rule, bad = None, None
        count = int(bad.sum()) if bad is not None else None
        result[f"{field}/{role}"] = dict(n=n, rule=rule, violations=count,
                                         rate=count / n if count is not None else None)
    return result


def _physical(labels, train, classes, n):
    if labels.keys() != _PANEL or train.keys() != _PANEL:
        raise ValueError("expected all ten families for both players")
    half, m = n // 2, _length(train)
    squared = np.zeros(half)
    zero_scale = []
    for role in _ROLES:
        for members in _FAMILIES:
            family = np.zeros(half)
            for field in members:
                key = field, role
                k = _k(classes, field)
                y = _labels(labels[key], n, k)
                t = _labels(train[key], m, k)
                if k:
                    family += y[:half] != y[half:]
                else:
                    scale = (t - t[0]).std()
                    if not scale:
                        zero_scale.append(f"{field}/{role}")
                        continue
                    family += ((y[:half] - y[half:]) / scale)**2
            squared += family / len(members)
    if zero_scale:
        return None, zero_scale
    return np.sqrt(squared / (len(_ROLES) * len(_FAMILIES))), []


def alignment(now, labels, training_truth, classes, p_buttons, p_stick):
    """Compare disjoint panel halves in matching anchor and perspective order."""
    z = _array(now)
    if z.ndim != 2 or len(z) % 2:
        raise ValueError("expected an even number of latent vectors")
    half = len(z) // 2
    delta = np.subtract(z[:half], z[half:], dtype=np.float64)
    distances = np.linalg.norm(delta, axis=1)
    physical, zero_scale = _physical(labels, training_truth, classes, len(z))

    def policy_corr(probabilities):
        roots = np.sqrt(_probabilities(probabilities, len(z)), dtype=np.float64)
        hellinger = np.linalg.norm(roots[:half] - roots[half:], axis=1) / np.sqrt(2.)
        return _scalar(rankcorr(distances, hellinger))

    return dict(pairs=half, zero_scale=zero_scale,
                physical=None if physical is None else _scalar(rankcorr(distances, physical)),
                buttons=policy_corr(p_buttons), main_stick=policy_corr(p_stick))
