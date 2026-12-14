"""F1 replay diagnostics for direct, action-free latent forecasts.

Fit one transition per horizon, representation and checkpoint. The caller
encodes each endpoint in its own causal window and applies the same frozen
field probes to observed and imagined endpoints. No model selection here.
"""
from collections.abc import Mapping

import numpy as np


HORIZONS = (1, 2, 4, 6, 12)
RIDGE = 1e-3
_AIR = 14  # NC61 carries the original NC33 airborne flag.
_ROLES = {"own": 0, "opponent": 1}
_CATEGORICAL = {"action", "facing", "jumps_left", "recovery"}


def _features(a):
    a = np.asarray(a)
    if a.ndim != 2 or min(a.shape) < 1 or a.dtype.kind not in "iuf" or not np.isfinite(a).all():
        raise ValueError("expected finite features [N,D]")
    return a.astype(np.float64, copy=False)


def _float32(a):
    result = a.astype(np.float32)
    if not np.isfinite(result).all():
        raise FloatingPointError("nonfinite latent forecast")
    return result


def fit_transition(train_now, train_future):
    """Solve mean squared L2 error + RIDGE * squared Frobenius norm.

    Standardize source dimensions on train only. Centering the target keeps
    the intercept unpenalized. Multiplying RIDGE by N makes the solution
    invariant to duplicating the training cohort.
    """
    x, y = _features(train_now), _features(train_future)
    if x.shape != y.shape:
        raise ValueError("training endpoints must have equal shape")
    center, offset = x.mean(axis=0), y.mean(axis=0)
    scale = np.maximum(x.std(axis=0), 1e-6)
    source = (x - center) / scale
    gram = source.T @ source
    gram.flat[::gram.shape[0] + 1] += len(x) * RIDGE
    weights = np.linalg.solve(gram, source.T @ (y - offset))
    if not np.isfinite(weights).all():
        raise FloatingPointError("nonfinite transition weights")
    return dict(x_center=center, x_scale=scale, y_center=offset, weights=weights)


def predict_transition(state, valid_now):
    """Forecast in the target representation's original coordinates."""
    x = _features(valid_now)
    if x.shape[1:] != state["x_center"].shape:
        raise ValueError("feature width changed after fitting")
    source = (x - state["x_center"]) / state["x_scale"]
    return _float32(source @ state["weights"] + state["y_center"])


def denormalize_jepa(raw_prediction, train_future):
    """Restore a typical target scale for the native JEPA readout diagnostic.

    The auxiliary objective compares row-wise LayerNorm outputs. The two
    scalars discarded by normalization are estimated only from train targets.
    """
    raw, train = _features(raw_prediction), _features(train_future)
    if raw.shape[1] != train.shape[1]:
        raise ValueError("incompatible JEPA prediction and target width")
    centered = raw - raw.mean(axis=1, keepdims=True)
    normalized = centered / np.sqrt((centered * centered).mean(axis=1, keepdims=True) + 1e-5)
    return _float32(normalized * train.std(axis=1).mean() + train.mean(axis=1).mean())


def latent_errors(now, future, imagined):
    """Component-wise latent MSE and relative improvement over copying F."""
    x, y, pred = map(_features, (now, future, imagined))
    if x.shape != y.shape or pred.shape != y.shape:
        raise ValueError("latent endpoints and forecasts must be aligned")
    baseline = float(np.mean((x - y) ** 2))
    loss = float(np.mean((pred - y) ** 2))
    return dict(n=len(x), width=x.shape[1], persistence_mse=baseline, imagined_mse=loss,
                skill_vs_persistence=1. - loss / baseline if baseline else None)


def _velocity(rows, columns, slot, field):
    def column(name):
        i = columns.get(name)
        if not isinstance(i, (int, np.integer)) or not 0 <= i < 12:
            raise ValueError(f"missing NC61 continuous column {name}")
        values = rows[:, slot, i].astype(np.float64)
        if not np.isfinite(values).all():
            raise ValueError(f"nonfinite velocity {name}")
        return values

    if field == "pos_y":
        return column("vel_y_self") + column("vel_y_attack")
    air = rows[:, slot, _AIR]
    if not ((air == 0) | (air == 1)).all():
        raise ValueError("invalid NC61 airborne flag")
    own = np.where(air != 0, column("vel_air_x_self"), column("vel_ground_x_self"))
    return own + column("vel_x_attack")


def _regression(y, pred):
    if pred.shape != y.shape or pred.dtype.kind not in "iuf" or not np.isfinite(pred).all():
        raise ValueError("expected one finite physical prediction per row")
    error = pred - y
    mse = float(np.mean(error ** 2))
    variance = float(y.var()) if not (y == y[0]).all() else 0.
    return dict(mae=float(np.mean(np.abs(error))), mse=mse, rmse=float(np.sqrt(mse)),
                r2=1. - mse / variance if variance else None)


def _categorical(y, prob):
    if (prob.ndim != 2 or prob.shape[0] != len(y) or prob.shape[1] < 2
            or prob.dtype.kind not in "iuf" or not np.isfinite(prob).all()
            or (prob < 0).any() or (prob > 1).any()
            or not np.allclose(prob.sum(axis=1, dtype=np.float64), 1., atol=2e-6, rtol=0)):
        raise ValueError("expected normalized categorical probabilities [N,C]")
    # Full multiclass Brier, including both components of binary recovery.
    residual = prob.astype(np.float64, copy=True)
    residual[np.arange(len(y)), y] -= 1.
    brier = np.einsum("ij,ij->i", residual, residual).mean()
    return dict(accuracy=float(np.mean(prob.argmax(axis=1) == y)), brier=float(brier))


def compare(rows_now, names, horizon, truth_now, truth_future, observed, imagined):
    """Field/role errors on common rows against the actual future labels.

    names is the NC61 column sequence (the CONT prefix suffices) or a name
    to index mapping. Constant velocity extrapolates only x and y. All other
    fields persist, including discrete recovery and the animation phase.
    """
    if not isinstance(horizon, (int, np.integer)) or isinstance(horizon, bool) or horizon not in HORIZONS:
        raise ValueError("unexpected diagnostic horizon")
    rows = np.asarray(rows_now)
    if rows.ndim != 3 or rows.shape[1:] != (2, 61) or not len(rows) or rows.dtype.kind not in "iuf":
        raise ValueError("expected perspective-aligned NC61 rows [N,2,61]")
    columns = names if isinstance(names, Mapping) else {name: i for i, name in enumerate(names)}
    if not truth_now or not (truth_now.keys() == truth_future.keys() == observed.keys() == imagined.keys()):
        raise ValueError("field and role inventories must agree")

    result = {}
    for key in truth_now:
        field, role = key
        if role not in _ROLES:
            raise ValueError("unknown probe role")
        x, y, obs, pred = (np.asarray(d[key]) for d in (truth_now, truth_future, observed, imagined))
        if x.shape != (len(rows),) or y.shape != x.shape or obs.shape != pred.shape:
            raise ValueError("unaligned field labels or readouts")
        if field in _CATEGORICAL:
            if (obs.ndim != 2 or any(a.dtype.kind not in "iu" or (a < 0).any()
                                     or (a >= obs.shape[1]).any() for a in (x, y))):
                raise ValueError("invalid categorical labels")
            copied = dict(accuracy=float(np.mean(x == y)), brier=2. * float(np.mean(x != y)))
            scores = dict(observed=_categorical(y, obs), imagined=_categorical(y, pred),
                          persistence=copied, kinematics=copied.copy())
        else:
            if any(a.dtype.kind not in "iuf" or not np.isfinite(a).all() for a in (x, y)):
                raise ValueError("invalid continuous labels")
            x, y = x.astype(np.float64, copy=False), y.astype(np.float64, copy=False)
            copied = _regression(y, x)
            kinetic = copied.copy()
            if field in ("pos_x", "pos_y"):
                kinetic = _regression(y, x + horizon * _velocity(rows, columns, _ROLES[role], field))
            scores = dict(observed=_regression(y, obs), imagined=_regression(y, pred),
                          persistence=copied, kinematics=kinetic)
        result[f"{field}/{role}"] = dict(n=len(rows), **scores)
    return result
