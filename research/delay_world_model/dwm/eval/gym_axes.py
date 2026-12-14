"""Numerical replay diagnostics for a single frozen F1 representation."""
import numpy as np

from . import field_heads, gym_future as future, gym_geometry as geometry, gym_reading as reading


_TIMES = (0, *future.HORIZONS)
_ROLES = ("own", "opponent")


def _panel(panel, features, width, validation):
    games, frames = panel["games"], panel["frames"]
    n = len(games)
    if (not n or games.shape != (n,) or frames.shape != (n,) or n % 2
            or panel["rows"].shape != (n, 28, 2, 61)
            or not np.array_equal(frames[::2], frames[1::2])):
        raise ValueError("expected paired perspective rows")
    starts = np.flatnonzero(np.r_[True, games[1:] != games[:-1]])
    stride = n // len(starts)
    if (len(starts) < 2 or (validation and len(starts) % 2) or stride % 2
            or not np.array_equal(games, np.repeat(np.arange(len(starts)), stride))):
        raise ValueError("expected equal contiguous blocks of paired anchors per game")
    if (features.keys() != set(_TIMES) or panel["truth"].keys() != set(_TIMES)
            or any(z.shape != (n, width) for z in features.values())):
        raise ValueError("misaligned endpoint matrices")
    return (starts[:, None] + [0, 1]).ravel()


def _decode(state, parts, device):
    """Pack only one horizon (or the four present conditions) at a time."""
    pred = field_heads.predict(state, np.concatenate(parts), device)
    n = len(parts[0])
    return [{key: v[i:i+n] for key, v in pred.items()} for i in range(0, n*len(parts), n)]


def _present(train, valid, x, y, changed, heads, device, checks):
    if changed.keys() != {f"{f}/{r}" for f in ("action_frame", "facing") for r in _ROLES}:
        raise ValueError("expected both perturbations for each role")
    sensitivity = {k: geometry.sensitivity(y, z) for k, z in changed.items()}
    for slot, role in enumerate(_ROLES):
        zeros = int(np.count_nonzero(valid["rows"][:, 15, slot, 13] == 0))
        sensitivity[f"facing/{role}"]["zero_facing"] = zeros
    rebuilt = geometry.pca(x, y)
    noisy = geometry.noise(x, y, np.random.default_rng(0).standard_normal(y.shape))
    pca = {k: dict(metadata=meta, readouts={}) for k, (_, meta) in rebuilt.items()}
    noise = dict(sensitivity=geometry.sensitivity(y, noisy), readouts={})
    info = {}
    parts = [y, *(z for z, _ in rebuilt.values()), noisy]
    classes = valid["classes"]

    def evaluate(pred):
        return reading.evaluate(valid["truth"][0], pred, classes, train["truth"][0])

    for name, state in heads.items():
        present, *projected, disturbed = _decode(state, parts, device)
        info[name] = evaluate(present)
        checks[name] = reading.constraints(present, classes)
        for k, pred in zip(pca, projected):
            pca[k]["readouts"][name] = evaluate(pred)
        noise["readouts"][name] = evaluate(disturbed)
    return info, dict(sensitivity=sensitivity, pca=pca, noise=noise)


def _layer_norm(z):
    centered = z - z.mean(1, keepdims=True, dtype=np.float64)
    return centered / np.sqrt(np.mean(centered**2, axis=1, keepdims=True) + 1e-5)


def _horizon(h, x, y, valid, columns, heads, device, raw, smooth, checks):
    key = str(h)
    forecasts = {"ridge": future.predict_transition(future.fit_transition(x[0], x[h]), y[0])}
    if raw is not None:
        forecasts["native"] = future.denormalize_jepa(raw, x[h])
    reports = {kind: dict(latent=future.latent_errors(y[0], y[h], z), readouts={})
               for kind, z in forecasts.items()}
    smooth["ridge"][key] = reports["ridge"]
    observed = checks["observed"][key] = {}
    checks["ridge"][key] = {}
    violations = {"ridge": checks["ridge"][key]}
    if raw is not None:
        mse = float(np.mean((_layer_norm(raw) - _layer_norm(y[h]))**2))
        reports["native"].update(horizon=h, layer_norm_mse=mse)
        smooth["native"] = reports["native"]
        checks["native"] = dict(horizon=h, readouts={})
        violations["native"] = checks["native"]["readouts"]

    for name, state in heads.items():
        actual, *imagined = _decode(state, [y[h], *forecasts.values()], device)
        observed[name] = reading.constraints(actual, valid["classes"])
        for kind, pred in zip(forecasts, imagined):
            violations[kind][name] = reading.constraints(pred, valid["classes"])
            reports[kind]["readouts"][name] = future.compare(
                valid["rows"][:, 15], columns, h, valid["truth"][0], valid["truth"][h],
                actual, pred)


def measure(train, valid, x, y, changed, heads, buttons, sticks, columns, device, native=None):
    """Measure five separate axes on aligned, disjoint gym_inputs panels."""
    if heads.keys() != {"linear", "mlp"} or any(s["head"] != k for k, s in heads.items()):
        raise ValueError("expected the two named frozen probes")
    if train["classes"] != valid["classes"]:
        raise ValueError("different field codecs")
    if native is not None and (isinstance(native["horizon"], bool)
                               or native["horizon"] not in (1, 4)
                               or np.shape(native["raw"]) != y[0].shape):
        raise ValueError("invalid native prediction or horizon")
    width = x[0].shape[1]
    ref = _panel(train, x, width, False)
    _panel(valid, y, width, True)
    # Game indices restart at zero in each split. Exclude source games only
    # for the within-training calibration queries, never for validation.
    games = train["games"]
    nearest = geometry.plausibility(x[0], y[0], x[0][ref], games, games[ref])
    classes = valid["classes"]
    checks = dict(truth={str(h): reading.constraints(valid["truth"][h], classes) for h in _TIMES},
                  observed={"0": {}}, ridge={}, native=None)
    information, intensity = _present(train, valid, x[0], y[0], changed, heads, device,
                                      checks["observed"]["0"])
    alignment = reading.alignment(y[0], valid["truth"][0], train["truth"][0], classes, buttons, sticks)
    smooth = dict(ridge={}, native=None)
    for h in future.HORIZONS:
        raw = native["raw"] if native is not None and h == native["horizon"] else None
        _horizon(h, x, y, valid, columns, heads, device, raw, smooth, checks)
    return dict(information=information, intensity=intensity, smoothness=smooth,
                alignment=alignment, plausibility=dict(nearest=nearest, constraints=checks))
