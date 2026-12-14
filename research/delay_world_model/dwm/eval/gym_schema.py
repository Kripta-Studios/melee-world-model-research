"""Validate the separate Melee gym diagnostics before publication or gate closure."""
from functools import lru_cache
import math
from numbers import Integral, Real
import re

from .field_scores import EXTRA_FIELDS, FIELDS


_STEPS = {"0", "500", "1000", "2000", "4000", "final"}
_L0 = {"l0_s1", "rnd_l0_s0"}
_MATRIX = ({f"{arm}_s{s}" for arm in ("inv", "noinv", "invperm") for s in range(3)}
           | {f"{arm}_s0" for arm in ("sig", "rec", "inv64", "sup64", "inv_k4", "rnd64", "rnd128")})
_NATIVE = {"inv", "noinv", "invperm", "rec", "sig", "inv64", "inv_k4"}
_DISTS = {"replays", "simtraj", "bank"}
_AXES = {"information", "intensity", "smoothness", "alignment", "plausibility"}
_HEADS = {"linear", "mlp"}
_ROLES = ("own", "opponent")
_KEYS = {f"{field}/{role}": field for field in FIELDS + EXTRA_FIELDS for role in _ROLES}
_CHANGES = {f"{field}/{role}" for field in ("action_frame", "facing") for role in _ROLES}
_CATEGORICAL = {"action", "jumps_left", "facing", "recovery"}
_FUTURE = {"1", "2", "4", "6", "12"}
_TIMES = _FUTURE | {"0"}


def _require(ok, reason):
    if not ok:
        raise ValueError(reason)


def _keys(row, expected):
    _require(isinstance(row, dict) and row.keys() == expected, "missing or unexpected gym fields")


def _number(v, lo=None, hi=None, *, nullable=False):
    if nullable and v is None:
        return
    _require(isinstance(v, Real) and not isinstance(v, bool) and math.isfinite(v)
             and (lo is None or v >= lo) and (hi is None or v <= hi), "invalid gym metric")


def _count(v, lo=0, hi=None):
    _require(isinstance(v, Integral) and not isinstance(v, bool)
             and v >= lo and (hi is None or v <= hi), "invalid gym count")


def _same(x, y):
    _number(x)
    _require(math.isclose(x, y, rel_tol=1e-9, abs_tol=1e-12), "inconsistent derived metric")


@lru_cache(maxsize=512)
def _aggregate(key):
    # Metadata is open-ended at report, distribution and checkpoint level.
    # Catch score aliases there too, including nested camelCase keys.
    name = re.sub("([a-z])([A-Z])", r"\1_\2", key).lower()
    words = set(re.split("[^a-z0-9]+", name))
    return bool(words & {"aggregate", "aggregated", "composite", "overall", "ranking", "score", "scores"})


def _scan(value):
    if isinstance(value, dict):
        for key, child in value.items():
            _require(isinstance(key, str), "gym object keys must be strings")
            _require(not _aggregate(key), "aggregate gym scores are forbidden")
            _scan(child)
    elif isinstance(value, (list, tuple)):
        for child in value:
            _scan(child)
    elif value is not None and not isinstance(value, (str, bool)):
        _number(value)


def _fields(group, n):
    _keys(group, _KEYS.keys())
    for key, field in _KEYS.items():
        row = group[key]
        _count(row["n"], n, n)
        yield field, row


def _heads(group, n):
    _keys(group, _HEADS)
    for head in _HEADS:
        yield from _fields(group[head], n)


def _readouts(group, n):
    for field, row in _heads(group, n):
        _number(row["skill"], hi=1, nullable=True)
        if field in _CATEGORICAL:
            _keys(row, {"n", "skill", "accuracy", "accuracy_known", "brier", "other_rate", "unseen_rate"})
            for key in ("accuracy", "other_rate", "unseen_rate"):
                _number(row[key], 0, 1)
            _number(row["brier"], 0, 2)
            if row["other_rate"] == 1:
                _require(row["accuracy_known"] is None, "no known classes")
            else:
                _number(row["accuracy_known"], 0, 1)
            if field != "action":
                _require(row["other_rate"] == 0, "OTHER only applies to animation")
        else:
            _keys(row, {"n", "skill", "r2", "mae", "rmse"})
            _number(row["r2"], hi=1, nullable=True)
            _number(row["mae"], 0)
            _number(row["rmse"], 0)


def _sensitivity(row, n, facing=False):
    _keys(row, {"n", "absolute", "relative", "scale", "unchanged"} | ({"zero_facing"} if facing else set()))
    _count(row["n"], n, n)
    _count(row["unchanged"], 0, n)
    if facing:
        _count(row["zero_facing"], 0, n)
    _number(row["absolute"], 0)
    _number(row["scale"], 0)
    if row["scale"]:
        _same(row["relative"], row["absolute"] / row["scale"])
    else:
        _require(row["relative"] is None, "undefined relative sensitivity")


def _intensity(axis, n, train_n):
    _keys(axis, {"sensitivity", "pca", "noise"})
    _keys(axis["sensitivity"], _CHANGES)
    for key, row in axis["sensitivity"].items():
        _sensitivity(row, n, key.startswith("facing/"))
    _keys(axis["noise"], {"sensitivity", "readouts"})
    _sensitivity(axis["noise"]["sensitivity"], n)
    _readouts(axis["noise"]["readouts"], n)
    _keys(axis["pca"], {"90", "99"})
    last = 0
    for level in ("90", "99"):
        result = axis["pca"][level]
        _keys(result, {"metadata", "readouts"})
        meta = result["metadata"]
        _keys(meta, {"train_n", "width", "components", "retained", "total_variance", "train_scale"})
        _count(meta["train_n"], train_n, train_n)
        _count(meta["width"], 1)
        _count(meta["components"], last, meta["width"])
        _number(meta["train_scale"], 0)
        _number(meta["total_variance"], 0)
        _same(meta["total_variance"], meta["train_scale"]**2)
        if meta["total_variance"]:
            _require(meta["components"] > 0, "missing PCA components")
            _number(meta["retained"], int(level)/100 - 1e-12, 1)
        else:
            _require(meta["components"] == 0 and meta["retained"] is None, "constant PCA")
        if level == "99":
            first = axis["pca"]["90"]["metadata"]
            _require(meta["width"] == first["width"] and meta["total_variance"] == first["total_variance"],
                     "PCA training panel differs")
        last = meta["components"]
        _readouts(result["readouts"], n)
    return meta["width"]


def _forecast(result, n, width, *, native=False):
    _keys(result, {"latent", "readouts"} | ({"horizon", "layer_norm_mse"} if native else set()))
    latent = result["latent"]
    _keys(latent, {"n", "width", "persistence_mse", "imagined_mse", "skill_vs_persistence"})
    _count(latent["n"], n, n)
    _count(latent["width"], width, width)
    _number(latent["persistence_mse"], 0)
    _number(latent["imagined_mse"], 0)
    if latent["persistence_mse"]:
        _same(latent["skill_vs_persistence"], 1. - latent["imagined_mse"] / latent["persistence_mse"])
    else:
        _require(latent["skill_vs_persistence"] is None, "undefined persistence skill")
    for field, row in _heads(result["readouts"], n):
        _keys(row, {"n", "observed", "imagined", "persistence", "kinematics"})
        for name in ("observed", "imagined", "persistence", "kinematics"):
            metrics = row[name]
            if field in _CATEGORICAL:
                _keys(metrics, {"accuracy", "brier"})
                _number(metrics["accuracy"], 0, 1)
                _number(metrics["brier"], 0, 2)
            else:
                _keys(metrics, {"mae", "rmse", "mse", "r2"})
                _number(metrics["mae"], 0)
                _number(metrics["mse"], 0)
                _same(metrics["rmse"], math.sqrt(metrics["mse"]))
                _number(metrics["r2"], hi=1, nullable=True)


def _violations(rows):
    for field, row in rows:
        _keys(row, {"n", "rule", "violations", "rate"})
        rule = row["rule"]
        if field in _CATEGORICAL:
            _require(isinstance(rule, str) and re.fullmatch("integer_code_0_to_[1-9][0-9]*", rule),
                     "missing discrete constraint")
        elif field == "shield":
            _require(rule == "shield_0_to_60", "missing shield constraint")
        elif field in ("hitlag_left", "hitstun_left"):
            _require(rule == "remaining_frames_nonnegative", "missing timer constraint")
        else:
            _require(rule is row["violations"] is row["rate"] is None, "unexpected physical rule")
            continue
        _count(row["violations"], 0, row["n"])
        _same(row["rate"], row["violations"] / row["n"])


def _axes(axes, *, replay, expected_native):
    _keys(axes, _AXES)
    plaus = axes["plausibility"]
    _keys(plaus, {"nearest", "constraints"})
    near = plaus["nearest"]
    _keys(near, {"n", "train_n", "train_games", "reference_games", "reference_n", "mean", "median",
                 "p95", "reference_mean", "reference_median", "outside", "fraction_outside"})
    n, m = near["n"], near["train_n"]
    _count(n, 2)
    _count(m, 2)
    _count(near["train_games"], 2, m)
    _count(near["reference_games"], near["train_games"], near["train_games"])
    _count(near["reference_n"], 2*near["train_games"], 2*near["train_games"])
    if replay:
        _require((n, m, near["train_games"]) == (4096, 16384, 512), "wrong replay panel")
    for key in ("mean", "median", "p95", "reference_mean", "reference_median"):
        _number(near[key], 0)
    _count(near["outside"], 0, n)
    _same(near["fraction_outside"], near["outside"] / n)
    _readouts(axes["information"], n)
    width = _intensity(axes["intensity"], n, m)

    align = axes["alignment"]
    _keys(align, {"pairs", "physical", "buttons", "main_stick", "zero_scale"})
    _count(align["pairs"], n//2, n//2)
    _require(n % 2 == 0 and isinstance(align["zero_scale"], list)
             and all(key in _KEYS for key in align["zero_scale"]), "invalid alignment panel")
    for key in ("physical", "buttons", "main_stick"):
        _number(align[key], -1, 1, nullable=True)
    if align["zero_scale"]:
        _require(align["physical"] is None, "zero scale in physical alignment")

    smooth, checks = axes["smoothness"], plaus["constraints"]
    _keys(smooth, {"ridge", "native"})
    _keys(checks, {"truth", "observed", "ridge", "native"})
    _keys(smooth["ridge"], _FUTURE)
    _keys(checks["ridge"], _FUTURE)
    _keys(checks["truth"], _TIMES)
    _keys(checks["observed"], _TIMES)
    for h in _TIMES:
        _violations(_fields(checks["truth"][h], n))
        _violations(_heads(checks["observed"][h], n))
    for h in _FUTURE:
        _forecast(smooth["ridge"][h], n, width)
        _violations(_heads(checks["ridge"][h], n))
    native = smooth["native"]
    if native is None:
        _require(not expected_native and checks["native"] is None, "missing or inconsistent native forecast")
    else:
        _keys(checks["native"], {"horizon", "readouts"})
        _count(native["horizon"], 1, 4)
        _count(checks["native"]["horizon"], 1, 4)
        _require(native["horizon"] in (1, 4) and native["horizon"] == checks["native"]["horizon"]
                 and expected_native in (None, native["horizon"]), "unexpected native forecast")
        _number(native["layer_norm_mse"], 0)
        _forecast(native, n, width, native=True)
        _violations(_heads(checks["native"]["readouts"], n))


def _digest(value):
    _require(isinstance(value, str) and re.fullmatch("[0-9a-fA-F]{64}", value), "invalid SHA-256")


def _measurements(section, distribution, fixture):
    measurements = section["measurements"]
    _require(isinstance(measurements, dict) and measurements, "empty distribution")
    replay = distribution == "replays" and not fixture
    if not fixture:
        _keys(measurements, _MATRIX | _L0)
    if replay:
        for key, games in (("train", 512), ("validation", 128)):
            _count(section[key]["games"], games, games)
            _count(section[key]["observations"], 32*games, 32*games)
    for model, snapshots in measurements.items():
        _require(model and isinstance(snapshots, dict) and snapshots, "missing model snapshots")
        if fixture:
            _require(snapshots.keys() <= _STEPS, "unexpected fixture step")
        else:
            _keys(snapshots, {"final"} if model in _L0 else _STEPS)
        alias = model.rsplit("_s", 1)[0]
        for step, entry in snapshots.items():
            _digest(entry["encoder_sha256"])
            if model == "rnd_l0_s0":
                _require(entry["checkpoint_sha256"] is None, "unexpected historical random checkpoint")
            else:
                _digest(entry["checkpoint_sha256"])
            _keys(entry["representations"], {"h_pre", "z_post"})
            for rep, axes in entry["representations"].items():
                horizon = 0
                if rep == "z_post" and alias in _NATIVE:
                    horizon = 4 if alias == "inv_k4" else 1
                elif fixture and model not in _MATRIX | _L0:
                    horizon = None
                try:
                    _axes(axes, replay=replay, expected_native=horizon)
                except (KeyError, TypeError, ValueError) as exc:
                    raise ValueError(f"{distribution}/{model}/{step}/{rep}: {exc}") from exc


def validate(doc, *, complete=False, fixture=False):
    """Validate a gym report in memory. The closing gate requires three measured distributions.

    Fixture mode allows a small synthetic roster and panel. It never relaxes
    the required axes, fields, roles, horizons, probe heads or closing status.
    """
    try:
        _scan(doc)
        _require(doc["schema"] == "dwm-gym/1" and isinstance(doc["phase"], str)
                 and re.fullmatch("F1|F2(?:-[0-9]+)?", doc["phase"]), "unexpected gym version or phase")
        sections = doc["distributions"]
        _keys(sections, _DISTS)
        for name, section in sections.items():
            if section["status"] == "pending":
                _require(not complete and name != "replays", "required distribution is pending")
                _require(section.get("measurements") in (None, {}), "pending distribution has measurements")
            else:
                _require(section["status"] == "done", "unknown gym status")
                _measurements(section, name, fixture)
    except (KeyError, TypeError, AttributeError, IndexError, OverflowError) as exc:
        raise ValueError(f"malformed gym report: {exc}") from exc
