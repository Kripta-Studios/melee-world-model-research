"""Independent arithmetic verification of the F1 matrices, using aggregate statistics only.

Neither the readout code nor the game datasets are used. Accumulate both views
of the same game before bootstrapping. This reproduces a conditional diagnostic,
not a new experiment or a model decision.
"""
from argparse import ArgumentParser
from hashlib import sha256
from io import BytesIO
from itertools import product
import json
import math
import os
from pathlib import Path
import re
from zipfile import ZipFile

import numpy as np

HERE = Path(__file__).resolve().parent
F1 = HERE.parent / "F1"
PIN = "226f9da9137b84456e410d1568063f4da67e57a60991b2d1ebbc266304776720"
R = 10000
N = 128
VIEWS, PER_VIEW = 2, 16
FAMILIES = ("inv", "noinv", "invperm")
SEEDS = (0, 1, 2)
SINGLE = ("inv64", "rnd64", "sup64", "rec", "sig", "inv_k4", "rnd128", "rnd_l0")
NAMES = ("l0_s1", *(s + "_s0" for s in SINGLE),
         *(f"{g}_s{i}" for g in FAMILIES for i in SEEDS))
CATEGORICAL = {"action": 179, "facing": 3, "jumps_left": 7, "recovery": 2}
SCALARS = ("action_frame", "hitlag_left", "hitstun_left", "pos_x", "pos_y", "shield",
           "vel_air_x_self", "vel_ground_x_self", "vel_x_attack", "vel_y_attack", "vel_y_self")
KEYS = {**CATEGORICAL, **dict.fromkeys(SCALARS, 0)}
LAYOUT = tuple(product(("h_pre", "z_post"), ("linear", "mlp"), ("own", "opponent"), KEYS))
BASE = ("n", "base_loss", "loss")
CATS = BASE + ("known", "correct_known", "unseen", "other", "correct")
CONT = BASE + ("shifted", "shifted2", "y", "y2", "abs_error")
FIXED = ("n", "base_loss", "known", "unseen", "other", "y", "y2", "shifted", "shifted2")
ABS, REL = 2e-11, 2e-10


def demand(valid, label):
    if not valid:
        raise ValueError(label)


def digest(blob):
    return sha256(blob).hexdigest()


def canonical(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, allow_nan=False,
                      separators=(",", ":")).encode("utf-8")


def read(name, pin):
    f = F1 / name
    demand(f.resolve(strict=True) == f and f.is_file() and not f.is_symlink(), "linked input")
    raw = f.read_bytes()
    demand(digest(raw) == pin, "checksum " + name)
    return raw


def inputs():
    manifest = json.loads(read("manifest.json", PIN))
    check = "manifest.json.sha256"
    demand(read(check, digest((PIN + "\n").encode())) == (PIN + "\n").encode(), "manifest")
    demand(manifest["selection"] is None and manifest["status"] == "provisional", "F1 phase")
    raw = read("probes.json", manifest["hashes"]["probes.json"])
    q = json.loads(raw)
    demand(canonical(q) == raw and q["schema"] == "dwm-matrix-probes/1" and
           q["selection"] is None and q["phase"] == "F1" and q["queue_regime"] == "proxy offline",
           "matrix identity")
    pin = manifest["hashes"]["probes.by_game.npz"]
    demand(q["by_game"] == dict(axes=["game", "perspective"], file="probes.by_game.npz",
                                 sha256=pin, unit="game"), "summary axes")
    return q, read("probes.by_game.npz", pin), manifest["hashes"]["probes.json"]


def control(name):
    if name in ("l0_s1", "rnd_l0_s0"):
        return "rnd_l0_s0"
    if name in ("inv64_s0", "sup64_s0", "rnd64_s0"):
        return "rnd64_s0"
    return "rnd128_s0"


def panel(q):
    demand(q["design"]["bootstrap"] == dict(confidence=.95, replicates=R, seed=0, unit="game")
           and q["replicates"] == R and q["design"]["standardize"] == "train_only" and
           q["design"]["anchors_per_game"] == PER_VIEW and q["estimate"] == "game percentile paired",
           "resampling protocol")
    demand(set(q["models"]) == set(NAMES) and q["controls"] == {n: control(n) for n in NAMES}
           and q["classes"] == KEYS, "matrix or control")
    prior = set()
    for part, split, size, seed in (("train", "rpar_train", 512, 0), ("validation", "val_a", N, 20261212)):
        block = q[part]
        ids = block["game_sha1"]
        demand(block["games"] == size and block["seed"] == seed and block["split"] == split
               and block["observations"] == size * VIEWS * PER_VIEW and block["anchors"] == size * PER_VIEW,
               "panel sizes")
        demand(len(ids) == size and ids == sorted(set(ids)) and not prior.intersection(ids)
               and all(re.fullmatch(r"[a-f0-9]{40}", s) for s in ids), "overlap or unordered games")
        prior.update(ids)
    demand((len(q["table"]), len(q["seed_means"]), len(q["contrasts"])) == (2160, 360, 1080),
           "matrix coverage")


def weights():
    # Draw once. The leading row is the original unrepeated sample.
    draws = np.random.default_rng(0).choice(N, size=(R, N), replace=True)
    w = np.zeros((R + 1, N), dtype=np.float64)
    w[0] = 1
    np.add.at(w[1:], (np.arange(R)[:, None], draws), 1)
    demand(np.all(w.sum(axis=1) == N), "wrong resample size")
    return w


def validate_group(g, categorical):
    demand(set(g) == set(CATS if categorical else CONT), "per-game columns")
    demand(all(v.shape == (N, VIEWS) and v.dtype == np.float64 and np.isfinite(v).all()
               for v in g.values()), "incomplete views")
    demand(np.all(g["n"] == PER_VIEW) and np.all(g["base_loss"] >= 0) and
           np.all(g["loss"] >= 0), "denominators or loss")
    if categorical:
        for k in ("known", "correct_known", "unseen", "other", "correct"):
            v = g[k]
            demand(np.all((v >= 0) & (v <= PER_VIEW) & (v == np.floor(v))), "invalid count")
        demand(np.all(g["known"] + g["other"] == g["n"]) and
               np.all(g["correct_known"] <= g["known"]) and np.all(g["correct_known"] <= g["correct"]) and
               np.all(g["correct"] - g["correct_known"] <= g["other"]), "known or other count")
    else:
        demand(np.all(g["abs_error"] >= 0) and np.all(g["y2"] >= 0) and
               np.all(g["shifted2"] >= 0), "regression moments")


def div(x, y):
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(y > 0, x / y, np.nan)


def scores(s, categorical):
    skill = 1 - div(s["loss"], s["base_loss"])
    if categorical:
        return dict(skill=skill, accuracy=s["correct"]/s["n"],
                    accuracy_known=div(s["correct_known"], s["known"]),
                    brier=s["loss"]/s["n"], other_rate=s["other"]/s["n"],
                    unseen_rate=s["unseen"]/s["n"])
    ss = s["shifted2"] - s["shifted"]**2 / s["n"]
    ss = np.where(ss <= 64 * np.finfo(float).eps * s["shifted2"], 0., ss)
    return dict(skill=skill, r2=1-div(s["loss"], ss), mae=s["abs_error"]/s["n"],
                rmse=np.sqrt(s["loss"]/s["n"]))


def interval(x):
    demand(x.shape == (R+1,), "missing resamples")
    point = float(x[0]) if np.isfinite(x[0]) else None
    samples = x[1:][np.isfinite(x[1:])]
    bounds = None
    if point is not None and len(samples):
        # Linear interpolation between order statistics, implemented here directly.
        p = np.array([.025, .975]) * (len(samples) - 1)
        lo, hi = np.floor(p).astype(int), np.ceil(p).astype(int)
        at = np.partition(samples, np.unique(np.r_[lo, hi]))
        bounds = (at[lo] + (p-lo) * (at[hi]-at[lo])).tolist()
    return dict(value=point, ci95=bounds, valid=len(samples), undefined=R-len(samples))


def reproduce(actual, published, label):
    demand(set(actual) == set(published), "metrics " + label)
    for k, x in actual.items():
        obs, pred = interval(x), published[k]
        demand(set(obs) == set(pred) and all(type(pred[j]) is int and pred[j] == obs[j]
                                             for j in ("valid", "undefined")), "counts " + label)
        for key in ("value", "ci95"):
            a, b = obs[key], pred[key]
            if a is None:
                demand(b is None, "undefined " + label)
            else:
                demand(b is not None and np.shape(a) == np.shape(b) and
                       np.allclose(a, b, atol=ABS, rtol=REL, equal_nan=False), f"{label} {k} {key}")
    return len(actual)


def replay_group(archive, paths, k, is_cat, fixed):
    values = {}
    for stat in (CATS if is_cat else CONT):
        name = k + "/" + stat + ".npy"
        demand(name in paths, "missing or duplicated statistic")
        paths.remove(name)
        with archive.open(name) as f:
            values[stat] = np.lib.format.read_array(f, allow_pickle=False)
            demand(f.read(1) == b"", "trailing data")
    validate_group(values, is_cat)
    for stat in FIXED:
        if stat in values:
            demand(np.array_equal(fixed.setdefault(stat, values[stat]), values[stat]),
                   "target statistics changed " + k)
    return {stat: v[:, 0] + v[:, 1] for stat, v in values.items()}


def margin(by_game):
    demand(by_game.shape == (N,) and np.all(by_game == np.rint(by_game)), "game margin")
    n = len(SEEDS) * VIEWS * PER_VIEW
    total = int(by_game.sum())
    deleted = (total - by_game) * (100 / ((N-1) * n))
    return dict(correct_difference=total, all_windows=N*n, pp=100*total/(N*n),
                more=int(np.count_nonzero(by_game > 0)), same=int(np.count_nonzero(by_game == 0)),
                fewer=int(np.count_nonzero(by_game < 0)),
                leave_one_game_out_pp=[float(deleted.min()), float(deleted.max())])


def diagnostics(groups, q, suffix):
    report = {}
    for name in NAMES:
        v = groups[name]
        errors = v["n"] - v["correct"]
        row = q["table"][name + "/" + suffix]
        report[name] = dict(errors=int(errors.sum()), total=int(v["n"].sum()),
                            games_with_errors=int(np.count_nonzero(errors)),
                            max_errors_per_game=int(errors.max()), other=int(v["other"].sum()),
                            unseen=int(v["unseen"].sum()), control=control(name),
                            accuracy=row["scores"]["accuracy"], brier=row["scores"]["brier"],
                            skill=row["scores"]["skill"],
                            random_minus_model=row.get("random_minus_model", {}).get("accuracy"))
    def hits(family):
        return sum(groups[f"{family}_s{s}"]["correct"] for s in SEEDS)
    paired = {}
    for rhs in ("noinv", "invperm"):
        stat = margin(hits("inv") - hits(rhs))
        contrast = q["contrasts"][f"inv_minus_{rhs}/avg/{suffix}"]["accuracy"]
        demand(math.isclose(stat["pp"], 100 * contrast["value"], abs_tol=ABS), "contrast sign")
        paired[rhs] = dict(**stat, nominal_ci95_pp=[100*x for x in contrast["ci95"]])
    return dict(single=report, paired=paired)


def audit(q, raw):
    panel(q)
    draws = weights()
    validated, metrics, gaps = 0, 0, 0
    diagonals, references = {}, {}
    with ZipFile(BytesIO(raw)) as z:
        paths = set(z.namelist())
        demand(len(paths) == len(z.infolist()) == 17280, "NPZ members")
        for rep, head, role, field in LAYOUT:
            suffix = "/".join([rep, head, role, field])
            cat = bool(KEYS[field])
            fixed = references.setdefault((role, field), {})
            groups, values = {}, {}
            for name in NAMES:
                key = name + "/" + suffix
                row = q["table"][key]
                demand(all(row[k] == v for k, v in dict(model=name, field=field, head=head,
                       representation=rep, role=role, classes=KEYS[field]).items()), "matrix row identity")
                groups[name] = replay_group(z, paths, key, cat, fixed)
            # Stack the game's two views first. Every column uses the same vector of game counts.
            columns = [(n, stat) for n in NAMES for stat in groups[n] if stat not in ("y", "y2")]
            block = draws @ np.column_stack([groups[n][stat] for n, stat in columns])
            sums = {n: {} for n in NAMES}
            for i, (n, stat) in enumerate(columns):
                sums[n][stat] = block[:, i]
            for n in NAMES:
                values[n] = scores(sums[n], cat)
                name = n + "/" + suffix
                metrics += reproduce(values[n], q["table"][name]["scores"], name)
                validated += 1

            def compare(first, second, published, label):
                diff = {m: v-values[second][m] for m, v in values[first].items()}
                return reproduce(diff, published, label)

            for n in NAMES:
                row = q["table"][n + "/" + suffix]
                demand(("random_minus_model" in row) == (control(n) != n), "wrong random comparator")
                if control(n) != n:
                    metrics += compare(control(n), n, row["random_minus_model"], "random " + n + "/" + suffix)
                    gaps += 1
            for g in FAMILIES:
                avg = g + "_avg"
                values[avg] = {m: sum(values[f"{g}_s{s}"][m] for s in SEEDS) / len(SEEDS)
                               for m in values[g + "_s0"]}
                key = avg + "/" + suffix
                metrics += reproduce(values[avg], q["seed_means"][key], key)
                validated += 1
            for rhs, levels in (("invperm", ("s0", "s1", "s2", "avg")),
                                ("noinv", ("s0", "s1", "s2", "avg")), ("inv_k4", ("s0",))):
                for level in levels:
                    key = f"inv_minus_{rhs}/{level}/{suffix}"
                    metrics += compare("inv_" + level, rhs + "_" + level, q["contrasts"][key], key)
                    validated += 1
            if (head, role, field) == ("mlp", "own", "action"):
                diagonals[rep] = diagnostics(groups, q, suffix)
        demand(not paths, "unused NPZ statistics")
    demand((validated, gaps, metrics) == (3600, 1800, 24480), "incomplete reproduction")
    return dict(rows=2160, control_differences=gaps, means=360, contrasts=1080, intervals=metrics,
                groups=N, replicates=R, views=VIEWS, anchors_per_game=PER_VIEW,
                training_games=512, matched_game_identifiers=0, diagnostics=diagonals)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--guardar", action="store_true")
    args = parser.parse_args()
    q, raw, pin = inputs()
    result = audit(q, raw)
    demand(inputs()[2] == pin, "source changed during verification")
    result.update(schema="dwm/F1/arithmetic-check/1", manifest_sha256=PIN, probes_sha256=pin,
                  by_game_sha256=digest(raw), script_sha256=digest(Path(__file__).read_bytes()),
                  absolute_tolerance=ABS, relative_tolerance=REL, selection=None,
                  conditional_on_fixed_models_readouts_and_anchors=True, regenerable=True)
    data = canonical(result)
    if args.guardar:
        path = HERE / ("comprobacion_" + digest(data)[:16] + ".json")
        if not path.exists():
            with path.open("xb") as f:
                f.write(data)
                f.flush()
                os.fsync(f.fileno())
        demand(path.resolve(strict=True) == path and path.read_bytes() == data, "output changed")
        print(path.name, digest(data))
    print(canonical({k: v for k, v in result.items() if k != "diagnostics"}).decode())
    for key, d in result["diagnostics"].items():
        print(key, "errors", {m: v["errors"] for m, v in d["single"].items()})
        print(key, d["paired"])


if __name__ == "__main__":
    main()
