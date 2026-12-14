"""M-PERM-obs. Temporal predictability on train and paired readability on V_a."""
from __future__ import annotations

import argparse
from itertools import product
import os
from pathlib import Path

import numpy as np
import torch

from dwm.data import leak, mirror, windows
from dwm.eval import panels, probe_heads
from dwm.eval.field_scores import FIELDS, FAMILIES, interval
from dwm.eval.persistence import LAGS, Persistence
from dwm.eval.perm_statistics import associations, family_means
from dwm.registry import access
from dwm.registry.records import code_revision, file_sha, sha
from dwm.train import matrix_source, pilot, recipes


PAIR = ("inv_s0", "inv_k4_s0")


def study_design(persistence_split, probe_split, games, lags, compare):
    access.require(persistence_split, phase="F1", record=False)
    access.require(probe_split, phase="F1", record=False)
    if (persistence_split != "train" or probe_split != "val_a" or games != 128
            or tuple(lags) != LAGS or tuple(compare) != PAIR):
        raise ValueError("unapproved temporal study design")
    access.require("train", phase="F1")


def paired_budget(configs, runs):
    a, b = [configs[k] for k in ("inv", "inv_k4")]
    allowed = {"alias": ("inv", "inv_k4"), "horizon.latent": (1, 4), "pilot.train_seeds": ([0, 1, 2], [0])}
    if set(a) != set(b) or {k: (a[k], b[k]) for k in a if a[k] != b[k]} != allowed:
        raise ValueError("unmatched intervention configurations")
    x, y = runs
    common = ("parameters", "initial_encoder_sha256", "first_draw", "inputs", "train_index_sha",
              "code_rev", "budget_sha256", "updates", "positions", "iterations", "environment", "seed")
    if (any(x[k] != y[k] for k in common) or x["seed"] != 0 or x["updates"] != 5000
            or x["positions"] != 640000 or x["parameters"]["total"]["trainable"] != 1487270):
        raise ValueError("unmatched exposure, parameters or training environment")
    return dict(models=PAIR, changes=allowed, parameters=x["parameters"]["total"], seed=x["seed"],
                updates=x["updates"], positions=x["positions"], initial_encoder_sha256=x["initial_encoder_sha256"],
                first_draw_sha256=sha(x["first_draw"]), train_index=x["train_index_sha"],
                budget_sha256=x["budget_sha256"], label="latent prediction horizon")


def intervention(m, exp):
    records = []
    for key in PAIR:
        row = m["runs"][key]
        path = Path(row["directory"]) / "run.json"
        if path.is_symlink() or file_sha(path) != row["run_sha256"]:
            raise ValueError("changed run record")
        records.append(recipes.parse(path))
    cfg = matrix_source.sealed(exp / "budget.json")["frozen"]["effective_configs"]
    return paired_budget(cfg, records)


def draws(n, cfg, train):
    """Reuse the validation resampling exactly. Use an independent train stream."""
    settings = dict(cfg)
    if train:
        settings["seed"] = np.random.SeedSequence(settings["seed"], spawn_key=(1,))
    return np.vstack((np.ones(n), probe_heads.bootstrap_weights(n, settings)))


def temporal(panel, info, classes, weights):
    if panel.split != "rpar_train" or len(panel.games) != 512:
        raise ValueError("the persistence estimator only accepts the training panel")
    leak.compare_train_key(info, panel.games)
    e = leak.authority()
    vocab = leak.e1_module("data").Vocab(info["vocab"])
    if classes != {name: {"action": vocab.n_act, "facing": 3, "jumps_left": 7}.get(name, 0)
                   for name in FIELDS}:
        raise ValueError("invalid physical field encoding")
    p = Persistence({name: classes[name] for name in FIELDS})
    for i, size in enumerate(panel.lengths):
        parts = [panel.gather(np.array([i]), np.arange(lo, min(lo+windows.MAX_CHUNK, size))[None, :])[0]
                 for lo in range(0, size, windows.MAX_CHUNK)]
        x = parts[0] if len(parts) == 1 else np.concatenate(parts)
        values = {k: x[..., e.CONT.index(k)] for k in FIELDS if classes[k] == 0}
        values.update(action=vocab.act(torch.from_numpy(x[..., e.I_ACT])).numpy(),
                      facing=x[..., e.I_FAC]+1, jumps_left=x[..., e.I_JMP])
        p.add(values)
    expected = 2*np.maximum(panel.lengths[:, None]-np.array(LAGS), 0)
    if not np.array_equal(expected, p.pairs):
        raise ValueError("incorrect within-game coverage")
    return p.evaluate(weights), p.pairs.sum(axis=0).tolist()


def gap(random_skill, model_skill):
    """Positive values mean the trained representation is less readable."""
    return np.subtract(random_skill, model_skill)


def estimates(x, labels):
    if x.ndim != 2 or x.shape[1] != len(labels):
        raise ValueError("inconsistent field axis")
    return {f: interval(col[0], col[1:]) for f, col in zip(labels, x.T)}


def aligned(current, previous):
    if (current["valid"] != previous["valid"] or current["undefined"] != previous["undefined"]):
        raise ValueError("a bootstrap replicate changed status")
    for item in ("value", "ci95"):
        a, b = current[item], previous[item]
        if a is None or b is None:
            if a is not b:
                raise ValueError("incorrectly defined skill")
        elif not np.allclose(a, b, rtol=2e-12, atol=2e-12):
            raise ValueError("skill or bootstrap interval diverges from T-F1-04")


def skills(z, names, view, weights):
    """Pair ports within a game, then pool sums before dividing in each draw."""
    base, scores = None, {}
    for model in names:
        loss, denom = [], []
        for field in FIELDS:
            key = f"{model}/{view}/{field}/"
            n, a, b = [z[key+k] for k in ("n", "loss", "base_loss")]
            if (n.shape != (weights.shape[1], 2) or not np.all(n == 16)
                    or any(v.shape != n.shape or not np.isfinite(v).all() or (v < 0).any() for v in (a, b))):
                raise ValueError("inconsistent paired probe summaries")
            loss.append(a.sum(axis=1, dtype=np.float64))
            denom.append(b.sum(axis=1, dtype=np.float64))
        d = np.column_stack(denom)
        if base is None:
            base = d
            total = weights @ base
        elif not np.array_equal(base, d):
            raise ValueError("models do not share the constant predictor")
        scores[model] = 1. - np.divide(weights @ np.column_stack(loss), total,
                                       out=np.full_like(total, np.nan), where=total > 0)
    return scores


def analyze(p, delta):
    return dict(fields=estimates(delta, FIELDS), families=estimates(family_means(delta), FAMILIES),
                spearman=associations(FIELDS, p, delta, LAGS))


def by_view(z, d, p, weights, view):
    controls = d["controls"].copy()
    s = skills(z, sorted(controls), view, weights)
    for family in d["design"]["execution"]["seed_groups"]:
        names = [f"{family}_s{i}" for i in range(3)]
        control, = {controls[k] for k in names}
        controls[family+"_avg"] = control
        s[family+"_avg"] = np.mean([s[k] for k in names], axis=0)
    results = {}
    for name in sorted(s):
        control = controls[name]
        r = analyze(p, gap(s[control], s[name]))
        scores = estimates(s[name], FIELDS)
        for field in FIELDS:
            key = f"{name}/{view}/{field}"
            if name.endswith("_avg"):
                aligned(scores[field], d["seed_means"][key]["skill"])
            else:
                aligned(scores[field], d["table"][key]["scores"]["skill"])
                if name != control:
                    aligned(r["fields"][field], d["table"][key]["random_minus_model"]["skill"])
        results[name] = dict(control=control, skill=scores, random_minus_model=r)
    k1, k4 = PAIR
    if controls[k1] != controls[k4]:
        raise ValueError("horizon comparison requires the same random control")
    change = analyze(p, s[k1]-s[k4])
    for field in FIELDS:
        aligned(change["fields"][field], d["contrasts"][f"inv_minus_inv_k4/s0/{view}/{field}"]["skill"])
    return dict(models=results, gap_k4_minus_k1=change)


def run(persistence_split, probe_split, games, lags, encoders, compare, out):
    study_design(persistence_split, probe_split, games, lags, compare)
    exp = Path(os.environ["DWM_EXP"]) / "F1"
    if out.is_symlink() or out.resolve() != (exp / "perm_obs.json").resolve():
        raise ValueError("unexpected persistence destination")
    rev = code_revision()
    m, d, _, catalog, info = panels.checked(encoders)
    match = intervention(m, exp)
    cfg = d["design"]
    torch.set_num_threads(1)
    classes = {name: d["classes"][name] for name in FIELDS}
    with mirror.load("rpar_train", catalog=catalog) as train:
        if train.inputs != d["train"]["inputs"]:
            raise ValueError("training panel changed")
        p, counts = temporal(train, info, classes, draws(512, cfg["bootstrap"], train=True))
    print("verified training pairs", counts, flush=True)
    temporal_stats = {}
    for j, lag in enumerate(LAGS):
        x = p[:, j]
        temporal_stats[str(lag)] = dict(pairs=counts[j], fields=estimates(x, FIELDS),
             families=estimates(family_means(x), FAMILIES),
             normalized_conditional_entropy={name: interval(1-x[0, i], 1-x[1:, i])
                                             for i, name in enumerate(FIELDS) if classes[name]})
    w = draws(128, cfg["bootstrap"], train=False)
    views = {}
    with np.load(exp / "probes.by_game.npz", allow_pickle=False) as z:
        for key in product(cfg["representations"], cfg["heads"], cfg["roles"]):
            view = "/".join(key)
            views[view] = by_view(z, d, p, w, view)
            print("reproduced scores and gaps", view, len(views[view]["models"]), flush=True)
    if len(views) != 8 or any(len(v["models"]) != 21 for v in views.values()) or rev != code_revision():
        raise ValueError("incomplete or changed observation study")
    doc = dict(schema="dwm-perm-obs/1", phase="F1", code_rev=rev, runs_sha256=panels.RUNS,
               probes_sha256=panels.PROBES, by_game_sha256=panels.GAMES,
               protocol="M-PERM-obs", selection=None, causal_claim=False,
               train=d["train"], validation=d["validation"], classes=classes, lags=LAGS,
               unit="within-game same port, ordered cache rows", families=FAMILIES,
               continuous="signed Pearson", discrete="1 - H(future|current)/H(future)",
               score="1 - pooled loss / pooled loss of training constant",
               gap="random minus model", intervention="gap k4 minus gap k1 = skill k1 minus skill k4",
               bootstrap=dict(cfg["bootstrap"], independent_train_spawn_key=[1], fixed_readouts=True,
                              joint_perspectives=True, interval="percentile"),
               matched=match, persistence=temporal_stats, views=views)
    print("verified", out.name, pilot.sealed(out, doc), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--persistence-split", required=True)
    parser.add_argument("--probe-split", required=True)
    parser.add_argument("--games", required=True, type=int)
    parser.add_argument("--lags", required=True, type=lambda s: tuple(map(int, s.split(","))))
    parser.add_argument("--encoders", required=True, type=Path)
    parser.add_argument("--compare", required=True, type=lambda s: tuple(s.split(",")))
    parser.add_argument("--out", required=True, type=Path)
    run(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
