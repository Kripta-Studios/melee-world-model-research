"""Entrena/evalúa el predictor causal Fox 1-frame usando exclusivamente train/val."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from fox_displacement import FEATURES, feature_matrix


FIELDS = ("pos_x", "pos_y", "facing", "airborne", "joy_x", "joy_y", "action", "stocks")


def game_samples(arr, game, stride):
    s, n = int(game["start"]), int(game["n"])
    # f >= 2 aporta dos posiciones previas; f+1 es sólo la etiqueta.
    local = np.arange(2, n - 1, stride, dtype=np.int64)
    f = s + local
    for p in (0, 1):
        vals = {k: np.asarray(arr[k][f, p]) for k in FIELDS}
        prev = np.column_stack((arr["pos_x"][f - 1, p], arr["pos_y"][f - 1, p]))
        prev2 = np.column_stack((arr["pos_x"][f - 2, p], arr["pos_y"][f - 2, p]))
        target = np.column_stack((arr["pos_x"][f + 1, p] - arr["pos_x"][f, p],
                                  arr["pos_y"][f + 1, p] - arr["pos_y"][f, p])).astype(np.float64)
        X = feature_matrix(vals, prev, prev2)
        st = np.asarray(arr["stocks"][:, p])
        valid = (np.isfinite(X).all(1) & np.isfinite(target).all(1)
                 & (st[f - 2] == st[f - 1]) & (st[f - 1] == st[f]) & (st[f] == st[f + 1])
                 & (np.abs(X[:, :4]) <= 20.0).all(1)
                 & (np.abs(target) <= 20.0).all(1))
        yield X[valid], target[valid], np.asarray(vals["action"])[valid].astype(np.int64)


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--report", required=True)
    ap.add_argument("--stride", type=int, default=8)
    ap.add_argument("--ridge", type=float, default=1e-3)
    ap.add_argument("--action-shrink", type=float, default=256.0)
    a = ap.parse_args()
    cache = Path(a.cache)
    index_path = cache / "index.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    assert index.get("contains_test") is False
    assert set(index.get("splits", [])) <= {"train", "val"}
    assert {g["split"] for g in index["games"]} <= {"train", "val"}
    arr = {k: np.load(cache / f"{k}.npy", mmap_mode="r") for k in FIELDS}
    train = [g for g in index["games"] if g["split"] == "train"]
    val = [g for g in index["games"] if g["split"] == "val"]

    # Pase 1 train: normalización causal, sin consultar val.
    count = 0
    sx = np.zeros(len(FEATURES)); sx2 = np.zeros(len(FEATURES))
    for g in train:
        for X, _, _ in game_samples(arr, g, a.stride):
            count += len(X); sx += X.sum(0); sx2 += np.square(X).sum(0)
    mean = sx / count
    scale = np.sqrt(np.maximum(sx2 / count - mean * mean, 1e-8))

    # Pase 2 train: ridge global.
    d = len(FEATURES) + 1
    xtx = np.zeros((d, d)); xty = np.zeros((d, 2))
    for g in train:
        for X, Y, _ in game_samples(arr, g, a.stride):
            Z = np.column_stack((np.ones(len(X)), (X - mean) / scale))
            xtx += Z.T @ Z; xty += Z.T @ Y
    reg = np.eye(d) * a.ridge
    reg[0, 0] = 0.0
    coef = np.linalg.solve(xtx + reg, xty)

    # Pase 3 train: sesgo residual por acción, con shrinkage hacia cero.
    action_sum = defaultdict(lambda: np.zeros(2)); action_n = defaultdict(int)
    abs_targets = []
    for g in train:
        for X, Y, A in game_samples(arr, g, a.stride):
            Z = np.column_stack((np.ones(len(X)), (X - mean) / scale))
            R = Y - Z @ coef
            for act in np.unique(A):
                m = A == act
                action_sum[int(act)] += R[m].sum(0); action_n[int(act)] += int(m.sum())
            abs_targets.append(np.abs(Y))
    action_ids = np.array(sorted(action_n), dtype=np.int32)
    action_bias = np.stack([action_sum[int(k)] / (action_n[int(k)] + a.action_shrink)
                            for k in action_ids]).astype(np.float32)
    clip = np.quantile(np.concatenate(abs_targets), 0.9995, axis=0).astype(np.float32)

    def evaluate(games):
        sums = defaultdict(float); n = 0
        lookup = {int(k): action_bias[i] for i, k in enumerate(action_ids)}
        for g in games:
            for X, Y, A in game_samples(arr, g, a.stride):
                Z = np.column_stack((np.ones(len(X)), (X - mean) / scale))
                P = Z @ coef + np.stack([lookup.get(int(k), np.zeros(2)) for k in A])
                P = np.clip(P, -clip, clip)
                last = X[:, :2]
                sums["model_sq"] += np.square(P - Y).sum()
                sums["model_abs"] += np.abs(P - Y).sum()
                sums["zero_sq"] += np.square(Y).sum()
                sums["last_sq"] += np.square(last - Y).sum()
                n += Y.size
        return {"scalar_coordinates": n, "rmse": (sums["model_sq"] / n) ** .5,
                "mae": sums["model_abs"] / n, "zero_rmse": (sums["zero_sq"] / n) ** .5,
                "last_displacement_rmse": (sums["last_sq"] / n) ** .5}

    metadata = {
        "model": "fox_displacement_ridge_action_bias_v1", "horizon_frames": 1,
        "input_time": "post-frame f, information through f only", "target": "position[f+1]-position[f]",
        "units": "Melee world-coordinate units per frame", "character": "FOX",
        "training_split": "train only", "evaluation_split": "val only", "contains_test": False,
        "cache": str(cache), "cache_index_sha256": digest(index_path), "stride_per_game": a.stride,
        "features": list(FEATURES), "train_examples": count,
    }
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, mean=mean.astype(np.float32), scale=scale.astype(np.float32),
                        coef=coef.astype(np.float32), action_ids=action_ids, action_bias=action_bias,
                        clip=clip, metadata=np.asarray(json.dumps(metadata, sort_keys=True)))
    report = {"metadata": metadata,
              "metric_filter": {
                  "conditional": True,
                  "rules": "stocks constant f-2..f+1; |history displacements|<=20; |target[f+1]-position[f]|<=20",
                  "uses_future_label": True,
                  "unfiltered_diagnostic": "research/fox_displacement/causal_unfiltered_val.json",
              },
              "train_metrics": evaluate(train), "val_metrics": evaluate(val),
              "weights": str(out), "weights_sha256": digest(out)}
    Path(a.report).write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
