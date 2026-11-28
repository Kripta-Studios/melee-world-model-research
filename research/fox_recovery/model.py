"""Small observational recovery-risk model; numpy only."""
from __future__ import annotations

import json
import hashlib
from pathlib import Path

import numpy as np

FIELDS = ("pos_x", "pos_y", "vel_air_x_self", "vel_y_self", "vel_x_attack", "vel_y_attack",
          "jumps_left", "action", "joy_x", "joy_y", "airborne", "stocks", "percent")


def select_val_games(games, n):
    val = [g for g in games if g.get("split") == "val"]
    return sorted(val, key=lambda g: hashlib.sha256(g["sha1"].encode()).hexdigest())[:int(n)]


def action_class(x, joy_x):
    """0=stay, 1=inward, -1=other; raw stick grid is -80..80."""
    x, joy_x = np.asarray(x), np.asarray(joy_x)
    inward = joy_x * (-np.sign(x))
    return np.where(np.abs(joy_x) <= 16, 0, np.where(inward >= 24, 1, -1)).astype(np.int8)


def next_action_class(x, joy_x):
    """Action u(F+1) aligned with state position at F; length n-1."""
    x, joy_x = np.asarray(x), np.asarray(joy_x)
    if len(x) != len(joy_x):
        raise ValueError("position/controller lengths differ")
    return action_class(x[:-1], joy_x[1:])


def loss_within(stocks, horizon=60):
    stocks = np.asarray(stocks)
    out = np.zeros(len(stocks), np.int8)
    if len(stocks) > horizon:
        out[:-horizon] = stocks[horizon:] < stocks[:-horizon]
    return out


def cells(x, y, jumps):
    xb = np.digitize(np.abs(x), [45, 65, 85])
    yb = np.digitize(y, [-10, 0, 15])
    jb = np.asarray(jumps) > 0
    return (xb * 8 + yb * 2 + jb).astype(np.int16)


def select_action(risk_stay, risk_inward, *, cell, support, min_support=10, margin=.05):
    if support.get((int(cell), 0), 0) < min_support or support.get((int(cell), 1), 0) < min_support:
        return -1
    if abs(float(risk_stay) - float(risk_inward)) < margin:
        return -1
    return int(risk_inward < risk_stay)


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -30, 30)))


class Logistic:
    def __init__(self, l2=3.0):
        self.l2 = l2

    def _design(self, f, action):
        z = (f - self.mean) / self.sd
        a = np.asarray(action, float)[:, None]
        return np.column_stack([np.ones(len(z)), z, a, z * a])

    def fit(self, f, action, y):
        self.mean = f.mean(0)
        self.sd = np.maximum(f.std(0), 1e-4)
        X = self._design(f, action)
        y = np.asarray(y, float)
        w = np.zeros(X.shape[1])
        reg = np.eye(X.shape[1]) * self.l2
        reg[0, 0] = 0
        for _ in range(30):
            # Apple Accelerate/NumPy 2.0 can leave spurious FP flags after a
            # finite GEMM. Suppress flags locally, then enforce finiteness.
            with np.errstate(all="ignore"):
                z = X @ w
                p = sigmoid(z)
                v = np.maximum(p * (1 - p), 1e-5)
                grad = X.T @ (p - y) + reg @ w
                hess = (X.T * v) @ X + reg
            if not all(np.isfinite(q).all() for q in (z, p, grad, hess)):
                raise FloatingPointError("non-finite IRLS system")
            step = np.linalg.solve(hess, grad)
            # Damped Newton: observational cells can be nearly separable.  A full
            # IRLS jump then overflows before L2 can pull it back.
            norm = np.linalg.norm(step)
            if norm > 2.0:
                step *= 2.0 / norm
            w -= step
            if not np.isfinite(w).all():
                raise FloatingPointError("non-finite regularized logistic fit")
            if np.max(np.abs(step)) < 1e-7:
                break
        self.coef = w
        return self

    def predict(self, f, action):
        with np.errstate(all="ignore"):
            z = self._design(f, action) @ self.coef
        if not np.isfinite(z).all():
            raise FloatingPointError("non-finite logistic prediction")
        return sigmoid(z)


def features(v, p, idx):
    x, y = v["pos_x"][idx, p], v["pos_y"][idx, p]
    prev = np.maximum(idx - 1, 0)
    # Runtime Game lacks decomposed engine velocities; finite differences are
    # causal, cheap, and exactly reproducible by the live selector.
    vx = x - v["pos_x"][prev, p]
    vy = y - v["pos_y"][prev, p]
    return np.column_stack([np.abs(x), y, vx * -np.sign(x), vy, v["jumps_left"][idx, p],
                            v["percent"][idx, p] / 100, v["action"][idx, p] / 400,
                            v["joy_y"][idx, p] / 80]).astype(np.float64)


def game_examples(arrs, game, horizon=60):
    sl = slice(game["start"], game["start"] + game["n"])
    v = {k: np.asarray(arrs[k][sl]) for k in FIELDS}
    out = []
    for p in (0, 1):
        ac = np.full(game["n"], -1, np.int8)
        ac[:-1] = next_action_class(v["pos_x"][:, p], v["joy_x"][:, p])
        rec = (v["airborne"][:, p] > 0) & ((np.abs(v["pos_x"][:, p]) > 45) | (v["pos_y"][:, p] < 0))
        valid = rec & (ac >= 0)
        valid[max(0, game["n"] - horizon):] = False
        idx = np.flatnonzero(valid)
        y = loss_within(v["stocks"][:, p], horizon)[idx]
        out.append((features(v, p, idx), ac[idx], y,
                    cells(v["pos_x"][idx, p], v["pos_y"][idx, p], v["jumps_left"][idx, p]),
                    (v["jumps_left"][idx, p] == 0) & (v["pos_y"][idx, p] < 0)))
    return tuple(np.concatenate([x[i] for x in out]) for i in range(5))


def metrics(y, p):
    y, p = np.asarray(y), np.clip(np.asarray(p), 1e-6, 1 - 1e-6)
    order = np.argsort(p, kind="stable")
    ranks = np.empty(len(p), float)
    sorted_p = p[order]
    starts = np.r_[0, np.flatnonzero(sorted_p[1:] != sorted_p[:-1]) + 1]
    ends = np.r_[starts[1:], len(p)]
    for lo, hi in zip(starts, ends):
        ranks[order[lo:hi]] = (lo + 1 + hi) / 2
    n1, n0 = y.sum(), len(y) - y.sum()
    auc = ((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else None
    return {"n": int(len(y)), "prevalence": float(y.mean()), "brier": float(np.mean((p-y)**2)),
            "logloss": float(np.mean(-y*np.log(p)-(1-y)*np.log(1-p))),
            "auc": None if auc is None else float(auc)}


def load_cache(path):
    root = Path(path)
    idx = json.loads((root / "index.json").read_text())
    if any(g["split"] not in ("train", "val") for g in idx["games"]):
        raise ValueError("test split present")
    return {f: np.load(root / f"{f}.npy", mmap_mode="r") for f in FIELDS}, idx["games"]
