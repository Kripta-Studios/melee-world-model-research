"""Diagnóstico causal sin filtro futuro del predictor Fox congelado (no entrena)."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from fox_displacement import FoxDisplacementPredictor, feature_matrix  # noqa: E402

FIELDS = ("pos_x", "pos_y", "facing", "airborne", "joy_x", "joy_y", "action", "stocks")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def predict_game(model, arr, game, player):
    """Vectorización exacta de reset/predict_values para una partida y un jugador."""
    s, n = int(game["start"]), int(game["n"])
    ix = np.arange(s, s + n, dtype=np.int64)
    pos = np.column_stack((arr["pos_x"][ix, player], arr["pos_y"][ix, player])).astype(np.float64)
    pred = np.zeros((n - 1, 2), dtype=np.float64)
    jump = np.zeros(n, dtype=bool)
    jump[1:] = (np.abs(pos[1:] - pos[:-1]) > 20.0).any(1)
    # Tras reset en f hacen falta f y f+1 para volver a tener dos posiciones previas.
    f = np.arange(2, n - 1, dtype=np.int64)
    eligible = ~(jump[f] | jump[f - 1])
    f = f[eligible]
    vals = {k: np.asarray(arr[k][s + f, player]) for k in FIELDS}
    X = feature_matrix(vals, pos[f - 1], pos[f - 2])
    Z = np.column_stack((np.ones(len(X)), (X - model.mean) / model.scale))
    P = Z @ model.coef
    ai = np.array([model._action_lookup.get(int(a), -1) for a in vals["action"]], dtype=np.int64)
    known = ai >= 0
    P[known] += model.action_bias[ai[known]]
    pred[f] = np.clip(P, -model.clip, model.clip)
    target = pos[1:] - pos[:-1]

    # Baseline causal: último desplazamiento visible; cero al detectar salto presente.
    last = np.zeros_like(pred)
    q = np.arange(1, n - 1)
    clean = ~jump[q]
    last[q[clean]] = pos[q[clean]] - pos[q[clean] - 1]
    return pred, last, target, jump, pos


def accum(store, name, error):
    store[name + "_sse"] += float(np.square(error).sum())
    store[name + "_sae"] += float(np.abs(error).sum())


def finish(store):
    n = store["scalar_coordinates"]
    return {"scalar_coordinates": n,
            "model_rmse": (store["model_sse"] / n) ** .5,
            "model_mae": store["model_sae"] / n,
            "last_displacement_rmse": (store["last_sse"] / n) ** .5,
            "zero_rmse": (store["zero_sse"] / n) ** .5}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stride", type=int, default=8,
                    help="anclas comparables con el informe condicional anterior")
    a = ap.parse_args()
    cache, weights = Path(a.cache), Path(a.weights)
    index = json.loads((cache / "index.json").read_text(encoding="utf-8"))
    assert index.get("contains_test") is False
    assert {g["split"] for g in index["games"]} <= {"train", "val"}
    games = [g for g in index["games"] if g["split"] == "val"]
    arr = {k: np.load(cache / f"{k}.npy", mmap_mode="r") for k in FIELDS}
    model = FoxDisplacementPredictor(weights)

    all_stats = {k: 0.0 for k in ("model_sse", "model_sae", "last_sse", "last_sae",
                                           "zero_sse", "zero_sae")}
    sampled_stats = {k: 0.0 for k in all_stats}
    all_stats["scalar_coordinates"] = sampled_stats["scalar_coordinates"] = 0
    old_total = old_included = 0
    exclusion = {"future_stock_change": 0, "future_abs_target_gt20": 0,
                 "history_stock_change": 0, "history_abs_displacement_gt20": 0}

    for g in games:
        s, n = int(g["start"]), int(g["n"])
        for p in (0, 1):
            pred, last, target, jump, pos = predict_game(model, arr, g, p)
            accum(all_stats, "model", pred - target)
            accum(all_stats, "last", last - target)
            accum(all_stats, "zero", target)
            all_stats["scalar_coordinates"] += target.size

            f = np.arange(2, n - 1, a.stride, dtype=np.int64)
            accum(sampled_stats, "model", pred[f] - target[f])
            accum(sampled_stats, "last", last[f] - target[f])
            accum(sampled_stats, "zero", target[f])
            sampled_stats["scalar_coordinates"] += target[f].size

            st = np.asarray(arr["stocks"][s:s + n, p])
            future_stock = st[f + 1] != st[f]
            future_large = (np.abs(target[f]) > 20.0).any(1)
            history_stock = ((st[f - 2] != st[f - 1]) | (st[f - 1] != st[f]))
            history_large = jump[f] | jump[f - 1]
            old_valid = ~(future_stock | future_large | history_stock | history_large)
            old_total += len(f); old_included += int(old_valid.sum())
            exclusion["future_stock_change"] += int(future_stock.sum())
            exclusion["future_abs_target_gt20"] += int(future_large.sum())
            exclusion["history_stock_change"] += int(history_stock.sum())
            exclusion["history_abs_displacement_gt20"] += int(history_large.sum())

    report = {
        "diagnostic": "frozen causal deployment-equivalent validation; no future-label filter",
        "weights": str(weights), "weights_sha256": sha256(weights),
        "split": "val only", "contains_test": False,
        "full_cadence_all_future_targets": finish(all_stats),
        "stride8_anchors_all_future_targets": finish(sampled_stats),
        "prior_conditional_filter": {
            "anchors_before_filter": old_total, "anchors_included": old_included,
            "anchors_excluded_union": old_total - old_included,
            "excluded_fraction": (old_total - old_included) / old_total,
            "reason_counts_overlap": exclusion,
            "note": "El informe principal condicionaba en stocks constantes f-2..f+1 y |desplazamientos historia/target|<=20; usa información futura y no mide despliegue integral.",
        },
        "causal_reset": "reset si |position[f]-position[f-1]| en algún eje >20; decisión usa sólo <=f",
        "units": "Melee world-coordinate units per frame",
    }
    Path(a.out).write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
