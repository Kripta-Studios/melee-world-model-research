"""CPU-only out-of-sample reliability extension for the E1 mechanical table.

Fits the unchanged E0c context table on train, then measures validation-only
modal confidence calibration and risk/coverage. No test split or GPU is used.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shlex
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import predictability_e1 as P  # noqa: E402

PILOT = os.path.abspath(os.path.join(HERE, ".."))
if PILOT not in sys.path:
    sys.path.insert(0, PILOT)
import portable  # noqa: E402

DEFAULT_HORIZONS = (4, 7, 13)
DEFAULT_THRESHOLDS = (.70, .80, .90, .95, .99)
DEFAULT_REPS = 10_000
DEFAULT_SEED = 20261121
PHASES = ("grounded", "airborne", "hitstun", "hitlag")


def score_arrays(table, context, truth, airborne, hitlag, hitstun,
                 thresholds=DEFAULT_THRESHOLDS):
    """Return sufficient counts for thresholds, confidence deciles and phases."""
    context = np.asarray(context, dtype=np.int64)
    truth = np.asarray(truth, dtype=np.int64)
    eligible = truth >= 0
    in_table = (context >= 0) & (context < len(table["mode"]))
    valid = np.zeros(len(context), bool)
    valid[in_table] = table["valid"][context[in_table]]
    confidence = np.full(len(context), np.nan, np.float64)
    confidence[valid] = (table["best_n"][context[valid]] /
                         table["support"][context[valid]])
    correct = np.zeros(len(context), bool)
    correct[valid] = table["mode"][context[valid]] == truth[valid]

    thresholds = tuple(float(x) for x in thresholds)
    threshold_counts = np.zeros((len(thresholds), 3), np.int64)
    for i, threshold in enumerate(thresholds):
        selected = eligible & valid & (confidence >= threshold)
        threshold_counts[i] = [np.count_nonzero(correct & selected),
                               np.count_nonzero(selected), np.count_nonzero(eligible)]

    deciles = np.zeros((10, 3), np.float64)  # correct, selected, confidence sum
    selected = eligible & valid
    bins = np.minimum((confidence[selected] * 10).astype(np.int64), 9)
    np.add.at(deciles[:, 0], bins, correct[selected])
    np.add.at(deciles[:, 1], bins, 1)
    np.add.at(deciles[:, 2], bins, confidence[selected])

    phase = np.zeros(len(context), np.int8)
    phase[np.asarray(airborne) != 0] = 1
    phase[np.asarray(hitstun) > 0] = 2
    phase[np.asarray(hitlag) > 0] = 3  # mutually exclusive priority
    phases = np.zeros((len(PHASES), len(thresholds), 3), np.int64)
    for phase_i in range(len(PHASES)):
        denominator = eligible & (phase == phase_i)
        for threshold_i, threshold in enumerate(thresholds):
            chosen = denominator & valid & (confidence >= threshold)
            phases[phase_i, threshold_i] = [np.count_nonzero(correct & chosen),
                                            np.count_nonzero(chosen),
                                            np.count_nonzero(denominator)]
    return {"thresholds": threshold_counts, "deciles": deciles, "phases": phases}


def _safe_ratio(num, den):
    return float(num / den) if den else None


def _ci95(values):
    values = np.asarray(values)
    values = values[np.isfinite(values)]
    if not len(values):
        return None
    return [float(x) for x in np.percentile(values, [2.5, 97.5])]


def bootstrap_cells(counts, reps=DEFAULT_REPS, seed=DEFAULT_SEED):
    """Frame-weighted point estimates and game-cluster percentile intervals."""
    x = np.asarray(counts, dtype=np.int64)
    if x.ndim != 3 or x.shape[2] != 3:
        raise ValueError("counts must have shape [game, cell, correct/selected/denominator]")
    totals = x.sum(axis=0)
    out = []
    draws = [[] for _ in range(x.shape[1])]
    rng = np.random.default_rng(seed)
    for first in range(0, reps, 256):
        b = min(256, reps - first)
        indices = rng.integers(0, len(x), size=(b, len(x)))
        z = x[indices].sum(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            coverage = z[:, :, 1] / z[:, :, 2]
            accuracy = z[:, :, 0] / z[:, :, 1]
            risk = 1.0 - accuracy
        for cell in range(x.shape[1]):
            draws[cell].append(np.column_stack((coverage[:, cell], accuracy[:, cell], risk[:, cell])))
    for cell, total in enumerate(totals):
        sample = np.concatenate(draws[cell])
        accuracy = _safe_ratio(total[0], total[1])
        out.append({
            "point": {"coverage": _safe_ratio(total[1], total[2]), "accuracy": accuracy,
                      "risk": None if accuracy is None else 1.0 - accuracy},
            "ci95": {name: _ci95(sample[:, i])
                     for i, name in enumerate(("coverage", "accuracy", "risk"))},
            "counts": {"correct": int(total[0]), "selected": int(total[1]),
                       "denominator": int(total[2])},
            "bootstrap_unit": "game", "reps": int(reps), "seed": int(seed),
        })
    return out


def bootstrap_deciles(counts, reps=DEFAULT_REPS, seed=DEFAULT_SEED):
    x = np.asarray(counts, dtype=np.float64)
    total = x.sum(axis=0)
    rng = np.random.default_rng(seed)
    acc_draws, gap_draws, ece_draws = [], [], []
    for first in range(0, reps, 256):
        b = min(256, reps - first)
        indices = rng.integers(0, len(x), size=(b, len(x)))
        z = x[indices].sum(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            acc = z[:, :, 0] / z[:, :, 1]
            conf = z[:, :, 2] / z[:, :, 1]
            gap = acc - conf
            ece = np.nansum(z[:, :, 1] * np.abs(gap), axis=1) / np.sum(z[:, :, 1], axis=1)
        acc_draws.append(acc); gap_draws.append(gap); ece_draws.append(ece)
    acc_draws, gap_draws = np.concatenate(acc_draws), np.concatenate(gap_draws)
    rows = []
    for i, row in enumerate(total):
        n = int(row[1])
        rows.append({"decile": i, "lo": i / 10, "hi": (i + 1) / 10,
                     "n": n, "accuracy": _safe_ratio(row[0], row[1]),
                     "mean_confidence": _safe_ratio(row[2], row[1]),
                     "gap_accuracy_minus_confidence": _safe_ratio(row[0] - row[2], row[1]),
                     "accuracy_ci95": _ci95(acc_draws[:, i]),
                     "gap_ci95": _ci95(gap_draws[:, i])})
    point_ece = float(np.sum(total[:, 1] * np.abs(
        np.divide(total[:, 0] - total[:, 2], total[:, 1],
                  out=np.zeros(10), where=total[:, 1] > 0))) / np.sum(total[:, 1]))
    return {"bins": rows, "ece10": point_ece,
            "ece10_ci95": _ci95(np.concatenate(ece_draws)),
            "bootstrap_unit": "game", "reps": int(reps), "seed": int(seed)}


def evaluate_port(table, arrays, games, port, horizon, action_to_i, thresholds):
    val_games = [game for game in games if game["split"] == "val"]
    threshold_counts = np.zeros((len(val_games), len(thresholds), 3), np.int64)
    deciles = np.zeros((len(val_games), 10, 3), np.float64)
    phases = np.zeros((len(val_games), len(PHASES), len(thresholds), 3), np.int64)
    for i, game in enumerate(val_games):
        triple = P._game_arrays(arrays, game, port, horizon, action_to_i)
        if triple is None:
            continue
        context, _, truth = triple
        start, n = int(game["start"]), int(game["n"])
        sl = slice(start, start + n - horizon)
        scored = score_arrays(table, context, truth,
                              arrays["airborne"][sl, port], arrays["hitlag_left"][sl, port],
                              arrays["hitstun_left"][sl, port], thresholds)
        threshold_counts[i], deciles[i], phases[i] = (
            scored["thresholds"], scored["deciles"], scored["phases"])
    return {"thresholds": threshold_counts, "deciles": deciles, "phases": phases}


def _summarize(raw, thresholds, reps, seed):
    by_h = {}
    for horizon, ports in raw.items():
        combined = {key: ports[0][key] + ports[1][key] for key in ports[0]}
        threshold_summary = bootstrap_cells(combined["thresholds"], reps, seed)
        phase_flat = combined["phases"].reshape(len(combined["phases"]), -1, 3)
        phase_summary = bootstrap_cells(phase_flat, reps, seed)
        by_phase = {}
        for phase_i, phase in enumerate(PHASES):
            first = phase_i * len(thresholds)
            by_phase[phase] = {str(t): phase_summary[first + j] for j, t in enumerate(thresholds)}
        by_h[str(horizon)] = {
            "risk_coverage": {str(t): threshold_summary[i] for i, t in enumerate(thresholds)},
            "calibration": bootstrap_deciles(combined["deciles"], reps, seed),
            "mechanical_phase_risk_coverage": by_phase,
        }
    return by_h


def _write_per_game(path, games, raw, thresholds):
    val_games = [game for game in games if game["split"] == "val"]
    with open(path, "w", encoding="utf-8", newline="") as fh:
        fields = ["sha1", "split", "h", "port", "kind", "group", "threshold",
                  "correct", "selected", "denominator", "confidence_sum"]
        writer = csv.DictWriter(fh, fieldnames=fields); writer.writeheader()
        for h, ports in sorted(raw.items()):
            for port in (0, 1):
                data = ports[port]
                for i, game in enumerate(val_games):
                    for j, threshold in enumerate(thresholds):
                        c, n, d = data["thresholds"][i, j]
                        writer.writerow(dict(sha1=game["sha1"], split="val", h=h, port=port,
                                             kind="threshold", group="all", threshold=threshold,
                                             correct=int(c), selected=int(n), denominator=int(d), confidence_sum=""))
                    for decile in range(10):
                        c, n, conf = data["deciles"][i, decile]
                        writer.writerow(dict(sha1=game["sha1"], split="val", h=h, port=port,
                                             kind="decile", group=decile, threshold="",
                                             correct=int(c), selected=int(n), denominator="",
                                             confidence_sum=float(conf)))
                    for phase_i, phase in enumerate(PHASES):
                        for j, threshold in enumerate(thresholds):
                            c, n, d = data["phases"][i, phase_i, j]
                            writer.writerow(dict(sha1=game["sha1"], split="val", h=h, port=port,
                                                 kind="mechanical_phase", group=phase, threshold=threshold,
                                                 correct=int(c), selected=int(n), denominator=int(d),
                                                 confidence_sum=""))


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_runpod_attestation(cache, index, source_lock, preflight):
    """Bind the path-sanitized RunPod cache to the sealed A6 train/val payload."""
    expected = {
        "schema": "E1-runpod-source-lock-v1",
        "base_index_sha256": _sha256(os.path.join(cache, "index.json")),
        "vocab_sha256": _sha256(os.path.join(cache, "vocab.json")),
        "n_rows": int(index["n_rows"]),
        "n_train_games": sum(g["split"] == "train" for g in index["games"]),
        "n_val_games": sum(g["split"] == "val" for g in index["games"]),
        "split_key": index.get("split_key"),
        "split_name": "A6-split-v1-E1",
    }
    if any(source_lock.get(key) != value for key, value in expected.items()):
        raise ValueError("RunPod source lock does not match the A6 train/val cache")
    if (preflight.get("schema") != "E1-runpod-preflight-v1" or preflight.get("status") != "PASS"
            or not preflight.get("checks", {}).get("payload")
            or not preflight.get("checks", {}).get("seal")):
        raise ValueError("RunPod preflight payload/seal attestation is invalid")


def open_cache(cache, source_lock_path=None, preflight_path=None):
    """Open local verified cache or path-sanitized cache with sealed attestation."""
    if bool(source_lock_path) != bool(preflight_path):
        raise ValueError("--source-lock and --preflight must be provided together")
    if not source_lock_path:
        return P.open_verified_cache(cache)
    with open(os.path.join(cache, "index.json"), encoding="utf-8") as fh:
        index = json.load(fh)
    P.validate_index(index)
    with open(source_lock_path, encoding="utf-8") as fh:
        source_lock = json.load(fh)
    with open(preflight_path, encoding="utf-8") as fh:
        preflight = json.load(fh)
    validate_runpod_attestation(cache, index, source_lock, preflight)
    arrays, shape = {}, (int(index["n_rows"]), 2)
    for field in P.FIELDS:
        arrays[field] = np.load(os.path.join(cache, field + ".npy"), mmap_mode="r")
        if arrays[field].shape != shape:
            raise ValueError(f"bad shape for {field}: {arrays[field].shape} != {shape}")
    return index, arrays


def _write_report(path, result):
    lines = ["# Fiabilidad fuera de muestra de la tabla mecánica", "",
             "Extensión descriptiva CPU: tabla ajustada en train y evaluada solo en val. "
             "Los IC95 remuestrean partidas completas; test no fue abierto.", "",
             "| h | umbral | cobertura | IC95 | acierto | riesgo |",
             "|---:|---:|---:|---:|---:|---:|"]
    for h in result["config"]["horizons"]:
        for threshold in result["config"]["thresholds"]:
            row = result["by_h"][str(h)]["risk_coverage"][str(threshold)]
            point, ci = row["point"], row["ci95"]["coverage"]
            lines.append(f"| {h} | {threshold:.2f} | {point['coverage']:.4f} | "
                         f"[{ci[0]:.4f}, {ci[1]:.4f}] | {point['accuracy']:.4f} | {point['risk']:.4f} |")
    lines += ["", "## Calibración", "",
              "`ECE10` pondera frames de val dentro de bins fijos de anchura 0,1. "
              "Los bins, sus aciertos, confianza media e IC por partida están en `reliability.json`.", ""]
    for h in result["config"]["horizons"]:
        cal = result["by_h"][str(h)]["calibration"]
        lines.append(f"- h={h}: ECE10={cal['ece10']:.5f}, IC95 "
                     f"[{cal['ece10_ci95'][0]:.5f}, {cal['ece10_ci95'][1]:.5f}].")
    lines += ["", "## Estratos mecánicos", "",
              "La fase se define operacionalmente, sin metadatos de hitboxes: prioridad hitlag > hitstun > "
              "airborne > grounded. No se interpreta como startup/active/recovery de cada movimiento. "
              "Las curvas e IC por estrato están en el JSON.", "",
              "## Alcance", "",
              "- Probabilidad modal = frecuencia train de la acción futura modal en el contexto exacto; "
              "se exige soporte train n>=20.",
              "- Cobertura y acierto agregan conteos por frame; la incertidumbre agrupa los dos puertos y "
              "remuestrea partidas, preservando su tamaño.",
              "- Es diagnóstico secundario de train/val; no altera el protocolo, no prueba causalidad ni "
              "equivale a una evaluación independiente.",
              f"- Pico RSS total observado: {result['runtime']['peak_rss_mb']:.1f} MiB; CPU/NumPy.", ""]
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))


def run(cache, out, horizons=DEFAULT_HORIZONS, thresholds=DEFAULT_THRESHOLDS,
        reps=DEFAULT_REPS, seed=DEFAULT_SEED, source_lock=None, preflight=None):
    started = time.time()
    index, arrays = open_cache(cache, source_lock, preflight)
    action_to_i, actions = P._action_map(cache)
    games = index["games"]
    raw = {}
    for horizon in horizons:
        raw[horizon] = {}
        for port in (0, 1):
            print(f"[{time.time()-started:6.1f}s] fit h={horizon} port={port} "
                  f"rss={portable.rss_mb():.1f} MB", flush=True)
            table = P.fit_port(arrays, games, port, horizon, action_to_i, len(actions))
            raw[horizon][port] = evaluate_port(table, arrays, games, port, horizon,
                                                action_to_i, thresholds)
            del table
    by_h = _summarize(raw, thresholds, reps, seed)
    os.makedirs(out, exist_ok=True)
    result = {
        "schema": "E1-predictability-reliability-v1",
        "status": "secondary_train_val_diagnostic",
        "config": {"cache_display": cache.replace("\\", "/"), "contains_test": index.get("contains_test"),
                   "horizons": list(horizons), "thresholds": list(thresholds), "min_train_support": 20,
                   "confidence_bins": [i / 10 for i in range(11)], "phases": list(PHASES),
                   "games": {s: sum(g["split"] == s for g in games) for s in ("train", "val")},
                   "bootstrap": {"reps": reps, "seed": seed, "unit": "game"}},
        "inputs": {"index_sha256": _sha256(os.path.join(cache, "index.json")),
                   "vocab_sha256": _sha256(os.path.join(cache, "vocab.json")),
                   "script_sha256": _sha256(__file__),
                   "source_lock_sha256": _sha256(source_lock) if source_lock else None,
                   "preflight_sha256": _sha256(preflight) if preflight else None},
        "by_h": by_h,
        "runtime": {"seconds": round(time.time() - started, 1),
                    "peak_rss_mb": round(portable.peak_rss_mb(), 1)},
    }
    per_game = os.path.join(out, "per_game_reliability.csv")
    result_path = os.path.join(out, "reliability.json")
    report_path = os.path.join(out, "RELIABILITY.md")
    _write_per_game(per_game, games, raw, thresholds)
    with open(result_path, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=1, ensure_ascii=False, allow_nan=False); fh.write("\n")
    _write_report(report_path, result)
    result["outputs"] = {os.path.basename(path): _sha256(path)
                         for path in (per_game, result_path, report_path)}
    with open(os.path.join(out, "artifacts.json"), "w", encoding="utf-8") as fh:
        json.dump({"schema": "E1-predictability-reliability-artifacts-v1",
                   "inputs": result["inputs"], "outputs": result["outputs"]}, fh,
                  indent=1, allow_nan=False); fh.write("\n")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--horizons", default="4,7,13")
    parser.add_argument("--thresholds", default=".7,.8,.9,.95,.99")
    parser.add_argument("--bootstrap", type=int, default=DEFAULT_REPS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--source-lock")
    parser.add_argument("--preflight")
    args = parser.parse_args(argv)
    horizons = tuple(int(x) for x in args.horizons.split(","))
    thresholds = tuple(float(x) for x in args.thresholds.split(","))
    result = run(args.cache, args.out, horizons, thresholds, args.bootstrap, args.seed,
                 args.source_lock, args.preflight)
    rel_script = os.path.relpath(__file__, os.getcwd()).replace("\\", "/")
    command = " ".join(["$PY", "-X", "utf8", shlex.quote(rel_script),
                        *(shlex.quote(x.replace("\\", "/")) for x in sys.argv[1:])])
    with open(os.path.join(args.out, "commands.log"), "w", encoding="utf-8") as fh:
        fh.write(f"cwd=.\n{command}\n")
    print(json.dumps(result["runtime"]), flush=True)


if __name__ == "__main__":
    main()
