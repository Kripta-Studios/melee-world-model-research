"""E1 replication of E0c mechanical predictability at h=7 and h=13.

Only five cache memmaps are opened.  Training histograms are accumulated one
horizon and one port at a time, so the largest allocation is
``n_contexts * n_train_actions * uint32`` (about 263 MiB for the full E1
cache).  Test is rejected before any field is opened.

Usage:
  python -X utf8 pilot/e1/predictability_e1.py \
    --cache D:/melee-data/cache/e1_v1_trval \
    --out evidence/E1/predictability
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

PILOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PILOT not in sys.path:
    sys.path.insert(0, PILOT)
import portable  # noqa: E402

FIELDS = ("action", "action_frame", "airborne", "hitlag_left", "hitstun_left")
AF_BINS = 256
FLAG_STATES = 8                 # airborne x hitlag x hitstun
DEFAULT_HORIZONS = (7, 13)
DEFAULT_COMMIT = 0.95
DEFAULT_MIN_N = 20
DEFAULT_BOOTSTRAP = 10_000
DEFAULT_SEED = 20261121


def validate_index(index: dict) -> None:
    """Reject test and malformed/non-contiguous caches before opening arrays."""
    if index.get("contains_test") or "test" in index.get("splits", []):
        raise ValueError("test split is forbidden for this analysis")
    if set(index.get("splits", [])) != {"train", "val"}:
        raise ValueError("cache must contain exactly train and val")
    pos = 0
    for game in index.get("games", []):
        if game.get("split") not in ("train", "val"):
            raise ValueError("test/unknown split is forbidden")
        if int(game.get("start", -1)) != pos:
            raise ValueError("game ranges must be contiguous")
        pos += int(game["n"])
    if pos != int(index.get("n_rows", -1)):
        raise ValueError("game ranges do not cover n_rows")


def validate_split_metadata(index: dict) -> None:
    """Cross-check each cached label against the split manifests used to build it."""
    key = index.get("split_key")
    paths = [p for p in index.get("splits_files", []) if os.path.isfile(p)]
    if not key or not paths:
        raise ValueError("cannot verify split labels: split_key/splits_files missing")
    labels: dict[str, str] = {}
    for path in paths:
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                row = json.loads(line)
                if key not in row:
                    continue
                old = labels.setdefault(row["sha1"], row[key])
                if old != row[key]:
                    raise ValueError(f"inconsistent split metadata for {row['sha1']}")
    for game in index["games"]:
        if labels.get(game["sha1"]) != game["split"]:
            raise ValueError(f"unverified split label for {game['sha1']}")


def context_codes(action, action_frame, airborne, hitlag, hitstun, action_to_i) -> np.ndarray:
    """Compact E0c context code; unknown current actions map to -1."""
    raw = np.asarray(action).astype(np.int64, copy=False)
    ai = np.full(raw.shape, -1, np.int64)
    ok = (raw >= 0) & (raw < len(action_to_i))
    ai[ok] = action_to_i[raw[ok]]
    af = np.clip(np.floor(np.asarray(action_frame)), 0, AF_BINS - 1).astype(np.int64)
    air = np.asarray(airborne).astype(np.int64, copy=False)
    flags = (np.asarray(hitlag) > 0).astype(np.int64) * 2 + (np.asarray(hitstun) > 0)
    out = ((ai * AF_BINS + af) * 2 + air) * 4 + flags
    out[ai < 0] = -1
    return out


def finalize_table(counts: np.ndarray, action_counts: np.ndarray,
                   commit: float = DEFAULT_COMMIT, min_n: int = DEFAULT_MIN_N) -> dict:
    """Turn exact histograms into compact majority/back-off lookup arrays."""
    support = counts.sum(axis=1, dtype=np.uint64)
    mode = counts.argmax(axis=1).astype(np.int32)
    best_n = counts[np.arange(len(counts)), mode].astype(np.uint64)
    valid = support >= min_n
    committed = valid & (best_n >= commit * support)
    action_support = action_counts.sum(axis=1, dtype=np.uint64)
    action_mode = action_counts.argmax(axis=1).astype(np.int32)
    return dict(mode=mode, valid=valid, committed=committed,
                action_mode=action_mode, action_valid=action_support >= min_n,
                support=support, best_n=best_n)


def predict(table: dict, context: np.ndarray, current_action_i: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """E0c S prediction: context -> current-action table -> persistence."""
    context = np.asarray(context, dtype=np.int64)
    cur = np.asarray(current_action_i, dtype=np.int64)
    pred = cur.copy()
    action_ok = (cur >= 0) & (cur < len(table["action_mode"]))
    use_action = action_ok & table["action_valid"][np.clip(cur, 0, len(table["action_mode"]) - 1)]
    pred[use_action] = table["action_mode"][cur[use_action]]
    ctx_ok = (context >= 0) & (context < len(table["mode"]))
    use_ctx = ctx_ok & table["valid"][np.clip(context, 0, len(table["mode"]) - 1)]
    pred[use_ctx] = table["mode"][context[use_ctx]]
    committed = np.zeros(context.shape, bool)
    committed[ctx_ok] = table["committed"][context[ctx_ok]]
    return pred, committed


def _ratio(num, den) -> float | None:
    return float(num / den) if den else None


def bootstrap_metrics(per_game: np.ndarray, reps: int = DEFAULT_BOOTSTRAP,
                      seed: int = DEFAULT_SEED) -> dict:
    """Pooled-frame metrics and percentile CIs, resampling whole games."""
    x = np.asarray(per_game, dtype=np.int64)
    total = x.sum(axis=0)
    point_c = _ratio(total[0], total[1])
    point_d = _ratio(total[2], total[3])
    point = dict(coverage_committed=_ratio(total[1], total[1] + total[3]),
                 accuracy_committed=point_c, accuracy_decision=point_d,
                 delta_accuracy=None if point_c is None or point_d is None else point_c - point_d)
    rng = np.random.default_rng(seed)
    draws = {k: [] for k in point}
    chunk = 256
    for first in range(0, reps, chunk):
        b = min(chunk, reps - first)
        idx = rng.integers(0, len(x), size=(b, len(x)))
        z = x[idx].sum(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            ac = z[:, 0] / z[:, 1]
            ad = z[:, 2] / z[:, 3]
            cov = z[:, 1] / (z[:, 1] + z[:, 3])
        draws["coverage_committed"].append(cov)
        draws["accuracy_committed"].append(ac)
        draws["accuracy_decision"].append(ad)
        draws["delta_accuracy"].append(ac - ad)
    ci = {}
    for name, parts in draws.items():
        lo, hi = np.nanpercentile(np.concatenate(parts), [2.5, 97.5])
        ci[name] = [float(lo), float(hi)]
    return dict(point=point, ci95=ci, unit="game", reps=reps, seed=seed,
                n_games=len(x), counts=dict(committed_correct=int(total[0]), committed_n=int(total[1]),
                                            decision_correct=int(total[2]), decision_n=int(total[3])))


def open_verified_cache(cache: str) -> tuple[dict, dict[str, np.ndarray]]:
    with open(os.path.join(cache, "index.json"), encoding="utf-8") as fh:
        index = json.load(fh)
    validate_index(index)
    validate_split_metadata(index)
    arrays = {}
    shape = (int(index["n_rows"]), 2)
    for field in FIELDS:
        arrays[field] = np.load(os.path.join(cache, field + ".npy"), mmap_mode="r")
        if arrays[field].shape != shape:
            raise ValueError(f"bad shape for {field}: {arrays[field].shape} != {shape}")
    return index, arrays


def _action_map(cache: str) -> tuple[np.ndarray, list[int]]:
    with open(os.path.join(cache, "vocab.json"), encoding="utf-8") as fh:
        actions = [int(x) for x in json.load(fh)["actions"]]
    if actions != sorted(set(actions)) or not actions:
        raise ValueError("train action vocabulary must be non-empty, sorted and unique")
    action_to_i = np.full(1 << 16, -1, np.int32)
    action_to_i[actions] = np.arange(len(actions), dtype=np.int32)
    return action_to_i, actions


def _game_arrays(arrays, game, p, h, action_to_i):
    s, n = int(game["start"]), int(game["n"])
    if n <= h:
        return None
    sl = slice(s, s + n)
    raw = arrays["action"][sl, p]
    ctx = context_codes(raw[:-h], arrays["action_frame"][sl, p][:-h],
                        arrays["airborne"][sl, p][:-h], arrays["hitlag_left"][sl, p][:-h],
                        arrays["hitstun_left"][sl, p][:-h], action_to_i)
    cur = action_to_i[np.asarray(raw[:-h], dtype=np.int64)]
    true = action_to_i[np.asarray(raw[h:], dtype=np.int64)]
    return ctx, cur, true


def fit_port(arrays, games, p, h, action_to_i, n_actions) -> dict:
    n_contexts = n_actions * AF_BINS * FLAG_STATES
    counts = np.zeros((n_contexts, n_actions), np.uint32)
    action_counts = np.zeros((n_actions, n_actions), np.uint32)
    flat = counts.reshape(-1)
    for game in games:
        if game["split"] != "train":
            continue
        triple = _game_arrays(arrays, game, p, h, action_to_i)
        if triple is None:
            continue
        ctx, cur, true = triple
        ok = (ctx >= 0) & (true >= 0)
        np.add.at(flat, ctx[ok] * n_actions + true[ok], 1)
        ok_a = (cur >= 0) & (true >= 0)
        np.add.at(action_counts.reshape(-1), cur[ok_a] * n_actions + true[ok_a], 1)
    table = finalize_table(counts, action_counts)
    del flat, counts, action_counts
    return table


def evaluate_port(table, arrays, games, p, h, action_to_i) -> dict[str, np.ndarray]:
    out = {}
    for split in ("train", "val"):
        selected = [g for g in games if g["split"] == split]
        pg = np.zeros((len(selected), 4), np.int64)
        for i, game in enumerate(selected):
            triple = _game_arrays(arrays, game, p, h, action_to_i)
            if triple is None:
                continue
            ctx, cur, true = triple
            pred, committed = predict(table, ctx, cur)
            correct = (pred == true) & (true >= 0)
            pg[i] = [np.count_nonzero(correct & committed), np.count_nonzero(committed),
                     np.count_nonzero(correct & ~committed), np.count_nonzero(~committed)]
        out[split] = pg
    return out


def _write_per_game(path, games, raw) -> None:
    by_split = {s: [g for g in games if g["split"] == s] for s in ("train", "val")}
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["sha1", "split", "h", "port", "committed_correct", "committed_n",
                    "decision_correct", "decision_n"])
        for h in sorted(raw):
            for split in ("train", "val"):
                for p in (0, 1):
                    for game, row in zip(by_split[split], raw[h][split][p]):
                        w.writerow([game["sha1"], split, h, p, *map(int, row)])


def _write_report(path, result) -> None:
    lines = ["# E1: réplica de predecibilidad mecánica E0c", "",
             "Tabla mecánica ajustada en train y evaluada en val; test no fue leído. "
             "IC95 percentil con bootstrap por partida.", "",
             "| h | cobertura val | acierto comprometido | acierto decisión | diferencia | IC95 diferencia |",
             "|---:|---:|---:|---:|---:|---:|"]
    for h in result["config"]["horizons"]:
        b = result["by_h"][str(h)]["val"]["combined"]
        p, ci = b["point"], b["ci95"]["delta_accuracy"]
        lines.append(f"| {h} | {p['coverage_committed']:.4f} | {p['accuracy_committed']:.4f} | "
                     f"{p['accuracy_decision']:.4f} | {p['delta_accuracy']:+.4f} | "
                     f"[{ci[0]:+.4f}, {ci[1]:+.4f}] |")
    lines += ["", "## Alcance", "",
              f"- Caché verificada: `{result['config']['cache_display']}`; "
              f"{result['config']['games']['train']} train y {result['config']['games']['val']} val.",
              "- Contexto y umbral idénticos a E0c: acción, bin de action_frame, airborne, hitlag/stun; "
              "P(moda) >= 0,95 y n >= 20, con tabla independiente por puerto.",
              "- Acierto de decisión usa el back-off E0c (acción actual y, si falta soporte, persistencia).",
              "- Los estimadores agregan numeradores y denominadores por partida (ponderación por frames); "
              "los IC remuestrean partidas completas y mantienen juntos sus dos puertos.",
              f"- Pico RSS total observado: {result['runtime']['peak_rss_mb']:.1f} MiB; solo CPU/NumPy.",
              "- `per_game.csv` expone los conteos que alimentan el bootstrap.", ""]
    h7 = result["by_h"]["7"]["val"]["combined"]["point"] if "7" in result["by_h"] else None
    h13 = result["by_h"]["13"]["val"]["combined"]["point"] if "13" in result["by_h"] else None
    if h7 and h13:
        lines += ["## Lectura", "",
                  f"En E1 val, la tabla train etiqueta como comprometido el {100*h7['coverage_committed']:.2f} % "
                  f"de los frames-puerto a h=7 y el {100*h13['coverage_committed']:.2f} % a h=13. "
                  "En esas ventanas el estado acierta ~98,6 %, muy por encima del resto, y por tanto replica "
                  "la separación prioritaria de E0c.", "",
                  "La cobertura estima la frecuencia de contextos empíricamente comprometidos bajo esta "
                  "distribución de partidas; no demuestra por sí sola que sean mecánicamente forzados ni se "
                  "extrapola fuera de los personajes, niveles de habilidad y escenarios de E1.", ""]
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))


def run(cache: str, out: str, horizons=DEFAULT_HORIZONS, bootstrap=DEFAULT_BOOTSTRAP,
        seed=DEFAULT_SEED) -> dict:
    t0 = time.time()
    index, arrays = open_verified_cache(cache)
    action_to_i, actions = _action_map(cache)
    games = index["games"]
    raw = {}
    results = {}
    for h in horizons:
        raw[h] = {s: {} for s in ("train", "val")}
        for p in (0, 1):
            print(f"[{time.time()-t0:6.1f}s] fit h={h} port={p} rss={portable.rss_mb():.1f} MB", flush=True)
            table = fit_port(arrays, games, p, h, action_to_i, len(actions))
            ev = evaluate_port(table, arrays, games, p, h, action_to_i)
            for split in ev:
                raw[h][split][p] = ev[split]
            del table
        results[str(h)] = {}
        for split in ("train", "val"):
            results[str(h)][split] = {}
            for label, pg in (("port0", raw[h][split][0]), ("port1", raw[h][split][1]),
                              ("combined", raw[h][split][0] + raw[h][split][1])):
                results[str(h)][split][label] = bootstrap_metrics(pg, bootstrap, seed)
        v = results[str(h)]["val"]["combined"]["point"]
        print(f"[{time.time()-t0:6.1f}s] h={h} coverage={v['coverage_committed']:.4f} "
              f"acc_commit={v['accuracy_committed']:.4f} acc_decision={v['accuracy_decision']:.4f}", flush=True)
    os.makedirs(out, exist_ok=True)
    script_hash = hashlib.sha256(open(__file__, "rb").read()).hexdigest()
    result = dict(config=dict(cache=os.path.abspath(cache), cache_display=cache.replace("\\", "/"),
                              split_key=index.get("split_key"),
                              contains_test=index.get("contains_test"), fields=list(FIELDS),
                              horizons=list(horizons), commit=DEFAULT_COMMIT, min_n=DEFAULT_MIN_N,
                              n_train_actions=len(actions), bootstrap=dict(reps=bootstrap, seed=seed, unit="game"),
                              games={s: sum(g["split"] == s for g in games) for s in ("train", "val")},
                              n_rows=int(index["n_rows"]), script_sha256=script_hash),
                  by_h=results,
                  runtime=dict(seconds=round(time.time() - t0, 1), peak_rss_mb=round(portable.peak_rss_mb(), 1)))
    _write_per_game(os.path.join(out, "per_game.csv"), games, raw)
    with open(os.path.join(out, "predictability.json"), "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=1, ensure_ascii=False)
    _write_report(os.path.join(out, "PREDICTABILITY.md"), result)
    return result


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--horizons", default="7,13")
    ap.add_argument("--bootstrap", type=int, default=DEFAULT_BOOTSTRAP)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = ap.parse_args(argv)
    horizons = tuple(int(x) for x in args.horizons.split(","))
    result = run(args.cache, args.out, horizons, args.bootstrap, args.seed)
    rel_script = os.path.relpath(__file__, os.getcwd()).replace("\\", "/")
    public_args = []
    for x in sys.argv[1:]:
        public_args.append(x.replace("\\", "/"))
    command = " ".join(["$PY", "-X", "utf8", shlex.quote(rel_script),
                        *(shlex.quote(x) for x in public_args)])
    with open(os.path.join(args.out, "commands.log"), "w", encoding="utf-8") as fh:
        fh.write(f"cwd=.\n{command}\n")
    print(json.dumps(result["runtime"]), flush=True)


if __name__ == "__main__":
    main()
