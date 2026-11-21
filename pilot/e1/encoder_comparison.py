"""Resumen emparejado de q: encoder prereg frente a prereg16 con items."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from collections import defaultdict

import numpy as np

ARMS = ("prereg", "prereg16_items")
FIELDS = ("buttons", "stick", "cstick")
HORIZONS = (7, 13)
N_PARAMS = {"prereg": 1_492_116, "prereg16_items": 1_540_692}


def paired_deltas(records: list[dict], regime: str) -> list[dict]:
    """Diferencia prereg16_items-prereg por semilla/partida, media con peso igual entre h=7 y h=13."""
    values = {}
    seeds, gids = set(), set()
    for row in records:
        if row["regime"] != regime or row["field"] not in FIELDS or int(row["h"]) not in HORIZONS:
            continue
        key = (row["arm"], int(row["seed"]), row["gid"], int(row["h"]), row["field"])
        if key in values:
            raise ValueError(f"fila duplicada: {key}")
        values[key] = float(row["nll"])
        seeds.add(int(row["seed"]))
        gids.add(row["gid"])
    out = []
    for seed in sorted(seeds):
        for gid in sorted(gids):
            dh = {}
            for h in HORIZONS:
                totals = {}
                for arm in ARMS:
                    keys = [(arm, seed, gid, h, field) for field in FIELDS]
                    if not all(key in values for key in keys):
                        raise ValueError(f"combinación incompleta: arm={arm} seed={seed} gid={gid} h={h}")
                    totals[arm] = sum(values[key] for key in keys)
                dh[h] = totals["prereg16_items"] - totals["prereg"]
            out.append(dict(seed=seed, gid=gid, delta_h7=dh[7], delta_h13=dh[13],
                            delta=float(np.mean(list(dh.values())))))
    if not out:
        raise ValueError(f"sin filas para {regime}")
    return out


def estimate(paired: list[dict]) -> float:
    """Media de partidas dentro de cada semilla y luego media de semillas."""
    by_seed = defaultdict(list)
    for row in paired:
        by_seed[int(row["seed"])].append(float(row["delta"]))
    return float(np.mean([np.mean(vals) for vals in by_seed.values()]))


def component_deltas(records: list[dict], regime: str) -> dict:
    """Diferencias por componente y horizonte, emparejadas por semilla y partida."""
    values = {(r["arm"], int(r["seed"]), r["gid"], int(r["h"]), r["field"]): float(r["nll"])
              for r in records if r["regime"] == regime and r["field"] in FIELDS and int(r["h"]) in HORIZONS}
    out = {}
    for field in FIELDS:
        by_h = {}
        for h in HORIZONS:
            keys = sorted((seed, gid) for arm, seed, gid, hh, ff in values
                          if arm == "prereg" and hh == h and ff == field)
            diffs = [values[("prereg16_items", seed, gid, h, field)]
                     - values[("prereg", seed, gid, h, field)] for seed, gid in keys]
            by_h[f"h{h}"] = float(np.mean(diffs))
        out[field] = dict(**by_h, mean=float(np.mean(list(by_h.values()))))
    return out


def bootstrap_ci(paired: list[dict], seed: int = 20261121, B: int = 10_000) -> list[float]:
    """IC percentil por clusters de partida, conservando dentro las parejas de semillas."""
    by_gid = defaultdict(dict)
    for row in paired:
        by_gid[row["gid"]][int(row["seed"])] = float(row["delta"])
    gids = sorted(by_gid)
    seeds = sorted(set.intersection(*[set(by_gid[g]) for g in gids]))
    if len(gids) < 2 or not seeds:
        raise ValueError("se requieren al menos dos partidas y semillas comunes")
    matrix = np.array([[by_gid[g][s] for s in seeds] for g in gids], dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(gids), size=(B, len(gids)))
    draws = matrix[idx].mean(axis=(1, 2))
    return [float(x) for x in np.percentile(draws, [2.5, 97.5])]


def hierarchical_ci(paired: list[dict], seed: int = 20261121, B: int = 10_000) -> list[float]:
    """Sensibilidad: remuestrea clusters de partida y pares de semillas."""
    by_gid = defaultdict(dict)
    for row in paired:
        by_gid[row["gid"]][int(row["seed"])] = float(row["delta"])
    gids = sorted(by_gid)
    seeds = sorted(set.intersection(*[set(by_gid[g]) for g in gids]))
    matrix = np.array([[by_gid[g][s] for s in seeds] for g in gids], dtype=float)
    rng = np.random.default_rng(seed)
    gi = rng.integers(0, len(gids), size=(B, len(gids)))
    si = rng.integers(0, len(seeds), size=(B, len(seeds)))
    draws = matrix[gi[:, :, None], si[:, None, :]].mean(axis=(1, 2))
    return [float(x) for x in np.percentile(draws, [2.5, 97.5])]


def _read_json(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_run(run: str, arm: str, cache: str | None = None, projectiles: str | None = None) -> tuple[list[dict], dict]:
    cfg, timing = _read_json(os.path.join(run, "config.json")), _read_json(os.path.join(run, "timing.json"))
    eval_info = _read_json(os.path.join(run, "eval_info.json"))
    expected_kind = "prereg" if arm == "prereg" else "prereg16"
    expected_label = "q_prereg" if arm == "prereg" else "q_prereg16_items"
    required = dict(arm="q", enc_kind=expected_kind, batch=128, max_steps=300, lr=0.001,
                    anchor_stride=4, regime="mix", precision="fp32", attn="math", tf32=False)
    bad = {k: (cfg.get(k), v) for k, v in required.items() if cfg.get(k) != v}
    if bad:
        raise ValueError(f"configuración no comparable en {run}: {bad}")
    if cfg.get("label") != expected_label or timing.get("steps") != 300:
        raise ValueError(f"label/pasos incorrectos en {run}")
    if cache and os.path.normcase(os.path.abspath(cfg.get("cache", ""))) != os.path.normcase(os.path.abspath(cache)):
        raise ValueError(f"caché distinta en {run}: {cfg.get('cache')}")
    got_projectiles = cfg.get("projectiles")
    if arm == "prereg" and got_projectiles:
        raise ValueError(f"el brazo base no debe leer items: {run}")
    if arm == "prereg16_items" and (not projectiles or
            os.path.normcase(os.path.abspath(got_projectiles or "")) != os.path.normcase(os.path.abspath(projectiles))):
        raise ValueError(f"sidecar distinto en {run}: {got_projectiles}")
    rows = []
    with open(os.path.join(run, "metrics_per_game.csv"), encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if (row["model"] not in (f"{expected_label}@I_full", f"{expected_label}@I_human")
                    or row["family"] != "q" or row["field"] not in FIELDS
                    or int(row["h"]) not in HORIZONS or not row["subset"].startswith("all@")):
                continue
            rows.append(dict(arm=arm, seed=int(row["seed"]), regime=row["model"].split("@", 1)[1],
                             gid=row["subset"].split("@", 1)[1], h=int(row["h"]), field=row["field"],
                             n=int(row["n"]), nll=float(row["nll"])))
    gids = {r["gid"] for r in rows}
    if len(gids) != 6 or len(rows) != 2 * 2 * 3 * 6:
        raise ValueError(f"métricas incompletas en {run}: {len(gids)} partidas, {len(rows)} filas")
    cost = dict(arm=arm, seed=int(cfg["seed"]), run=os.path.abspath(run), n_params=N_PARAMS[arm],
                train_seconds=timing["train_seconds"], step_ms_p50=timing["step_ms_p50"],
                samples_per_s=timing["samples_per_s_overall"], vram_peak_mb=timing["vram_peak_alloc_mb"],
                eval_seconds=eval_info["eval_seconds"], flops_per_step=timing.get("flops_per_step"),
                projected_hours_48828_steps=timing["train_seconds"] / 300 * 48_828 / 3600)
    return rows, cost


def _write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)


def summarize(base_runs, alt_runs, cache, projectiles, out_dir):
    idx = _read_json(os.path.join(cache, "index.json"))
    split_counts = {sp: sum(g["split"] == sp for g in idx["games"]) for sp in ("train", "val", "test")}
    if idx.get("contains_test") or split_counts != {"train": 20, "val": 6, "test": 0}:
        raise ValueError(f"caché fuera del protocolo 20/6 sin test: {split_counts}")
    if tuple(np.load(projectiles, mmap_mode="r").shape) != (idx["n_rows"], 4, 7):
        raise ValueError("sidecar de items desalineado con las filas base")
    records, costs = [], []
    for arm, runs in (("prereg", base_runs), ("prereg16_items", alt_runs)):
        for run in runs:
            rr, cc = load_run(run, arm, cache, projectiles)
            records += rr
            costs.append(cc)
    for arm in ARMS:
        seeds = sorted({r["seed"] for r in records if r["arm"] == arm})
        if seeds != [0, 1, 2]:
            raise ValueError(f"semillas incorrectas en {arm}: {seeds}")
    paired_all = []
    summary = {}
    for regime in ("I_full", "I_human"):
        paired = paired_deltas(records, regime)
        for row in paired:
            paired_all.append(dict(regime=regime, **row))
        summary[regime] = dict(
            delta=estimate(paired),
            ci95_games=bootstrap_ci(paired),
            ci95_hierarchical=hierarchical_ci(paired),
            by_seed={str(s): float(np.mean([r["delta"] for r in paired if r["seed"] == s])) for s in (0, 1, 2)},
            by_horizon={str(h): float(np.mean([r[f"delta_h{h}"] for r in paired])) for h in HORIZONS},
            by_component=component_deltas(records, regime),
            n_games=len({r["gid"] for r in paired}), n_seeds=3)
    os.makedirs(out_dir, exist_ok=True)
    _write_csv(os.path.join(out_dir, "nll_by_game.csv"), records)
    _write_csv(os.path.join(out_dir, "paired_deltas.csv"), paired_all)
    _write_csv(os.path.join(out_dir, "costs.csv"), costs)
    inputs = [os.path.join(cache, "index.json"), os.path.join(cache, "vocab.json"), projectiles]
    all_runs = list(base_runs) + list(alt_runs)
    run_hashes = {}
    for run in all_runs:
        files = ["config.json", "metrics_per_game.csv", "timing.json", "ckpt.pt"]
        run_hashes[os.path.abspath(run)] = {name: _sha256(os.path.join(run, name)) for name in files}
    manifest = dict(cache=os.path.abspath(cache), projectiles=os.path.abspath(projectiles),
                    split_counts=split_counts, n_rows=idx["n_rows"],
                    hashes={os.path.abspath(p): _sha256(p) for p in inputs},
                    games=[{k: game[k] for k in ("sha1", "split", "start", "n")} for game in idx["games"]],
                    run_hashes=run_hashes,
                    base_runs=[os.path.abspath(x) for x in base_runs], alt_runs=[os.path.abspath(x) for x in alt_runs],
                    note_costs="prereg seed 2 tuvo salto de reloj/suspensión; costes de brazos no son comparables")
    result = dict(status="EXPLORATORIO; validación 20/6; no test", contrast="prereg16_items - prereg",
                  lower_is_better=True, bootstrap=dict(seed=20261121, B=10_000), summary=summary,
                  costs=costs,
                  cost_summary={arm: {k: float(np.median([c[k] for c in costs if c["arm"] == arm]))
                                      for k in ("train_seconds", "step_ms_p50", "samples_per_s", "vram_peak_mb",
                                                "eval_seconds", "flops_per_step", "projected_hours_48828_steps")}
                                for arm in ARMS}, manifest=manifest)
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2, ensure_ascii=False)
        fh.write("\n")
    with open(os.path.join(out_dir, "manifest.json"), "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2, ensure_ascii=False)
        fh.write("\n")
    p, q = summary["I_full"], summary["I_human"]
    md = f"""# Resultado exploratorio: q `prereg16+items` frente a `prereg`

Contraste reportado: **prereg16+items − prereg** en NLL total; negativo favorece al alternativo.

| Régimen | Δ NLL | IC95 por partida | IC95 jerárquico |
|---|---:|---:|---:|
| I_full (primaria) | {p['delta']:+.6f} | [{p['ci95_games'][0]:+.6f}, {p['ci95_games'][1]:+.6f}] | [{p['ci95_hierarchical'][0]:+.6f}, {p['ci95_hierarchical'][1]:+.6f}] |
| I_human (secundaria) | {q['delta']:+.6f} | [{q['ci95_games'][0]:+.6f}, {q['ci95_games'][1]:+.6f}] | [{q['ci95_hierarchical'][0]:+.6f}, {q['ci95_hierarchical'][1]:+.6f}] |

Primaria por horizonte: h7 {p['by_horizon']['7']:+.6f}; h13 {p['by_horizon']['13']:+.6f}.
Primaria por semilla: {p['by_seed']}.

Primaria por componente (media h7/h13): buttons {p['by_component']['buttons']['mean']:+.6f};
stick {p['by_component']['stick']['mean']:+.6f}; cstick {p['by_component']['cstick']['mean']:+.6f}.

Diagnóstico exploratorio sobre 6 partidas de val y 3 semillas. No abre test ni decide puertas. Los costes entre
brazos no son comparables: durante `prereg` s2 hubo un salto de reloj/suspensión y toda la campaña base se midió
en un estado de potencia distinto; se conservan los valores instrumentados en `costs.csv` con esta advertencia.
"""
    with open(os.path.join(out_dir, "SUMMARY.md"), "w", encoding="utf-8") as fh:
        fh.write(md)
    return result


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-runs", nargs=3, required=True)
    ap.add_argument("--alt-runs", nargs=3, required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--projectiles", required=True)
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args(argv)
    result = summarize(a.base_runs, a.alt_runs, a.cache, a.projectiles, a.out_dir)
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
