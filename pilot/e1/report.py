"""Comparaciones de E1 con IC95 bootstrap por partida (definiciones de preregistration.json reglas_generales).

- Métrica por partida: media ponderada por anclas dentro de la partida (filas `subset@gid` de *_per_game.csv).
- Δ̄ = media sobre semillas de A − B (B = mejor suelo, elegido en el propio conjunto de evaluación: conservador).
- σ_semillas: sd (ddof=1) de Δ_s entre semillas (None con < 2 semillas).
- Mejora relativa: acierto -> (err_B − err_A)/err_B con err = 1 − acierto; pérdidas -> (L_B − L_A)/L_B.
- IC: bootstrap percentil por partida, 10.000 réplicas, semilla 20261121, con los valores por partida ya promediados
  entre semillas y media ponderada por anclas.
Este script NO aplica umbrales de puerta: produce las cantidades; los umbrales están en el preregistro sellado.

Uso:
  python -X utf8 pilot/e1/report.py --floors RUN_SUELOS --runs RUN_W0S_s0 RUN_W0S_s1 ... \
      --spec g1dyn --model "w0s@I_full_present_q_mix" --out informe.json
  python -X utf8 pilot/e1/report.py --runs A_s0 A_s1 --runs-b B_s0 B_s1 --model "bc@I_full" --model-b "bc@I_full" \
      --field stick --h 1 --subset all --metric nll
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402

import e1common as E  # noqa: E402

BOOT_SEED, BOOT_B = 20261121, 10_000
LOWER_BETTER = {"nll", "mae", "rmse"}
DYN_FLOORS = ["persist", "constvel", "constvel_fd", "condmean", "majority", "marginal"]
Q_FLOORS = ["marginal", "persist", "cond_act", "cond_act_prev"]

SPECS = {
    # G1-dyn: acción en eventos, h = 4 y 8 (métrica primaria del preregistro)
    "g1dyn": [dict(family="dyn", field="action", h=h, subset="event", metric="acc", floors=DYN_FLOORS)
              for h in (4, 8)],
    # G1-q (i): NLL del mando del rival frente a la marginal; (ii) acción del rival en cambios a h = D+1
    "g1q_nll": [dict(family="q", field=c, h=h, subset="all", metric="nll", floors=["marginal"])
                for c in ("buttons", "stick", "cstick") for h in (1, 7, 13, 19)],
    "g1q_total": [dict(family="q", field="controller", h=h, subset="all", metric="nll", floors=["marginal"])
                  for h in (7, 13)],
    "g1q_act": [dict(family="dyn", field="action", h=h, subset="ev_action_change", metric="acc", floors=DYN_FLOORS)
                for h in (7, 13)],
    "commit": [dict(family="dyn", field="action", h=h, subset=s, metric="acc", floors=DYN_FLOORS)
               for h in (4, 7, 8, 13) for s in ("committed", "decision", "event_decision")],
}


def read_csv(path):
    with open(path, encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def per_game(rows, model, sp):
    """-> {seed: {gid: (valor, n)}} para la fila (model, family, field, h, subset) y métrica."""
    if sp["family"] == "q" and sp["field"] == "controller" and sp["metric"] == "nll":
        parts = [per_game(rows, model, dict(sp, field=field)) for field in ("buttons", "stick", "cstick")]
        if not any(parts):
            return {}
        if not all(part.keys() == parts[0].keys() for part in parts):
            raise ValueError("NLL total incompleta por semilla")
        totals = {}
        for seed, games in parts[0].items():
            if not all(part[seed].keys() == games.keys() for part in parts):
                raise ValueError("NLL total incompleta por partida")
            totals[seed] = {}
            for gid, (_, n) in games.items():
                if not all(part[seed][gid][1] == n for part in parts):
                    raise ValueError("los componentes de la NLL requieren las mismas anclas")
                totals[seed][gid] = (sum(part[seed][gid][0] for part in parts), n)
        return totals
    out = {}
    for r in rows:
        if (r["model"] != model or r["family"] != sp["family"] or r["field"] != sp["field"]
                or str(r["h"]) != str(sp["h"]) or not r.get(sp["metric"])):
            continue
        sub, gid = r["subset"].split("@")
        if sub != sp["subset"]:
            continue
        out.setdefault(r["seed"], {})[gid] = (float(r[sp["metric"]]), int(r["n"]))
    return out


def load_rows(runs, kind):
    rows = []
    for d in runs:
        fn = "floors_per_game.csv" if kind == "floors" else "metrics_per_game.csv"
        rows += read_csv(os.path.join(d, fn))
    return rows


def agg(pg):
    """Media ponderada por anclas de un dict gid -> (v, n)."""
    v = np.array([x[0] for x in pg.values()])
    n = np.array([x[1] for x in pg.values()], float)
    return float((v * n).sum() / n.sum()) if n.sum() else float("nan")


def compare(rows_a, model_a, rows_b, model_b, sp, rng, confidence=0.95, paired_models=False):
    A = per_game(rows_a, model_a, sp)
    B = per_game(rows_b, model_b, sp)
    if not A or not B:
        return None
    if paired_models and A.keys() != B.keys():
        raise ValueError("la comparación entre modelos requiere las mismas semillas")
    gids = sorted(next(iter(A.values())))
    if any(set(x) != set(gids) for x in list(A.values()) + list(B.values())):
        raise ValueError("faltan partidas en la comparación emparejada")
    if len(gids) < 2:
        return None
    a_s = {s: agg({g: v[g] for g in gids}) for s, v in A.items()}
    b_s = {s: agg({g: v[g] for g in gids}) for s, v in B.items()}
    ma, mb = np.mean(list(a_s.values())), np.mean(list(b_s.values()))
    if len(B) == 1:
        ds = [a - list(b_s.values())[0] for a in a_s.values()]
    else:
        common = sorted(set(a_s) & set(b_s))
        ds = [a_s[s] - b_s[s] for s in common]
    sd = float(np.std(ds, ddof=1)) if len(ds) >= 2 else None
    va = np.array([np.mean([A[s][g][0] for s in A]) for g in gids])
    vb = np.array([np.mean([B[s][g][0] for s in B]) for g in gids])
    n = np.array([B[next(iter(B))][g][1] for g in gids], float)
    d = va - vb
    idx = rng.integers(0, len(gids), (BOOT_B, len(gids)))
    bs = (d[idx] * n[idx]).sum(1) / n[idx].sum(1)
    tail = 50 * (1 - confidence)
    lo, hi = np.percentile(bs, [tail, 100 - tail])
    lower = sp["metric"] in LOWER_BETTER
    rel = (mb - ma) / mb if lower else ((1 - mb) - (1 - ma)) / (1 - mb)
    return dict(a=float(ma), b=float(mb), delta=float(ma - mb), sd_seeds=sd, n_seeds_a=len(A), n_seeds_b=len(B),
                rel_improvement=float(rel), confidence=confidence, ci=[float(lo), float(hi)],
                **({"ci95": [float(lo), float(hi)]} if confidence == 0.95 else {}), n_games=len(gids),
                favorable_ci=bool(hi < 0) if lower else bool(lo > 0))


def best_floor(rows_f, sp, rng):
    lower = sp["metric"] in LOWER_BETTER
    cands = []
    for fl in sp["floors"]:
        pg = per_game(rows_f, fl, sp)
        if pg:
            cands.append((agg(next(iter(pg.values()))), fl))
    if not cands:
        return None
    return (min if lower else max)(cands)[1]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--floors", default=None)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--model", required=True, help="nombre de fila del modelo A, p. ej. 'w0s@I_full_present_q_mix'")
    ap.add_argument("--runs-b", nargs="+", default=None)
    ap.add_argument("--model-b", default=None)
    ap.add_argument("--spec", choices=sorted(SPECS), default=None)
    ap.add_argument("--family", default="dyn")
    ap.add_argument("--field", default="action")
    ap.add_argument("--h", default="4")
    ap.add_argument("--subset", default="event")
    ap.add_argument("--metric", default="acc")
    ap.add_argument("--out", default=None)
    ap.add_argument("--confidence", type=float, choices=(0.95, 0.9875), default=0.95,
                    help="usar 0.9875 para las cuatro comparaciones confirmatorias de G1-rep")
    a = ap.parse_args(argv)
    rng = np.random.default_rng(BOOT_SEED)
    rows_a = load_rows(a.runs, "model")
    specs = SPECS[a.spec] if a.spec else [dict(family=a.family, field=a.field, h=a.h, subset=a.subset,
                                                metric=a.metric, floors=[])]
    out = []
    for sp in specs:
        if a.runs_b:
            r = compare(rows_a, a.model, load_rows(a.runs_b, "model"),
                        a.model_b or a.model, sp, rng, confidence=a.confidence, paired_models=True)
            vs = a.model_b or a.model
        else:
            rows_f = load_rows([a.floors], "floors")
            vs = best_floor(rows_f, sp, rng)
            r = compare(rows_a, a.model, rows_f, vs, sp, rng, confidence=a.confidence) if vs else None
        out.append(dict(spec={k: v for k, v in sp.items() if k != "floors"}, model=a.model, vs=vs, result=r))
        if r:
            print(f"{sp['field']:8s} h={sp['h']:>2} {sp['subset']:16s} {sp['metric']:4s} A={r['a']:.4f} "
                  f"B[{vs}]={r['b']:.4f} Δ={r['delta']:+.4f} rel={r['rel_improvement']:+.3f} "
                  f"IC{100 * r['confidence']:g}=[{r['ci'][0]:+.4f},{r['ci'][1]:+.4f}] sd={r['sd_seeds']} partidas={r['n_games']}")
        else:
            print(f"{sp}: sin datos")
    if a.out:
        E.dump_json(a.out, dict(bootstrap=dict(seed=BOOT_SEED, B=BOOT_B), runs=a.runs, floors=a.floors,
                                runs_b=a.runs_b, comparisons=out))
    return out


if __name__ == "__main__":
    main()
