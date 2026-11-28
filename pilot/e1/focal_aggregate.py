"""Agregación del evaluador focal (T-11; ruta_sota/07 §3.2-§3.3 y §4). Solo CPU; se puede regenerar.

Exige el 100 % de las unidades del plan (una ejecución parcial nunca produce ``aggregate/``). Lee los ``.npz``
por ancla, aplica los reductores registrados de cada métrica (registros por partida) y calcula:

- por evaluación, cantidad, h y subconjunto: media con **igual peso por partida** (``weighting`` del plan;
  alternativa ``anchor_weighted``, la de report.py) e IC95 bootstrap percentil por partida;
- riesgo y cobertura (reductor ``rc``) con ``predictability_reliability.bootstrap_cells``: conteos agregados
  por frames-puerto y bootstrap por partida (convención de RELIABILITY);
- en los conjuntos de partidas ``all``, ``V_a``, ``V_b`` y ``V_b_sin_exploratorias`` (02 §6.0, 06 §4.6);
- comparaciones emparejadas declaradas en el plan (Δ por partida, media sobre horizontes, igual peso);
- si el plan lo pide, la reproducción exacta del resumen exploratorio con ``cal_checkpoint_eval.paired_summary``
  y ``aggregate_paired`` (un único generador, como en result.json).

Convenciones: 10.000 réplicas y semilla 20261121 (report.py). A diferencia de report.py, cada estimando usa un
generador nuevo con esa semilla: su IC no depende de qué otros estimandos se pidan ni de su orden.
La salida es determinista byte a byte (JSON canónico, CSV con ``repr`` de float, sin tiempos ni rutas locales).

Uso:
  python -X utf8 pilot/e1/focal_aggregate.py --root D:/melee-data/e1_runs_dev/focal_x --plan-sha256 <sha>
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import os
import shutil
import sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import focal_common as FC  # noqa: E402
import focal_eval as FE  # noqa: E402
import focal_metrics as FM  # noqa: E402

EXIT_INCOMPLETE = 2
SETS = ("all", "V_a", "V_b", "V_b_sin_exploratorias")
PG_FIELDS = ("eval_id", "quantity", "h", "subset", "threshold", "gi", "sha1", "half", "n", "value", "correct",
             "selected", "denominator")


class IncompleteRun(RuntimeError):
    """Faltan unidades o alguna no coincide con su hash: no se agrega."""


def load_rows(root: str, plan: dict, plan_sha: str) -> dict:
    """eval_id -> filas concatenadas (orden de unit_id). Falla si alguna unidad no está completa."""
    missing = [u["unit_id"] for u in plan["units"] if not FE.unit_complete(root, plan_sha, u)]
    if missing:
        raise IncompleteRun(f"{len(missing)} de {len(plan['units'])} unidades incompletas: {missing[:3]}")
    parts = defaultdict(list)
    for u in plan["units"]:
        npz, _ = FE.unit_paths(root, u["unit_id"])
        with open(npz, "rb") as fh:
            parts[u["eval_id"]].append(FC.load_npz_bytes(fh.read()))
    out = {}
    for eid, ps in parts.items():
        keys = sorted(ps[0])
        if any(sorted(p) != keys for p in ps):
            raise ValueError(f"{eid}: columnas distintas entre unidades")
        out[eid] = {k: np.concatenate([p[k] for p in ps]) for k in keys}
    return out


def game_sets(plan: dict) -> dict:
    expl = set(plan["aggregate"].get("exploratory_games", []))
    sets = {"all": [], "V_a": [], "V_b": [], "V_b_sin_exploratorias": []}
    for gi, g in enumerate(plan["games"]):
        sets["all"].append(gi)
        sets["V_a" if g["half"] == "A" else "V_b"].append(gi)
        if g["half"] == "B" and g["sha1"] not in expl:
            sets["V_b_sin_exploratorias"].append(gi)
    return sets


def bootstrap_mean(values: np.ndarray, weights: np.ndarray, reps: int, seed: int, weighting: str) -> dict:
    rng = np.random.default_rng(seed)
    G = len(values)
    if weighting == "game_equal":
        point = float(values.mean())
    elif weighting == "anchor_weighted":
        point = float((values * weights).sum() / weights.sum())
    else:
        raise ValueError(weighting)
    if G < 2:
        return dict(point=point, ci95=None, n_games=G)
    draws = np.empty(reps)
    for c0 in range(0, reps, 1000):
        idx = rng.integers(0, G, size=(min(1000, reps - c0), G))
        if weighting == "game_equal":
            draws[c0:c0 + len(idx)] = values[idx].mean(1)
        else:
            draws[c0:c0 + len(idx)] = (values[idx] * weights[idx]).sum(1) / weights[idx].sum(1)
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return dict(point=point, ci95=[float(lo), float(hi)], n_games=G)


def records(plan: dict, rows: dict) -> list:
    out = []
    games = plan["games"]
    for ev in plan["evaluations"]:
        spec = FM.METRICS[ev["metric"]]
        params = dict(ev["params"], thresholds=plan["aggregate"]["thresholds"])
        for red in spec.reducers:
            for r in FM.REDUCERS[red](rows[ev["id"]], params):
                g = games[r["gi"]]
                out.append(dict(r, eval_id=ev["id"], sha1=g["sha1"], half=g["half"]))
    out.sort(key=lambda r: (r["eval_id"], r["quantity"], r["h"], r["subset"],
                            -1.0 if r["threshold"] is None else r["threshold"], r["gi"]))
    return out


def summarize(plan: dict, recs: list) -> list:
    import predictability_reliability as PR
    agg = plan["aggregate"]
    sets = {k: set(v) for k, v in game_sets(plan).items()}
    means = defaultdict(list)
    rcs = defaultdict(list)
    for r in recs:
        key = (r["eval_id"], r["quantity"], r["h"], r["subset"])
        (rcs if r["kind"] == "rc" else means)[key].append(r)
    out = []
    for key in sorted(means):
        for sname in SETS:
            rs = [r for r in means[key] if r["gi"] in sets[sname] and r["n"] > 0]
            if not rs:
                continue
            res = bootstrap_mean(np.array([r["value"] for r in rs]), np.array([r["n"] for r in rs], float),
                                 agg["bootstrap_reps"], agg["bootstrap_seed"], agg["weighting"])
            out.append(dict(eval_id=key[0], quantity=key[1], h=key[2], subset=key[3], set=sname, kind="mean",
                            weighting=agg["weighting"], n_anchor_rows=int(sum(r["n"] for r in rs)), **res))
    for key in sorted(rcs):
        taus = sorted({r["threshold"] for r in rcs[key]})
        for sname in SETS:
            gis = sorted({r["gi"] for r in rcs[key] if r["gi"] in sets[sname]})
            if not gis:
                continue
            counts = np.zeros((len(gis), len(taus), 3), np.int64)
            pos = {gi: i for i, gi in enumerate(gis)}
            tpos = {t: j for j, t in enumerate(taus)}
            for r in rcs[key]:
                if r["gi"] in pos:
                    counts[pos[r["gi"]], tpos[r["threshold"]]] = [r["correct"], r["selected"], r["denominator"]]
            cells = PR.bootstrap_cells(counts, agg["bootstrap_reps"], agg["bootstrap_seed"])
            out.append(dict(eval_id=key[0], quantity=key[1], h=key[2], subset=key[3], set=sname, kind="rc",
                            weighting=agg["rc_weighting"], n_games=len(gis),
                            by_threshold={repr(t): c for t, c in zip(taus, cells)}))
    return out


def comparisons(plan: dict, recs: list) -> list:
    """Δ = a − b por partida (media sobre los horizontes con n > 0 en ambos), igual peso por partida."""
    agg = plan["aggregate"]
    sets = game_sets(plan)
    idx = {(r["eval_id"], r["quantity"], r["h"], r["subset"], r["gi"]): r for r in recs if r["kind"] == "mean"}
    out = []
    for c in agg.get("comparisons", []):
        for sname in c.get("sets", SETS):
            deltas = []
            for gi in sets[sname]:
                ds = []
                for h in c["horizons"]:
                    ra = idx.get((c["a"], c["quantity"], h, c["subset"], gi))
                    rb = idx.get((c["b"], c["quantity"], h, c["subset"], gi))
                    if ra and rb and ra["n"] > 0 and rb["n"] > 0:
                        if ra["n"] != rb["n"]:
                            raise ValueError(f"{c['id']}: n no emparejado en la partida {gi}")
                        ds.append(ra["value"] - rb["value"])
                if ds:
                    deltas.append(float(np.mean(ds)))
            if deltas:
                res = bootstrap_mean(np.array(deltas), np.ones(len(deltas)), agg["bootstrap_reps"],
                                     agg["bootstrap_seed"], "game_equal")
                out.append(dict(id=c["id"], a=c["a"], b=c["b"], quantity=c["quantity"], subset=c["subset"],
                                horizons=list(c["horizons"]), set=sname, **res))
    return out


def _align_qroute(plan: dict, model: dict, table: dict) -> dict:
    """Alinea dos bloques sobre la clave sellada (partida, ancla, puerto, horizonte)."""
    keys = ("gi", "f", "port", "h")
    if any(k not in model or k not in table for k in keys):
        raise ValueError("bloques q_route sin clave (gi,f,port,h)")
    om = np.lexsort(tuple(np.asarray(model[k]) for k in reversed(keys)))
    ot = np.lexsort(tuple(np.asarray(table[k]) for k in reversed(keys)))
    km = np.stack([np.asarray(model[k])[om] for k in keys], 1)
    kt = np.stack([np.asarray(table[k])[ot] for k in keys], 1)
    if km.shape != kt.shape or not np.array_equal(km, kt):
        raise ValueError("q_route y tabla no están evaluados sobre exactamente las mismas anclas")
    shas = np.asarray([plan["games"][int(gi)]["sha1"] for gi in km[:, 0]])
    # q-act/direct conservan OTHER como clase evaluable. La tabla no tiene esa clase, pero en esas anclas debe
    # contar como fallo, no desaparecer del denominador; por eso manda la elegibilidad del modelo.
    eligible = np.asarray(model.get("eligible", np.ones(len(om))), bool)[om]
    return dict(sha1=shas, gi=km[:, 0], f=km[:, 1], port=km[:, 2], h=km[:, 3],
                conf=np.asarray(model["conf"])[om], correct=np.asarray(model["correct"], bool)[om],
                eligible=eligible, table_conf=np.asarray(table["conf"])[ot],
                table_correct=np.asarray(table["correct"], bool)[ot],
                table_valid=np.asarray(table.get("valid", np.ones(len(ot))), bool)[ot],
                table_committed=np.asarray(table.get("committed", np.zeros(len(ot))), bool)[ot],
                backoff_correct=np.asarray(table.get("backoff_correct", table["correct"]), bool)[ot])


def q_route_analyses(plan: dict, rows: dict) -> list:
    """Calibración en V_a y análisis en V_b para q-act o directo+qseq frente a la tabla alineada."""
    import q_riskcov as RC
    agg = plan["aggregate"]
    reps, seed = int(agg["bootstrap_reps"]), int(agg["bootstrap_seed"])
    exploratory = agg.get("exploratory_games", [])
    thresholds = tuple(agg.get("thresholds", FC.TAU_GRID))
    out = []
    for spec in agg.get("q_route", []):
        rec = _align_qroute(plan, rows[spec["model"]], rows[spec["table"]])
        for h in spec.get("horizons", sorted(set(int(x) for x in rec["h"]))):
            m = (rec["h"] == int(h)) & rec["eligible"]
            r = {k: np.asarray(v)[m] for k, v in rec.items()}
            ii_a = RC.gate_ii_a(r, int(h), taus=thresholds,
                                table_tau=float(spec.get("table_tau", 0.95)), reps=reps, seed=seed)
            half = RC.halves(r["sha1"])
            b = half == "B"
            bs = b & ~np.isin(r["sha1"], exploratory)
            item = dict(id=spec["id"], model=spec["model"], table=spec["table"], h=int(h), ii_a=ii_a)
            if b.any():
                item["ece10_V_b"] = RC.ece_bootstrap(r["sha1"][b], r["conf"][b], r["correct"][b],
                                                      n_bins=10, reps=reps, seed=seed)
                item["aurc_V_b"] = RC.aurc_bootstrap(r["sha1"][b], r["conf"][b], r["correct"][b],
                                                      reps=reps, seed=seed)
                decision = b & ~r["table_committed"]
                if decision.any():
                    item["ii_b_V_b"] = RC.ii_b(r["sha1"], r["correct"],
                                                {"table_backoff": r["backoff_correct"]}, decision,
                                                reps=reps, seed=seed)
            if bs.any():
                item["ece10_V_b_sin_exploratorias"] = RC.ece_bootstrap(
                    r["sha1"][bs], r["conf"][bs], r["correct"][bs], n_bins=10, reps=reps, seed=seed)
                item["ii_a_sin_exploratorias"] = RC.gate_ii_a(
                    r, int(h), taus=thresholds, table_tau=float(spec.get("table_tau", 0.95)),
                    exclude_games_b=exploratory, reps=reps, seed=seed)
            out.append(item)
    return out


def legacy_rows(plan: dict, recs: list) -> list:
    """Registros -> filas con el formato de cal_checkpoint_eval._metric_row (para la prueba de aceptación (c))."""
    evs = {e["id"]: e for e in plan["evaluations"]}
    out = []
    for r in recs:
        ev = evs[r["eval_id"]]
        lab = ev.get("labels") or {}
        if not lab or r["kind"] != "mean":
            continue
        fam = lab["family"]
        if fam == "q":
            ok = r["quantity"] == "controller_nll" and r["subset"] == "all"
        else:
            ok = r["quantity"] in ("action_error", "action_nll") and r["subset"] == "event"
        if ok:
            out.append(dict(run=lab["run"], architecture=lab["architecture"], family=fam, seed=0, split="val",
                            game=r["sha1"], metric=r["quantity"], h=r["h"], variant=lab["variant"],
                            subset="all" if fam == "q" else "event", n=r["n"], value=r["value"]))
    return out


def _csv_bytes(rows: list, fields: tuple) -> bytes:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(fields)
    for r in rows:
        w.writerow(["" if r.get(k) is None else (repr(r[k]) if isinstance(r.get(k), float) else r[k])
                    for k in fields])
    return buf.getvalue().encode("utf-8")


def aggregate(root: str, plan_sha256: str) -> dict:
    plan = FE.read_plan(root, plan_sha256, check_code="aggregate")
    rows = load_rows(root, plan, plan_sha256)
    recs = records(plan, rows)
    files = {"per_game.csv": _csv_bytes(recs, PG_FIELDS),
             "summary.json": FC.canonical_json(dict(schema=FC.AGG_SCHEMA, plan_sha256=plan_sha256,
                                                    sets={k: len(v) for k, v in game_sets(plan).items()},
                                                    summaries=summarize(plan, recs))),
             "comparisons.json": FC.canonical_json(comparisons(plan, recs))}
    if plan["aggregate"].get("q_route"):
        files["q_route_analysis.json"] = FC.canonical_json(q_route_analyses(plan, rows))
    if plan["aggregate"].get("legacy_paired"):
        import cal_checkpoint_eval as CE
        lrows = legacy_rows(plan, recs)
        paired = CE.paired_summary(lrows)
        files["legacy_metrics_per_game.csv"] = _csv_bytes(
            [dict(r, game=r["game"][:10]) for r in lrows],
            ("run", "architecture", "family", "seed", "split", "game", "metric", "h", "variant", "subset", "n",
             "value"))
        files["legacy_paired.json"] = FC.canonical_json(dict(paired=[dict(p, game=p["game"][:10]) for p in paired],
                                                             metrics=CE.aggregate_paired(paired)))
    manifest = dict(schema=FC.AGG_SCHEMA, plan_sha256=plan_sha256,
                    code_drift_not_used_by_aggregation=plan["_code_drift"],
                    files={k: FC.sha256_bytes(v) for k, v in sorted(files.items())})
    files["manifest.json"] = FC.canonical_json(manifest)
    tmp = os.path.join(root, f"aggregate.tmp-{os.getpid()}")
    if os.path.exists(tmp):
        shutil.rmtree(tmp)
    for name, data in files.items():
        FC.atomic_write_bytes(os.path.join(tmp, name), data)
    final = os.path.join(root, "aggregate")
    if os.path.exists(final):
        shutil.rmtree(final)
    os.replace(tmp, final)
    return manifest


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--plan-sha256", required=True)
    a = ap.parse_args(argv)
    try:
        manifest = aggregate(a.root, a.plan_sha256)
    except IncompleteRun as exc:
        print(f"ejecución incompleta: {exc}", file=sys.stderr)
        return EXIT_INCOMPLETE
    print(json.dumps(manifest, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
