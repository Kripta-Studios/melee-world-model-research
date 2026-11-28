"""Compara la reproducción focal del exploratorio con evidence/E1/reduced_predictability/cal_checkpoint_exploratory.

Solo lee: ``<root>/aggregate/legacy_*`` (salida de focal_aggregate.py con el preset ``legacy_exploratory``) y los
ficheros de evidencia ``metrics_per_game.csv`` y ``result.json``. No modifica evidence/.

Tolerancias (justificadas en ruta_sota/anexos/T11_evaluador_focal.md):
- ``n`` (anclas o eventos por partida) y errores de acción: exactos (son conteos enteros; 1e-12 por el cociente);
- NLL por partida: |Δ| <= 1e-4 absoluta. El exploratorio suma en float32 en la GPU por trozos y el focal guarda la
  NLL por ancla en float32 y promedia en float64; el error de redondeo esperado es O(√n·ε32·|NLL|) ≈ 1e-5;
- resumen emparejado (Δ medio e IC95): |Δ| <= 1e-5.

Uso:
  python -X utf8 pilot/e1/focal_repro_check.py --root D:/melee-data/e1_runs_dev/focal_repro --plan-sha256 <sha>
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import e1common as E  # noqa: E402
import focal_common as FC  # noqa: E402
import focal_eval as FE  # noqa: E402

EVIDENCE = os.path.join(E.REPO, "evidence", "E1", "reduced_predictability", "cal_checkpoint_exploratory")
TOL_NLL, TOL_ERR, TOL_SUMMARY = 1e-4, 1e-12, 1e-5
KEY = ("run", "architecture", "family", "game", "metric", "h", "variant")


def _read_csv(path):
    with open(path, encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def compare(root: str, plan_sha256: str) -> dict:
    ev_rows = _read_csv(os.path.join(EVIDENCE, "metrics_per_game.csv"))
    with open(os.path.join(EVIDENCE, "result.json"), encoding="utf-8") as fh:
        ev_result = json.load(fh)
    mine = _read_csv(os.path.join(root, "aggregate", "legacy_metrics_per_game.csv"))
    with open(os.path.join(root, "aggregate", "legacy_paired.json"), encoding="utf-8") as fh:
        my_paired = json.load(fh)
    ref = {tuple(r[k] for k in KEY): r for r in ev_rows}
    got = {tuple(r[k] for k in KEY): r for r in mine}
    missing, extra = sorted(set(ref) - set(got)), sorted(set(got) - set(ref))
    worst = {}
    n_mismatch = 0
    for key in sorted(set(ref) & set(got)):
        a, b = ref[key], got[key]
        if int(a["n"]) != int(b["n"]):
            n_mismatch += 1
        if a["value"] in ("", "None") or b["value"] == "":
            continue
        d = abs(float(a["value"]) - float(b["value"]))
        grp = (key[2], key[4], key[6])
        if d > worst.get(grp, (0.0,))[0]:
            worst[grp] = (d, key[3], key[5], key[1])
    rows_ok = not missing and not extra and n_mismatch == 0 and all(
        d <= (TOL_NLL if "nll" in g[1] else TOL_ERR) for g, (d, *_rest) in worst.items())
    summary = []
    by = {(m["family"], m["metric"], m["variant"]): m for m in my_paired["metrics"]}
    for m in ev_result["metrics"]:
        k = (m["family"], m["metric"], m["variant"])
        mm = by.get(k)
        diffs = {f: abs(m[f] - mm[f]) for f in ("delta_mean", "ci95_low", "ci95_high")} if mm else None
        summary.append(dict(family=k[0], metric=k[1], variant=k[2], evidence=dict(
            delta_mean=m["delta_mean"], ci95=[m["ci95_low"], m["ci95_high"]]),
            focal=None if mm is None else dict(delta_mean=mm["delta_mean"], ci95=[mm["ci95_low"], mm["ci95_high"]],
                                               n_games=mm["n_games"]),
            max_abs_diff=None if diffs is None else max(diffs.values())))
    summary_ok = all(s["max_abs_diff"] is not None and s["max_abs_diff"] <= TOL_SUMMARY for s in summary)
    # tiempos por checkpoint (no deterministas: fuera de aggregate/)
    timing = FE.timing_summary(root, plan_sha256)
    ev_timing = {}
    for t in ev_result["timing"]:
        ev_timing[(t["run"], t.get("variant", "core"))] = t["seconds"]
    return dict(rows_compared=len(set(ref) & set(got)), rows_missing=len(missing), rows_extra=len(extra),
                n_mismatch=n_mismatch, rows_ok=rows_ok, summary_ok=summary_ok,
                worst_abs_diff={"/".join(g): dict(abs_diff=v[0], game=v[1], h=v[2], architecture=v[3])
                                for g, v in sorted(worst.items())},
                summary=summary, timing_focal_s=timing,
                timing_exploratory_s={f"{r}|{v}": s for (r, v), s in sorted(ev_timing.items())},
                tolerances=dict(nll_abs=TOL_NLL, error_abs=TOL_ERR, summary_abs=TOL_SUMMARY))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--plan-sha256", required=True)
    a = ap.parse_args(argv)
    res = compare(a.root, a.plan_sha256)
    FC.atomic_write_json(os.path.join(a.root, "repro_check.json"), res)
    print(json.dumps(res, ensure_ascii=False, indent=1))
    return 0 if res["rows_ok"] and res["summary_ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
