"""Monte Carlo: ¿reproduce el análisis de pilot/e3 las tasas de error y de potencia de R5?

Objetivos (ruta_sota/anexos/R5_power_a0a1.json y R5_power_e3.json, 200.000 réplicas, aproximación normal):
- A1 (margen, Holm m = 6, unilateral, bootstrap por bloques): FWER nula 0,0493; muerte errónea con 0,5 stocks en
  una celda 0,7155 (48 por celda) y 0,1219 (200); en tres celdas 0,4035 (48).
- A0 (Fisher unilateral α = 0,10, 48 por brazo): potencia 0,721 (p0 = 0,25, δ = 0,20) y 0,943 (p0 = 0, δ = 0,15).
- Cribado (96 por brazo y D, α₁ = 0,10): P(seleccionar una D con 0,5 stocks) = 0,674; P(alguna D | nulo) = 0,271.
- Confirmación (1.200 por brazo): P(«sin efecto» del margen ±0,5) = 0,966 con Δ = 0 y 0,532 con Δ = 0,25 (σ = 3).
- Dos fases (lógica de selección + Holm de la confirmación, p analíticas como en R5): FWER 0,0411 (nulo global) y
  P(rechazo HP-1a en D = 6) = 0,6373 con 0,5 stocks solo en D = 6 (FWER 0,0435).

Uso:  python -X utf8 pilot/e3/tests/power_mc.py [--R-scale 1.0] [--B 1000] [--out res.json]
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import analysis as A  # noqa: E402
import synth  # noqa: E402

TARGETS = {
    "A1_FWER_nulo_n48": 0.0493, "A1_kill_falso_1celda_n48": 0.7155, "A1_kill_falso_1celda_n200": 0.1219,
    "A1_kill_falso_3celdas_n48": 0.4035,
    "A0_fisher_n48_p0.25_d0.20": 0.721, "A0_fisher_n48_p0.0_d0.15": 0.943,
    "cribado_P_sel_delta0.5": 0.674, "cribado_P_alguna_nulo": 0.271,
    "conf_sin_efecto_sigma3_delta0": 0.966, "conf_sin_efecto_sigma3_delta0.25": 0.532,
    "dos_fases_FWER_nulo": 0.0411, "dos_fases_HP1a_D6_efecto_D6": 0.6373, "dos_fases_FWER_efecto_D6": 0.0435,
}


def mc_sd(p, R):
    return math.sqrt(max(p * (1 - p), 1e-12) / R)


def sim_A1(cfg, n_cell, effects, R, B, seed, sigma=2.0):
    """Proporción de réplicas sin ningún rechazo de margen (muerte) en la familia de A1."""
    c = cfg["A1"]
    rng = np.random.default_rng(seed)
    none = 0
    for _ in range(R):
        brng = np.random.default_rng(int(rng.integers(2 ** 63)))
        memo, ps = {}, []
        groups = {}
        for D in c["delays"]:
            groups[("ctl", D)] = sum((synth.normal_rows("A1", "a_own", D, rv, n_cell, 0.0, sigma, rng)
                                      for rv in c["family_rivals"]), [])
            for arm in c["treatment_arms"]:
                groups[(arm, D)] = sum((synth.normal_rows("A1", arm, D, rv, n_cell, effects.get((arm, D), 0.0),
                                                          sigma, rng) for rv in c["family_rivals"]), [])
        for arm in c["treatment_arms"]:
            for D in c["delays"]:
                ct = A.contrast(groups[(arm, D)], groups[("ctl", D)], "stock_margin", cfg, brng, B, memo,
                                keys=(f"{arm}|{D}", f"ctl|{D}"))
                ps.append(ct["p_greater"])
        none += not any(A.holm(ps, c["holm_alpha"])["reject"])
    return none / R


def sim_fisher(n, p0, p1, alpha, R, seed):
    rng = np.random.default_rng(seed)
    rej = 0
    for _ in range(R):
        x1, x0 = rng.binomial(n, p1), rng.binomial(n, p0)
        T = [{"status": "ok", "score": 1.0 if i < x1 else 0.0} for i in range(n)]
        C = [{"status": "ok", "score": 1.0 if i < x0 else 0.0} for i in range(n)]
        rej += A.fisher_greater(T, C)["p"] < alpha
    return rej / R


def sim_screen(cfg, R, B, seed, delta_one=0.5, sigma=2.0):
    """(P(p < α₁ y Δ̂ > 0) en una D con efecto, P(alguna de {4, 6, 18} seleccionada | nulo))."""
    c = copy.deepcopy(cfg["E3_cribado"])
    rng = np.random.default_rng(seed)
    sel_eff, any_null = 0, 0
    for _ in range(R):
        brng = np.random.default_rng(int(rng.integers(2 ** 63)))
        res = {}
        for D in c["select_from"] + c["always_confirm"]:
            mu = delta_one if D == 6 else 0.0
            T = sum((synth.normal_rows("E3_cribado", "b", D, rv, 48, mu, sigma, rng) for rv in c["rivals"]), [])
            Ct = sum((synth.normal_rows("E3_cribado", "a_own", D, rv, 48, 0.0, sigma, rng) for rv in c["rivals"]), [])
            res[D] = A.contrast(T, Ct, "stock_margin", cfg, brng, B, None)
        sel_eff += res[6]["delta"] > 0 and res[6]["p_greater"] < c["alpha_select_one_sided"]
        null_res = {D: res[D] for D in (4, 18, 12)}
        null_res[6] = A.contrast(*[sum((synth.normal_rows("E3_cribado", arm, 6, rv, 48, 0.0, sigma, rng)
                                        for rv in c["rivals"]), []) for arm in ("b", "a_own")],
                                 "stock_margin", cfg, brng, B, None)
        any_null += len(A.select_D(null_res, c)) > len(c["always_confirm"])
    return sel_eff / R, any_null / R


def sim_tost(cfg, R, B, seed, delta, sigma=3.0, n_arm=1200):
    v = cfg["E3_confirmacion"]["verdict"]
    rng = np.random.default_rng(seed)
    ok = 0
    for _ in range(R):
        brng = np.random.default_rng(int(rng.integers(2 ** 63)))
        T = sum((synth.normal_rows("E3_confirmacion", "b", 12, rv, n_arm // 2, delta, sigma, rng)
                 for rv in cfg["E3_confirmacion"]["rivals"]), [])
        Ct = sum((synth.normal_rows("E3_confirmacion", "a_own", 12, rv, n_arm // 2, 0.0, sigma, rng)
                  for rv in cfg["E3_confirmacion"]["rivals"]), [])
        ci = A.contrast(T, Ct, "stock_margin", cfg, brng, B, None)["ci"]
        ok += -v["equivalence_margin"] < ci[0] and ci[1] < v["equivalence_margin"]
    return ok / R


def sim_two_stage(cfg, R, seed, eff_by_D, sigma=2.0, n_screen=96, n_conf=1000):
    """Lógica de dos fases de analysis.py (select_D + p_effective + confirm_family) con p analíticas, como R5."""
    rng = np.random.default_rng(seed)
    c, cc = cfg["E3_cribado"], cfg["E3_confirmacion"]
    se_s, se_c = sigma * math.sqrt(2 / n_screen), sigma * math.sqrt(2 / n_conf)
    Ds = [4, 6, 12, 18]
    rej_1a = {D: 0 for D in Ds}
    fwer = 0
    for _ in range(R):
        zs = rng.normal([eff_by_D[D] / se_s for D in Ds], 1.0)
        res = {D: dict(delta=float(z), p_greater=float(1 - stats.norm.cdf(z))) for D, z in zip(Ds, zs)}
        conf = A.select_D(res, c)
        names, pe, true_null = [], [], []
        for D in Ds:
            z1a, z1, z2 = rng.normal(eff_by_D[D] / se_c, 1.0), rng.normal(), rng.normal()
            if D not in conf:
                continue
            for nm, z, null in (("HP-1a", z1a, eff_by_D[D] == 0), ("HP-1", z1, True), ("HP-2", z2, True)):
                p2 = float(2 * (1 - stats.norm.cdf(abs(z))))
                pe.append(A.p_effective(float(z), p2, cc["hypotheses"][nm]["sided"]))
                names.append((nm, D))
                true_null.append(null)
        rej = A.confirm_family(pe, cc["holm_alpha"])["reject"]
        for (nm, D), r in zip(names, rej):
            if nm == "HP-1a" and r:
                rej_1a[D] += 1
        fwer += any(r and t for r, t in zip(rej, true_null))
    return {str(D): v / R for D, v in rej_1a.items()}, fwer / R


def run_all(R_scale=1.0, B=1000, seed=20261122):
    cfg = A.load_config()
    out, t0 = {}, time.time()
    Rn = lambda r: max(50, int(r * R_scale))  # noqa: E731
    R = Rn(2000)
    out["A1_FWER_nulo_n48"] = (1 - sim_A1(cfg, 48, {}, R, B, seed + 1), R)
    out["A1_kill_falso_1celda_n48"] = (sim_A1(cfg, 48, {("b_exact_persist", 4): 0.5}, R, B, seed + 2), R)
    out["A1_kill_falso_3celdas_n48"] = (sim_A1(cfg, 48, {("b_exact_persist", 4): 0.5, ("b_exact_persist", 6): 0.5,
                                                         ("b_exact_imit", 12): 0.5}, R, B, seed + 3), R)
    R2 = Rn(1000)
    out["A1_kill_falso_1celda_n200"] = (sim_A1(cfg, 200, {("b_exact_imit", 12): 0.5}, R2, B, seed + 4), R2)
    R3 = Rn(4000)
    out["A0_fisher_n48_p0.25_d0.20"] = (sim_fisher(48, 0.25, 0.45, 0.10, R3, seed + 5), R3)
    out["A0_fisher_n48_p0.0_d0.15"] = (sim_fisher(48, 0.0, 0.15, 0.10, R3, seed + 6), R3)
    R4 = Rn(1500)
    pe, pn = sim_screen(cfg, R4, B, seed + 7)
    out["cribado_P_sel_delta0.5"], out["cribado_P_alguna_nulo"] = (pe, R4), (pn, R4)
    R5 = Rn(400)
    out["conf_sin_efecto_sigma3_delta0"] = (sim_tost(cfg, R5, B, seed + 8, 0.0), R5)
    out["conf_sin_efecto_sigma3_delta0.25"] = (sim_tost(cfg, R5, B, seed + 9, 0.25), R5)
    R6 = Rn(40000)
    rj, fw = sim_two_stage(cfg, R6, seed + 10, {4: 0, 6: 0, 12: 0, 18: 0})
    out["dos_fases_FWER_nulo"] = (fw, R6)
    rj, fw = sim_two_stage(cfg, R6, seed + 11, {4: 0, 6: 0.5, 12: 0, 18: 0})
    out["dos_fases_HP1a_D6_efecto_D6"], out["dos_fases_FWER_efecto_D6"] = (rj["6"], R6), (fw, R6)
    table = {}
    for k, (v, r) in out.items():
        sd = mc_sd(TARGETS[k], r)
        table[k] = dict(obtenido=round(v, 4), objetivo_R5=TARGETS[k], replicas=r, sd_mc=round(sd, 4),
                        z=round((v - TARGETS[k]) / sd, 2))
    return dict(table=table, B=B, seed=seed, seconds=round(time.time() - t0, 1))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--R-scale", type=float, default=1.0)
    ap.add_argument("--B", type=int, default=1000)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    res = run_all(a.R_scale, a.B)
    txt = json.dumps(res, indent=1, ensure_ascii=False)
    print(txt)
    if a.out:
        with open(a.out, "w", encoding="utf-8") as fh:
            fh.write(txt)


if __name__ == "__main__":
    main()
