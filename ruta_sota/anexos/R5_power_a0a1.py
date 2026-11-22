"""R5, segunda pasada (ruta_sota): potencia de las etapas A0 y A1 (RES-1) y comprobación de C-12. Sintético; sin datos.

Uso:  python -I R5_power_a0a1.py OUT.json     (segundos en CPU; no modifica R5_power_e3.py ni su salida)
Margen de stocks: normal con sd por partida sigma; victoria: binomial con Fisher exacto unilateral.
"""
import json
import math
import sys

import numpy as np
import scipy
from scipy import stats

Z, PHI, ZB = stats.norm.ppf, stats.norm.cdf, stats.norm.ppf(0.80)
out = {"meta": {"python": sys.version, "numpy": np.__version__, "scipy": scipy.__version__,
                "nota": "sintético; ninguna cifra procede de partidas"}}


def fisher_power_greater(n, p0, p1, alpha):
    x = np.arange(n + 1)
    P = np.empty((n + 1, n + 1))
    for x0 in range(n + 1):
        P[:, x0] = stats.hypergeom.sf(x - 1, 2 * n, x + x0, n)
    f1, f0 = stats.binom.pmf(x, n, p1), stats.binom.pmf(x, n, p0)
    return float((f1[:, None] * f0[None, :] * (P < alpha)).sum())


def fisher_power_two(n, p0, p1, alpha):
    x = np.arange(n + 1)
    P = np.empty((n + 1, n + 1))
    for x0 in range(n + 1):
        for x1 in range(n + 1):
            P[x1, x0] = stats.fisher_exact([[x1, n - x1], [x0, n - x0]])[1]
    f1, f0 = stats.binom.pmf(x, n, p1), stats.binom.pmf(x, n, p0)
    return float((f1[:, None] * f0[None, :] * (P < alpha)).sum())


# 1. Criterio de A0: con una tasa base intermedia (own=1 >= 24/48), 48 partidas por celda no bastan
a0 = {}
for n in (48, 96, 200):
    for p0 in (0.0, 0.25, 0.5):
        for d in (0.15, 0.20):
            for a in (0.10, 0.05 / 3):
                a0[f"n={n}_p0={p0}_delta={d}_alpha1={a:.4f}"] = round(fisher_power_greater(n, p0, p0 + d, a), 3)
for n in (48, 200):
    for s in (2.0, 3.0):
        a0[f"MDE_margen_n={n}_por_celda_macro2_alpha1=0.10_sigma={s}"] = round((Z(0.90) + ZB) * s * math.sqrt(2 / (2 * n)), 3)
out["A0_criterio_200_por_celda"] = a0

# 2. C-12 (R10): potencia con unos 60 contrastes y tasa real del 15 % frente a 0
c12 = {"fisher_bilateral_n48_p0=0_p1=0.15_alpha=0.05/60": round(fisher_power_two(48, 0.0, 0.15, 0.05 / 60), 3),
       "fisher_unilateral_n48_p0=0_p1=0.15_alpha=0.05/60": round(fisher_power_greater(48, 0.0, 0.15, 0.05 / 60), 3),
       "fisher_unilateral_n48_p0=0_p1=0.15_alpha=0.10": round(fisher_power_greater(48, 0.0, 0.15, 0.10), 3),
       "contrastes_de_seleccion_en_el_cribado_de_05": 3,
       "nota": "en 05 el cribado solo selecciona entre D en {4,6,18}; D=12 se confirma siempre; el resto es descriptivo"}
out["C12"] = c12

# 3. Kill criterion de A1: Holm sobre 2 brazos (persist, imitación) x 3 D (4, 6, 12), margen macro sobre 2 rivales Phillip
a1 = {}
m = 6
for n_cell in (48, 200):
    n = 2 * n_cell  # partidas por brazo y D (plat + fox_d18_ditto_v4)
    for s in (2.0, 3.0):
        se = s * math.sqrt(2 / n)
        a1[f"MDE_margen_holm_peor_alpha=0.05/{m}_n_celda={n_cell}_sigma={s}"] = round((Z(1 - 0.05 / m) + ZB) * se, 3)
        for d in (0.5, 1.0):
            pw_worst = float(PHI(d / se - Z(1 - 0.05 / m)))
            a1[f"P_rechazo_una_celda_delta={d}_n_celda={n_cell}_sigma={s}_alpha=0.05/{m}"] = round(pw_worst, 3)
    for p0 in (0.0, 0.25, 0.5):
        a1[f"fisher_unilateral_victoria_n={n}_p0={p0}_delta=0.20_alpha=0.05/{m}"] = round(
            fisher_power_greater(n, p0, p0 + 0.2, 0.05 / m), 3)

# Monte Carlo: probabilidad de un falso «kill» si hay efecto de 0,5 stocks solo en un brazo y una D; FWER bajo nulo
rng = np.random.default_rng(20261122)
R = 200_000


def holm_any(eff, se):
    zs = rng.normal(np.asarray(eff) / se, 1.0, size=(R, len(eff)))
    p = 1 - PHI(zs)
    ps = np.sort(p, axis=1)
    thr = 0.05 / (len(eff) - np.arange(len(eff)))
    ok = np.cumprod(ps <= thr, axis=1).astype(bool)
    return float(ok[:, 0].mean())


for n_cell in (48, 200):
    se = 2.0 * math.sqrt(2 / (2 * n_cell))
    a1[f"MC_FWER_nulo_n_celda={n_cell}"] = round(holm_any([0] * 6, se), 4)
    a1[f"MC_P_kill_falso_efecto_0.5_en_una_celda_n_celda={n_cell}"] = round(1 - holm_any([0.5] + [0] * 5, se), 4)
    a1[f"MC_P_kill_falso_efecto_0.5_en_tres_celdas_n_celda={n_cell}"] = round(1 - holm_any([0.5] * 3 + [0] * 3, se), 4)
out["A1_kill_criterion"] = a1
out["A1_supuestos"] = {"sigma_margen": [2.0, 3.0], "rho_b": 0, "m_holm": m, "replicas": R, "semilla": 20261122}

# 4. Recuento de partidas
cnt = {}
cnt["A0"] = 7 * 2 * 3 * 48  # D en {0,1,2,4,6,12,18} x {tal cual, own=1} x 3 rivales
for n_cell in (48, 200):
    a1_main = 3 * 3 * 3 * n_cell  # {a', persist, imitación} x 3 D x 3 rivales
    cola = 2 * 3 * 48  # b-exacto-Phillip-cola (prueba del arnés) x 2 rivales Phillip x 3 D, siempre 48
    cnt[f"A1_n_celda={n_cell}"] = a1_main + cola
    cnt[f"E3_cribado_n_celda={n_cell}"] = (2880 + 96) * n_cell // 48 + 288
out["recuento_partidas"] = cnt

json.dump(out, open(sys.argv[1], "w", encoding="utf-8"), indent=1, ensure_ascii=False)
for k, v in out.items():
    print(k, v)
