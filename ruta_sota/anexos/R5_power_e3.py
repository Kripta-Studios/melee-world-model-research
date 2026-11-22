"""R5 (ruta_sota): potencia del borrador de preregistro E3. Aritmética sintética; ningún dato de juego.

No modifica evidence/A8/checks/power.py: lo complementa con lo que E3 necesita y power.py no cubre
(Fisher exacto en el cribado, tasas base distintas de 0,5, margen de stocks continuo, correlación dentro de
bloques, Holm, equivalencia TOST y el procedimiento en dos fases).

Uso:  python -I R5_power_e3.py OUT.json      (escribe OUT.json y un resumen por stdout; segundos en CPU)
Modelo de margen de stocks: normal con sd por partida sigma (desconocida; rejilla). Modelo de victoria: binomial.
Correlación: rho_b entre las dos partidas de un bloque pair_id (cambio de puerto) -> efecto de diseño 1 + rho_b;
rho_x entre brazos en la misma partida programada (misma semilla de juego en la granja) -> factor (1 - rho_x).
"""
import json
import math
import platform
import sys

import numpy as np
import scipy
from scipy import stats

Z = stats.norm.ppf
PHI = stats.norm.cdf
POWER = 0.80
ZB = Z(POWER)
out = {"meta": {"python": sys.version, "numpy": np.__version__, "scipy": scipy.__version__,
                "platform": platform.platform(), "power_target": POWER,
                "nota": "sintético; ninguna cifra procede de partidas"}}


# ---------------------------------------------------------------- A. verificación de afirmaciones previas
def fisher_two(x1, n1, x0, n0):
    return float(stats.fisher_exact([[x1, n1 - x1], [x0, n0 - x0]])[1])


def fisher_greater(x1, n1, x0, n0):
    return float(stats.fisher_exact([[x1, n1 - x1], [x0, n0 - x0]], alternative="greater")[1])


A = {}
A["fisher_8_de_48_frente_0_de_48"] = {"bilateral": fisher_two(8, 48, 0, 48), "unilateral": fisher_greater(8, 48, 0, 48)}
for lvl in (0.05, 0.01):
    A[f"min_x_de_48_frente_0_de_48_bilateral_p<{lvl}"] = next(x for x in range(49) if fisher_two(x, 48, 0, 48) < lvl)
    A[f"min_x_de_48_frente_0_de_48_unilateral_p<{lvl}"] = next(x for x in range(49) if fisher_greater(x, 48, 0, 48) < lvl)
# Bonferroni sobre un cribado de 5 D x 2 rivales x 4 brazos b/a' (40 contrastes): umbral 0,05/40
A["min_x_de_48_frente_0_de_48_bilateral_p<0.05/40"] = next(x for x in range(49) if fisher_two(x, 48, 0, 48) < 0.05 / 40)

# Compatibilidad de una réplica de 48 partidas con una cifra publicada de 48 (Fisher bilateral, p >= 0,05)
compat = {}
for ref in (0, 11, 20, 42, 48):
    ok = [x for x in range(49) if fisher_two(x, 48, ref, 48) >= 0.05]
    compat[f"{ref}/48"] = [min(ok), max(ok)]
A["rango_compatible_replica_48_partidas_fisher_0.05"] = compat


def tost_prob(n, margin, sd_diff_unit, delta=0.0, alpha_side=0.025, deff=1.0):
    """P(IC al 1-2*alpha_side del efecto contenido en (-margin, margin)). sd_diff_unit = sd de una diferencia por
    partida si n=1 en cada brazo, es decir SE = sd_diff_unit * sqrt(deff / n)."""
    se = sd_diff_unit * math.sqrt(deff / n)
    h = Z(1 - alpha_side) * se
    if h >= margin:
        return 0.0
    lo, hi = -margin + h, margin - h  # región de aceptación de delta_hat
    return float(PHI((hi - delta) / se) - PHI((lo - delta) / se))


def tost_n(margin, sd_diff_unit, target=0.80, delta=0.0, deff=1.0):
    n = 2
    while tost_prob(n, margin, sd_diff_unit, delta, deff=deff) < target:
        n += 1
    return n


SD_WIN = math.sqrt(2 * 0.25)  # p = 0,5 en ambos brazos
A["D5_tost_victoria_margen_10pp_p0.5"] = {
    "P_sin_efecto_n400_delta0": tost_prob(400, 0.10, SD_WIN),
    "n_por_brazo_80pct_delta0": tost_n(0.10, SD_WIN),
    "P_sin_efecto_n1000_delta0": tost_prob(1000, 0.10, SD_WIN),
}
out["A_verificaciones"] = A

# ---------------------------------------------------------------- B. cribado
B = {}


def fisher_power_greater(n, p0, p1, alpha):
    """Potencia exacta del Fisher unilateral (b > a') con n partidas por brazo."""
    x = np.arange(n + 1)
    # matriz de p-valores unilaterales: P[x1, x0] = P(X1 >= x1 | margen total), hipergeométrica
    P = np.empty((n + 1, n + 1))
    for x0 in range(n + 1):
        tot = x + x0
        P[:, x0] = stats.hypergeom.sf(x - 1, 2 * n, tot, n)
    f1 = stats.binom.pmf(x, n, p1)
    f0 = stats.binom.pmf(x, n, p0)
    return float((f1[:, None] * f0[None, :] * (P < alpha)).sum())


grid = {}
for n in (48, 96):
    for alpha in (0.10, 0.05, 0.05 / 8):
        for p0 in (0.0, 0.02, 0.05, 0.10, 0.25, 0.50):
            for d in (0.10, 0.15, 0.20, 0.30, 0.40):
                p1 = p0 + d
                if p1 > 1:
                    continue
                grid[f"n={n}_alpha1={alpha:.5f}_p0={p0}_delta={d}"] = round(fisher_power_greater(n, p0, p1, alpha), 3)
B["potencia_fisher_unilateral_victoria"] = grid

# margen de stocks en el cribado: 96 partidas por brazo y D (48 x 2 rivales Phillip)
mde = {}
for n in (48, 96):
    for a1 in (0.10, 0.05):
        for s in (1.5, 2.0, 2.5, 3.0):
            for rb in (0.0, 0.1, 0.3):
                se = s * math.sqrt(2 * (1 + rb) / n)
                mde[f"n={n}_alpha1={a1}_sigma={s}_rho_b={rb}"] = round((Z(1 - a1) + ZB) * se, 3)
B["mde_margen_stocks_unilateral_80pct"] = mde
sel = {}
for s in (1.5, 2.0, 2.5, 3.0):
    se = s * math.sqrt(2 / 96)
    for d in (0.25, 0.5, 0.75, 1.0):
        sel[f"sigma={s}_delta_m={d}"] = round(float(PHI(d / se - Z(0.90))), 3)
B["P_seleccion_una_D_alpha1_0.10_n96"] = sel
B["P_alguna_D_seleccionada_bajo_nulo_global_3_candidatas_alpha1_0.10"] = round(1 - 0.9 ** 3, 4)
out["B_cribado"] = B

# ---------------------------------------------------------------- C. confirmación
C = {}
nm = {}
for d in (0.25, 0.5, 0.75, 1.0):
    for s in (1.5, 2.0, 2.5, 3.0):
        for a in (0.05, 0.05 / 6):
            for deff in (1.0, 1.1, 1.3):
                nm[f"delta_m={d}_sigma={s}_alpha2={a:.5f}_deff={deff}"] = math.ceil(
                    2 * (Z(1 - a / 2) + ZB) ** 2 * s ** 2 * deff / d ** 2)
C["n_por_brazo_margen_stocks"] = nm


def n_two_prop(p0, p1, a2):
    pb = (p0 + p1) / 2
    num = Z(1 - a2 / 2) * math.sqrt(2 * pb * (1 - pb)) + ZB * math.sqrt(p0 * (1 - p0) + p1 * (1 - p1))
    return math.ceil(num ** 2 / (p1 - p0) ** 2)


nw = {}
for p0 in (0.0, 0.05, 0.10, 0.25, 0.45):
    for a in (0.05, 0.05 / 6):
        nw[f"p0={p0}_delta=0.10_alpha2={a:.5f}"] = n_two_prop(p0, p0 + 0.10, a)
C["n_por_brazo_victoria_10pp"] = nw

# n fijo = 1000 por brazo (5 bloques x 200, D-7 del preregistro E1)
fix = {}
N = 1000
for s in (1.5, 2.0, 2.5, 3.0):
    for rb in (0.0, 0.1, 0.3):
        se = s * math.sqrt(2 * (1 + rb) / N)
        for a in (0.05, 0.05 / 6):
            fix[f"MDE_margen_sigma={s}_rho_b={rb}_alpha2={a:.5f}"] = round((Z(1 - a / 2) + ZB) * se, 3)
        fix[f"potencia_delta_m=0.5_sigma={s}_rho_b={rb}_alpha2=0.05/6"] = round(
            float(PHI(0.5 / se - Z(1 - 0.05 / 12))), 3)
        fix[f"P_sin_efecto_margen_0.5_delta0_sigma={s}_rho_b={rb}"] = round(
            tost_prob(N, 0.5, s * math.sqrt(2), deff=1 + rb), 3)
        fix[f"P_sin_efecto_margen_0.5_delta0.25_sigma={s}_rho_b={rb}"] = round(
            tost_prob(N, 0.5, s * math.sqrt(2), delta=0.25, deff=1 + rb), 3)
for p in (0.10, 0.25, 0.50):
    sdw = math.sqrt(2 * p * (1 - p))
    fix[f"MDE_victoria_p={p}_alpha2=0.05"] = round((Z(0.975) + ZB) * sdw / math.sqrt(N), 4)
    fix[f"MDE_victoria_p={p}_alpha2=0.05/6"] = round((Z(1 - 0.05 / 12) + ZB) * sdw / math.sqrt(N), 4)
    fix[f"P_sin_efecto_victoria_10pp_delta0_p={p}"] = round(tost_prob(N, 0.10, sdw), 3)
C["n_fijo_1000_por_brazo"] = fix
# variante equilibrada por escenario: bloques de 240 (120 por rival = 10 pares x 6 escenarios) -> 1200 por brazo
fix12 = {}
N12 = 1200
for s in (2.0, 2.5, 3.0):
    for rb in (0.0, 0.3):
        se = s * math.sqrt(2 * (1 + rb) / N12)
        fix12[f"MDE_margen_sigma={s}_rho_b={rb}_alpha2=0.05/6"] = round((Z(1 - 0.05 / 12) + ZB) * se, 3)
        fix12[f"P_sin_efecto_margen_0.5_delta0_sigma={s}_rho_b={rb}"] = round(tost_prob(N12, 0.5, s * math.sqrt(2), deff=1 + rb), 3)
        fix12[f"P_sin_efecto_margen_0.5_delta0.25_sigma={s}_rho_b={rb}"] = round(
            tost_prob(N12, 0.5, s * math.sqrt(2), delta=0.25, deff=1 + rb), 3)
for p in (0.25, 0.50):
    sdw = math.sqrt(2 * p * (1 - p))
    fix12[f"MDE_victoria_p={p}_alpha2=0.05/6"] = round((Z(1 - 0.05 / 12) + ZB) * sdw / math.sqrt(N12), 4)
    fix12[f"P_sin_efecto_victoria_10pp_delta0_p={p}"] = round(tost_prob(N12, 0.10, sdw), 3)
C["n_fijo_1200_por_brazo"] = fix12
C["tost_n_80pct_margen_0.5_delta0"] = {f"sigma={s}": tost_n(0.5, s * math.sqrt(2)) for s in (1.5, 2.0, 2.5, 3.0)}

# HP-2 (EST-R): 5 semillas x 200 partidas por brazo, varianza entre semillas en ambos brazos
hp2 = {}


def mde_seeds_t(S, sigma_s, sigma_g, G, a2, power=POWER):
    """MDE de un t de Welch/agrupado sobre medias por semilla (df = 2S - 2), potencia con t no central."""
    v = sigma_s ** 2 + sigma_g ** 2 / G
    se = math.sqrt(2 * v / S)
    df = 2 * S - 2
    tc = stats.t.ppf(1 - a2 / 2, df)
    lo, hi = 0.0, 20 * se
    for _ in range(80):
        mid = (lo + hi) / 2
        pw = 1 - stats.nct.cdf(tc, df, mid / se) + stats.nct.cdf(-tc, df, mid / se)
        lo, hi = (mid, hi) if pw < power else (lo, mid)
    return hi


for S in (5, 10):
    for ss in (0.03, 0.05, 0.08):
        for a in (0.05, 0.05 / 6):
            hp2[f"victoria_S={S}_sigma_s={ss}_G=200_alpha2={a:.5f}_t"] = round(100 * mde_seeds_t(S, ss, 0.5, 200, a), 1)
    for ss in (0.1, 0.2, 0.3):
        for a in (0.05, 0.05 / 6):
            hp2[f"margen_S={S}_sigma_s={ss}_sigma=2.0_G=200_alpha2={a:.5f}_t"] = round(mde_seeds_t(S, ss, 2.0, 200, a), 3)
# Comprobación de coherencia con power.py (z, sin t): S=5, sigma_s=0,05, G=200 -> 10,9 pp
hp2["control_power_py_z_S=5_sigma_s=0.05_G=200_pp"] = round(100 * (Z(0.975) + ZB) * math.sqrt(2 * (0.05 ** 2 + 0.25 / 200) / 5), 1)
C["HP2_EST_R_mde"] = hp2

# HP-1 si se infiriera a nivel de semilla (sensibilidad): b con 5 semillas, a' sin varianza de semilla
hp1s = {}
for ss in (0.1, 0.2, 0.3):
    v = (ss ** 2 + 2 * 4.0 / 200) / 5  # var de la media de 5 diferencias por bloque (sigma = 2)
    se = math.sqrt(v)
    df = 4
    for a in (0.05, 0.05 / 6):
        tc = stats.t.ppf(1 - a / 2, df)
        lo, hi = 0.0, 20 * se
        for _ in range(80):
            mid = (lo + hi) / 2
            pw = 1 - stats.nct.cdf(tc, df, mid / se) + stats.nct.cdf(-tc, df, mid / se)
            lo, hi = (mid, hi) if pw < POWER else (lo, mid)
        hp1s[f"margen_sigma_s={ss}_alpha2={a:.5f}_t_df4"] = round(hi, 3)
C["HP1_sensibilidad_inferencia_por_semilla_mde"] = hp1s

# ganancia por emparejamiento entre brazos en la misma partida programada (granja con semilla fija)
C["factor_n_por_emparejamiento_rho_x"] = {f"rho_x={r}": round(1 - r, 2) for r in (0.0, 0.1, 0.3)}
out["C_confirmacion"] = C

# ---------------------------------------------------------------- D. Monte Carlo del procedimiento en dos fases
rng = np.random.default_rng(20261122)
R = 200_000
sigma = 2.0
se_s = sigma * math.sqrt(2 / 96)
se_c = sigma * math.sqrt(2 / 1000)


def two_stage(delta_by_D, other_true=(0.0, 0.0)):
    """D candidatas: 4, 6, 12, 18. D=12 se confirma siempre; de {4, 6, 18} pasa como mucho una, la de menor p
    unilateral < 0,10 en el cribado. Por D confirmada, familia {HP-1a, HP-1, HP-2}; Holm al 0,05 sobre todas.
    HP-1 y HP-2 se simulan con efecto other_true (independientes, aproximación). Devuelve P(rechazo HP-1a) por D
    y la FWER (rechazo de alguna hipótesis verdaderamente nula)."""
    Ds = [4, 6, 12, 18]
    eff = np.array([delta_by_D[D] for D in Ds])
    zs = rng.normal(eff / se_s, 1.0, size=(R, 4))
    ps = 1 - PHI(zs)
    cand = [0, 1, 3]
    pc = ps[:, cand]
    best = np.argmin(pc, axis=1)
    has = pc[np.arange(R), best] < 0.10
    sel_idx = np.where(has, np.array(cand)[best], -1)
    # confirmación con datos nuevos: z bilateral de cada hipótesis
    zc = rng.normal(eff / se_c, 1.0, size=(R, 4))
    p1a = 2 * (1 - PHI(np.abs(zc))) * (zc > 0) + (zc <= 0)  # solo cuenta una mejora (bilateral, signo positivo)
    o1 = rng.normal(other_true[0] / se_c, 1.0, size=(R, 4))
    o2 = rng.normal(other_true[1] / se_c, 1.0, size=(R, 4))
    p1 = 2 * (1 - PHI(np.abs(o1)))
    p2 = 2 * (1 - PHI(np.abs(o2)))
    # Holm vectorizado: hasta 6 hipótesis (D=12 y la seleccionada)
    conf = np.zeros((R, 4), bool)
    conf[:, 2] = True
    rows = np.where(sel_idx >= 0)[0]
    conf[rows, sel_idx[rows]] = True
    P = np.full((R, 4, 3), np.inf)
    P[:, :, 0] = np.where(conf, p1a, np.inf)
    P[:, :, 1] = np.where(conf, p1, np.inf)
    P[:, :, 2] = np.where(conf, p2, np.inf)
    flat = P.reshape(R, 12)
    m = np.isfinite(flat).sum(1)
    order = np.argsort(flat, axis=1)
    sp = np.take_along_axis(flat, order, axis=1)
    k = np.arange(12)
    thr = 0.05 / np.maximum(m[:, None] - k[None, :], 1)
    ok = (sp <= thr) & np.isfinite(sp)
    stop = np.cumprod(ok, axis=1).astype(bool)  # Holm: se rechaza mientras todos los anteriores se rechacen
    rej_sorted = stop
    rej = np.zeros_like(rej_sorted)
    np.put_along_axis(rej, order, rej_sorted, axis=1)
    rej = rej.reshape(R, 4, 3)
    true_null = np.zeros((4, 3), bool)
    true_null[:, 0] = eff == 0
    true_null[:, 1] = other_true[0] == 0
    true_null[:, 2] = other_true[1] == 0
    fw = (rej & true_null[None]).reshape(R, 12).any(1)
    return {"P_rechazo_HP1a_por_D": {str(D): round(float(rej[:, i, 0].mean()), 4) for i, D in enumerate(Ds)},
            "P_D_confirmada": {str(D): round(float(conf[:, i].mean()), 4) for i, D in enumerate(Ds)},
            "FWER": round(float(fw.mean()), 4)}


D_ = {}
D_["nulo_global"] = two_stage({4: 0, 6: 0, 12: 0, 18: 0})
D_["efecto_0.5_solo_en_D6"] = two_stage({4: 0, 6: 0.5, 12: 0, 18: 0})
D_["efecto_0.5_solo_en_D12"] = two_stage({4: 0, 6: 0, 12: 0.5, 18: 0})
D_["efecto_0.5_en_D4_D6_0.3_en_D12_0_en_D18"] = two_stage({4: 0.5, 6: 0.5, 12: 0.3, 18: 0})
D_["supuestos"] = {"sigma_margen": sigma, "n_cribado_por_brazo_y_D": 96, "n_confirmacion_por_brazo": 1000,
                   "replicas": R, "rho_b": 0, "rho_x": 0, "semilla_rng": 20261122,
                   "nota": "HP-1 y HP-2 se simulan nulas e independientes de HP-1a; aproximación normal"}
out["D_monte_carlo_dos_fases"] = D_

# ---------------------------------------------------------------- E. recuento de partidas del diseño
E = {}
scr_arms = ["a", "a_prima", "b_directo_K4", "b_directo_K1", "b_exacto", "b_oraculo_aprendido"]
E["cribado_brazos_con_D"] = len(scr_arms) * 5 * 2 * 48  # 5 D x 2 rivales x 48
E["cribado_d_D0"] = 2 * 48
E["arnes_reproduccion_E32_publica"] = 4 * 48  # Arena/YOSHI vs anti-Yoshi Fox: D=0, 1, 10 y own=1 a D=1
E["arnes_identidad_oraculo_exacto"] = 2 * 48
E["cribado_total"] = sum(E.values())
conf_per_D = {"a_prima": 1000, "a": 1000, "b_directo": 1000, "c": 1000, "b_exacto": 1000, "d": 200}
E["confirmacion_por_D"] = conf_per_D
E["confirmacion_total_2_D"] = 2 * sum(conf_per_D.values())
conf12 = {"a_prima": 1200, "a": 1200, "b_directo": 1200, "c": 1200, "b_exacto": 1200, "d": 240}
E["confirmacion_por_D_bloques_240"] = conf12
E["confirmacion_total_2_D_bloques_240"] = 2 * sum(conf12.values())
E["dolphin_RT_slow_por_D_confirmada"] = 2 * 200
out["E_recuento_partidas"] = E

json.dump(out, open(sys.argv[1], "w", encoding="utf-8"), indent=1, ensure_ascii=False)

# resumen legible
print("== A. verificaciones ==")
for k, v in A.items():
    print(k, v)
print("== B. cribado (selección) ==")
for k in ("n=48_alpha1=0.10000_p0=0.0_delta=0.15", "n=48_alpha1=0.10000_p0=0.25_delta=0.2",
          "n=48_alpha1=0.10000_p0=0.5_delta=0.2", "n=96_alpha1=0.10000_p0=0.25_delta=0.2",
          "n=48_alpha1=0.00625_p0=0.0_delta=0.2"):
    print(k, grid[k])
for k in ("n=96_alpha1=0.1_sigma=2.0_rho_b=0.0", "n=96_alpha1=0.1_sigma=2.0_rho_b=0.3", "n=48_alpha1=0.1_sigma=2.0_rho_b=0.0"):
    print("MDE margen", k, mde[k])
print("P selección", sel)
print("== C. confirmación ==")
for k in ("delta_m=0.5_sigma=2.0_alpha2=0.05000_deff=1.0", "delta_m=0.5_sigma=2.0_alpha2=0.00833_deff=1.0",
          "delta_m=0.5_sigma=2.5_alpha2=0.00833_deff=1.3", "delta_m=0.5_sigma=3.0_alpha2=0.00833_deff=1.3"):
    print("n margen", k, nm[k])
print("n victoria", nw)
print("n fijo 1000", {k: v for k, v in fix.items() if "sigma=2.0" in k or "victoria" in k})
print("TOST n margen 0,5", C["tost_n_80pct_margen_0.5_delta0"])
print("HP-2", hp2)
print("HP-1 por semilla", hp1s)
print("== D. dos fases ==")
for k, v in D_.items():
    print(k, v)
print("== E. partidas ==", E)
