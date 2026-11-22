"""R7: comprobaciones de segundos en CPU para el evaluador focal y el presupuesto de la ruta.

Solo lee ficheros de evidence/ que contienen train/val (nunca test ni la reserva independiente):
  evidence/E1/reduced_predictability/cal_checkpoint_exploratory/{result.json,metrics_per_game.csv,paired_deltas.csv}
  evidence/E1/reduced_predictability/{VALIDATION_COST_PROJECTION.json,CALIBRATION_RESULTS_LOCAL.json}
  evidence/E1/calibration/RUNPOD_4090_CAL_SUMMARY.json
  evidence/E1/compute_log.jsonl   (solo filas de entrenamiento; no contiene partidas)
  evidence/E1/predictability_reliability/per_game_reliability.csv   (split=val, se comprueba fila a fila)

Uso:  py -3 -X utf8 ruta_sota/anexos/R7_checks.py > ruta_sota/anexos/R7_checks_output.txt
No usa GPU, no entrena, no escribe fuera de la salida estándar.
"""
from __future__ import annotations

import csv
import json
import math
import pathlib
from collections import defaultdict

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
E1 = ROOT / "evidence" / "E1"
RP = E1 / "reduced_predictability"
CAL = RP / "cal_checkpoint_exploratory"


def load(p):
    return json.loads(pathlib.Path(p).read_text(encoding="utf-8"))


def hdr(t):
    print()
    print("=" * 100)
    print(t)
    print("=" * 100)


# ----------------------------------------------------------------------------------------------- 1. EST
hdr("1. Recalculo de las estimaciones EST de RUTA_SOTA_TRABAJO.md")
res = load(CAL / "result.json")
proj = load(RP / "VALIDATION_COST_PROJECTION.json")
pod = load(E1 / "calibration" / "RUNPOD_4090_CAL_SUMMARY.json")
loc = load(RP / "CALIBRATION_RESULTS_LOCAL.json")
clog = {json.loads(l)["run"]: json.loads(l) for l in (E1 / "compute_log.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}

G_VAL, G_PROBE, M = 333, len(res["games"]), res["anchors_per_game"]
assert res["evaluation_split"] == "val" and res["contains_test"] is False
tot, pq = res["total_seconds"], res["present_q"]["seconds"]
tim = {(t["run"], t.get("variant", "core")): t["seconds"] for t in res["timing"]}
core = sum(s for (r, var), s in tim.items() if var == "core")
pq_runs = sum(s for (r, var), s in tim.items() if var != "core")
overhead = tot - core - pq
print(f"result.json: total={tot:.3f}s  core(6 ckpt)={core:.3f}s  present_q(bloque)={pq:.3f}s  "
      f"present_q(suma 2 ckpt)={pq_runs:.3f}s  resto (carga cache, inventario, bootstrap)={overhead:.3f}s")
print(f"fraccion de present_q W0-S-AR en el total: {pq / tot:.4f}")
e57 = tot * G_VAL / G_PROBE
print(f"EST 57 min: {tot:.3f} * {G_VAL}/{G_PROBE} = {e57:.1f} s = {e57 / 60:.2f} min; x5 semillas = {5 * e57 / 3600:.3f} h")
qb = tim[("profile_4090_q_prereg_base_s0", "core")]
w1b = tim[("profile_4090_w1l_prereg_base_s0", "core")]
w0b = tim[("profile_4090_w0s_ar_prereg_base_s0", "core")]
for name, s in (("solo q base", qb), ("q base + W1-L base", qb + w1b),
                ("q base + W1-L base + W0-AR base oracle", qb + w1b + w0b)):
    x = s * G_VAL / G_PROBE
    print(f"  subconjunto {name:<40}: {s:7.3f} s/24 partidas -> {x:7.1f} s/semilla en 333 -> x5 = {5 * x / 60:6.2f} min")

# rendimiento por muestra de forward: remoto (sonda de 2 partidas) frente a local (present_q, batch 64)
w0_full_sample_steps, q_full_fwd = 734.9e6, 464.1e6
anch_full, anch_probe = proj["validation"]["full_val_anchors"], proj["validation"]["probe_anchors"]
per_anchor = (w0_full_sample_steps + q_full_fwd) / anch_full
probe_w0_base_s = 37.725
remote_rate = per_anchor * anch_probe / probe_w0_base_s
local_rate = [t["paired_model_forward_samples_per_s"] for t in res["timing"] if t.get("variant") == "present_q_mix"]
print(f"forwards W0+q por ancla con variantes por defecto (2 regimenes): {per_anchor:.1f} "
      f"(W0 {w0_full_sample_steps / anch_full:.1f}, q {q_full_fwd / anch_full:.1f})")
print(f"  derivacion: por regimen, sim 3 var x 32 pasos = 96; asim 2 var x 2 persp x 18 = 72; present_q 2 x K8 x 18 = 288 "
      f"-> 456 W0 y 288 q; x2 regimenes = 912 W0 y 576 q")
print(f"  ritmo 4090 sonda W0 base (eval_batch 256): {remote_rate:,.0f} forwards/s; "
      f"ritmo local present_q (batch 64): {local_rate[0]:,.0f} y {local_rate[1]:,.0f} forwards/s; "
      f"cociente ~{remote_rate / np.mean(local_rate):.1f}x")
print(f"proyeccion anterior de validacion (125 runs, 805.808 anclas): {proj['validation']['point_hours']:.3f} h; "
      f"W0 main {proj['validation']['main_hours']['w0s_ar']:.3f} h")

# q a 50 M de muestras
runs = {r["id"]: r for r in pod["runs"]}
STEPS50 = 50e6 / 1024
q4 = runs["profile_4090_q_prereg_base_s0"]
f_contract = q4["total_seconds"] / 2000 * STEPS50
f_split = (q4["total_seconds"] - q4["train_seconds"]) + q4["train_seconds"] / 2000 * STEPS50
print(f"\nq base 4090 a 50M muestras = {STEPS50:,.1f} pasos de 1.024")
print(f"  formula del contrato total/2000*pasos: {q4['total_seconds']:.3f}/2000*{STEPS50:,.1f} = {f_contract:.1f} s = {f_contract / 60:.2f} min;"
      f" x5 = {5 * f_contract / 3600:.3f} h")
print(f"  fijo+variable: ({q4['total_seconds']:.3f}-{q4['train_seconds']:.3f}) + {q4['train_seconds']:.3f}/2000*pasos = "
      f"{f_split:.1f} s = {f_split / 60:.2f} min; x5 = {5 * f_split / 3600:.3f} h")
lo, hi = q4["block_sps_p10_p90"]
print(f"  banda por throughput de bloque p10/p90 ({lo:,.0f}-{hi:,.0f} muestras/s): "
      f"{50e6 / hi / 60:.2f}-{50e6 / lo / 60:.2f} min de entrenamiento puro por run")
cq = clog["cal01_q_provisional_20261121-173208"]
fl = cq["process_seconds"] / 2000 * STEPS50
print(f"  q base local 5070 Ti (cal01_q_provisional): {cq['process_seconds']:.1f}/2000*pasos = {fl / 3600:.3f} h/run; x5 = {5 * fl / 3600:.2f} h")
for rate in (0.89, 0.34):
    print(f"  coste 5 semillas a {rate} USD/h (formula contrato): {5 * f_contract / 3600 * rate:.2f} USD")
# W1-L base 50 M
w1 = runs["profile_4090_w1l_prereg_base_s0"]
w1s = w1["total_seconds"] / 2000 * STEPS50
print(f"W1-L base 4090 a 50M: {w1s / 60:.1f} min/run; x5 = {5 * w1s / 3600:.3f} h; {5 * w1s / 3600 * 0.89:.2f} USD a 0,89")
# predictor directo: cociente de paso frente a q en el humo local (misma cache, batch, pasos, stride)
d, q = clog["direct_s0_20261121-150944"], clog["q_s0_20261121-145822"]
ratio = d["train_seconds"] / q["train_seconds"]
print(f"humo local (e1_smoke, batch 1024, 300 pasos, stride 25): w0s_direct train {d['train_seconds']:.1f}s, "
      f"q train {q['train_seconds']:.1f}s -> cociente {ratio:.2f}")
direct_s = q4["train_seconds"] / 2000 * STEPS50 * ratio + (q4["total_seconds"] - q4["train_seconds"])
print(f"  EST predictor directo 4090 a 50M (cociente x paso de q): {direct_s / 60:.1f} min/run; x5 = {5 * direct_s / 3600:.2f} h; "
      f"{5 * direct_s / 3600 * 0.89:.2f} USD (INFERIDO: maquina, cache y batch distintos)")

# aceleraciones 4090/portatil
sp = [r["portable_speedup"] for r in pod["runs"]]
print(f"\naceleracion 4090/portatil: min {min(sp):.2f}x max {max(sp):.2f}x; q base {runs['profile_4090_q_prereg_base_s0']['portable_speedup']:.2f}x")
print(f"precio observado: {pod['pod']['usd_per_hour']} USD/h; coste total pod {pod['pod']['final_gpu_cost_usd_interval']}")
print(f"segundos de pod hasta profile.PASS: {pod['pod']['profile_pass_elapsed_seconds']}; "
      f"suma total_seconds 6 CAL = {sum(r['total_seconds'] for r in pod['runs']):.1f}; "
      f"suma smoke = {sum(r['total_seconds'] for r in pod['smoke']):.1f}")
g = proj["gate"]
print(f"proyeccion 125 runs: {g['observed_hours_for_gate']:.3f} + {proj['training']['point_hours']:.3f} + "
      f"{proj['validation']['point_hours']:.3f} + 8 = {g['point_total_hours']:.3f} h ; prudente {g['prudent_total_hours']:.3f} h")
print(f"reproyeccion local tras recalibrar: {loc['reprojection']['projected_total_hours']:.4f} h")

# ----------------------------------------------------------------------------------------------- 2. Fisher y potencia
hdr("2. Fisher exacto 0/48 frente a k/48 y potencia de 400 partidas por brazo")


def fisher_two_sided(a, n1, b, n2):
    K, N = a + b, n1 + n2
    pr = [math.comb(n1, k) * math.comb(n2, K - k) / math.comb(N, K) for k in range(max(0, K - n2), min(K, n1) + 1)]
    pobs = math.comb(n1, a) * math.comb(n2, b) / math.comb(N, K)
    return sum(p for p in pr if p <= pobs * (1 + 1e-9))


for k in range(3, 10):
    print(f"  {k}/48 frente a 0/48: p bilateral = {fisher_two_sided(k, 48, 0, 48):.5f}")
for k in (36, 38, 40):
    print(f"  {k}/48 frente a 42/48: p bilateral = {fisher_two_sided(k, 48, 42, 48):.4f}")
n_10pp = 2 * (1.959964 + 0.841621) ** 2 * 0.25 / 0.10 ** 2
print(f"  n por brazo para 10 pp con p=0,5, alfa 0,05 bilateral, potencia 0,8: {n_10pp:.1f}")
print(f"  semiamplitud IC95 de una diferencia de proporciones con 48 por brazo y p=0,5: "
      f"{1.96 * math.sqrt(0.5 / 48):.3f}; con 400: {1.96 * math.sqrt(0.5 / 400):.3f}")

# ----------------------------------------------------------------------------------------------- 3. Muestreo de anclas
hdr("3. Muestreo de anclas por partida: tabla mecanica (per_game_reliability.csv, solo val)")
cnt = defaultdict(lambda: np.zeros(3, np.int64))       # (h, thr, sha1) -> correct, selected, denominator
den_port = {}
with open(E1 / "predictability_reliability" / "per_game_reliability.csv", encoding="utf-8") as fh:
    for r in csv.DictReader(fh):
        if r["split"] != "val":
            raise SystemExit("fila no val: se aborta")
        if r["kind"] != "threshold" or r["group"] != "all":
            continue
        k = (int(r["h"]), float(r["threshold"]), r["sha1"])
        cnt[k] += np.array([int(r["correct"]), int(r["selected"]), int(r["denominator"])])
        den_port[(int(r["h"]), r["sha1"], r["port"])] = int(r["denominator"])
games = sorted({k[2] for k in cnt})
print(f"partidas val: {len(games)}")
n_est = np.array([den_port[(4, s, "0")] + 4 for s in games])        # n ~ denominador(h=4)+4 (cota inferior)
anch = np.ceil((n_est - 47) / 4).astype(int)
print(f"frames por partida (estimados de denominador h=4 + 4): min {n_est.min()} mediana {int(np.median(n_est))} "
      f"max {n_est.max()} suma {n_est.sum():,}")
print(f"anclas contrato ceil((n-47)/4): suma {anch.sum():,} (evidencia: 805.808), min {anch.min()}, "
      f"fraccion que representan 256 anclas por partida: {256 * len(games) / anch.sum():.4f}")
print(f"partidas con menos de 256 anclas a paso 4: {(anch < 256).sum()}; con menos de 256 frames candidatos: "
      f"{(n_est - 15 - 19 < 256).sum()}")

rng = np.random.default_rng(20261122)
B = 4000


def boot_ratio(sel, den, cor, B=B):
    G = len(sel)
    idx = rng.integers(0, G, size=(B, G))
    S, D, C = sel[idx].sum(1), den[idx].sum(1), cor[idx].sum(1)
    return np.percentile(S / D, [2.5, 97.5]), np.percentile(1 - C / S, [2.5, 97.5])


for h, thr in ((7, 0.95), (13, 0.95), (7, 0.99)):
    X = np.array([cnt[(h, thr, s)] for s in games])
    cor, sel, den = X[:, 0], X[:, 1], X[:, 2]
    cov, risk = sel.sum() / den.sum(), 1 - cor.sum() / sel.sum()
    cic, cir = boot_ratio(sel, den, cor)
    print(f"\nh={h} umbral {thr}: todos los frames -> cobertura {cov:.4f} IC95 [{cic[0]:.4f},{cic[1]:.4f}] "
          f"riesgo {risk:.4f} IC95 [{cir[0]:.4f},{cir[1]:.4f}]")
    cg = sel / den
    print(f"  cobertura por partida: media simple {cg.mean():.4f}, sd entre partidas {cg.std(ddof=1):.4f}")
    # submuestreo simple sin reemplazo de m anclas por puerto: hipergeometrica multivariante
    for m in (64, 128, 256, 512, 1024):
        # bootstrap de partidas + extraccion hipergeometrica dentro de cada partida (vectorizado)
        gi = rng.integers(0, len(games), size=(B, len(games)))
        N = den[gi]
        mm = np.minimum(2 * m, N)
        ds = rng.hypergeometric(sel[gi], N - sel[gi], mm)
        dc = rng.hypergeometric(cor[gi], sel[gi] - cor[gi], ds)
        covs = ds.sum(1) / mm.sum(1)
        risks = 1 - dc.sum(1) / np.maximum(ds.sum(1), 1)
        hw_eq = (ds / mm).mean(1)
        c_lo, c_hi = np.percentile(covs, [2.5, 97.5])
        r_lo, r_hi = np.nanpercentile(risks, [2.5, 97.5])
        e_lo, e_hi = np.percentile(hw_eq, [2.5, 97.5])
        print(f"  m={m:5d}/puerto: cobertura IC95 [{c_lo:.4f},{c_hi:.4f}] semiamp {(c_hi - c_lo) / 2:.4f} | "
              f"riesgo IC95 [{r_lo:.4f},{r_hi:.4f}] semiamp {(r_hi - r_lo) / 2:.4f} | "
              f"cobertura peso igual semiamp {(e_hi - e_lo) / 2:.4f} | anclas-puerto seleccionadas esperadas "
              f"{2 * m * len(games) * cov:,.0f}, errores esperados {2 * m * len(games) * cov * risk:,.0f}")

# ----------------------------------------------------------------------------------------------- 4. Varianza entre partidas
hdr("4. Varianza entre partidas en la evaluacion exploratoria (24 partidas, 256 anclas)")
rows = list(csv.DictReader(open(CAL / "metrics_per_game.csv", encoding="utf-8")))
per = defaultdict(lambda: defaultdict(list))
nev = defaultdict(lambda: defaultdict(list))
for r in rows:
    if r["value"] in ("", "None"):
        continue
    key = (r["family"], r["architecture"], r["metric"], r["variant"])
    per[key][r["game"]].append(float(r["value"]))
    nev[key][r["game"]].append(int(r["n"]))
for key in sorted(per):
    if key[1] != "prereg_base":
        continue
    v = np.array([np.mean(x) for x in per[key].values()])
    n = np.array([np.mean(x) for x in nev[key].values()])
    sd = v.std(ddof=1)
    line = (f"{'/'.join(key):<52} G={len(v):2d} media {v.mean():.4f} sd_partida {sd:.4f} "
            f"semiamp IC95 G=24 {1.96 * sd / math.sqrt(len(v)):.4f} -> G=333 {1.96 * sd / math.sqrt(333):.4f}")
    if key[2] == "action_error":
        # componente binomial dentro de partida (media de 2 horizontes ~ n eventos por horizonte)
        wv = np.mean(v * (1 - v) / (2 * n))
        sb2 = max(sd ** 2 - wv, 0)
        line += (f" | var obs {sd ** 2:.2e}, binomial dentro {wv:.2e} ({wv / sd ** 2:.0%}); "
                 f"semiamp G=333 si m=256: {1.96 * math.sqrt((sb2 + wv) / 333):.4f}, m=1024: "
                 f"{1.96 * math.sqrt((sb2 + wv / 4) / 333):.4f}, m=anclas de contrato (media 2.420): "
                 f"{1.96 * math.sqrt((sb2 + wv / 9.45) / 333):.4f}")
    print(line)
pd_rows = list(csv.DictReader(open(CAL / "paired_deltas.csv", encoding="utf-8")))
dl = defaultdict(lambda: defaultdict(list))
for r in pd_rows:
    dl[(r["family"], r["metric"], r["variant"])][r["game"]].append(float(r["delta"]))
print("\ndeltas emparejados (prereg16_items - base), sd entre partidas y semiamplitud proyectada:")
for key in sorted(dl):
    v = np.array([np.mean(x) for x in dl[key].values()])
    sd = v.std(ddof=1)
    print(f"  {'/'.join(key):<40} media {v.mean():+.5f} sd {sd:.5f} semiamp G=24 {1.96 * sd / math.sqrt(len(v)):.5f}"
          f" -> G=333 {1.96 * sd / math.sqrt(333):.5f}; MDE 80% G=333 {2.8 * sd / math.sqrt(333):.5f}")
# ----------------------------------------------------------------------------------------------- 5. Proyeccion por fase
hdr("5. Proyeccion de horas y coste de la fase 1 (4090) y aritmetica de partidas (fases 2, 3 y 5)")
HEAD = 1.251054804                                   # holgura del contrato (VALIDATION_COST_PROJECTION.md L11)
pod_setup_h = (pod["pod"]["profile_pass_elapsed_seconds"] - sum(r["total_seconds"] for r in pod["runs"])
               - sum(r["total_seconds"] for r in pod["smoke"])) / 3600
idle_h = [(x - pod["pod"]["profile_pass_elapsed_seconds"]) / 3600 for x in pod["pod"]["final_elapsed_seconds_interval"]]
sess_h = pod_setup_h + idle_h[1]
print(f"sobrecoste de sesion de pod: arranque/datos {pod_setup_h:.3f} h + cola hasta EXITED {idle_h[0]:.3f}-{idle_h[1]:.3f} h "
      f"(incluye microperfil) -> se usa {sess_h:.3f} h por sesion")
q_run = f_contract / 3600
items_point = {
    "q 5 semillas x 50M": 5 * q_run,
    "q curva 10% y 30% (pasos proporcionales a datos), 5 semillas": 5 * q_run * 0.4,
    "perfil 2.000 pasos del predictor directo": (q4["train_seconds"] * ratio + (q4["total_seconds"] - q4["train_seconds"])) / 3600,
    "predictor directo 5 semillas x 50M": 5 * direct_s / 3600,
    "evaluacion q + directo variante una pasada (333 x 256)": 0.1,
    "una sesion de pod": sess_h,
}
items_prud = {
    "q 5 semillas x 50M": 5 * q_run * HEAD,
    "q curva 10% y 30% (mismos pasos que 100%), 5 semillas": 10 * q_run * HEAD,
    "perfil 2.000 pasos del predictor directo": items_point["perfil 2.000 pasos del predictor directo"],
    "predictor directo 5 semillas x 50M, coste x2": 2 * 5 * direct_s / 3600 * HEAD,
    "un reintento tecnico de un run del directo (x2)": 2 * direct_s / 3600 * HEAD,
    "evaluacion directo en lazo cerrado D pasos (5 ckpt x 215 s)": 5 * 215 / 3600 * HEAD,
    "tres sesiones de pod": 3 * sess_h,
}
w1_h = 5 * w1s / 3600
for name, items, extra in (("PUNTUAL", items_point, w1_h), ("PRUDENTE", items_prud, w1_h * HEAD)):
    t = sum(items.values())
    print(f"\n{name}")
    for k_, v_ in items.items():
        print(f"  {k_:<66} {v_:7.3f} h")
    print(f"  {'TOTAL sin W1-L':<66} {t:7.3f} h  -> {t * 0.89:6.2f} USD a 0,89 | {t * 0.34:6.2f} USD a 0,34")
    print(f"  {'W1-L condicional 5 semillas':<66} {extra:7.3f} h  -> {extra * 0.89:6.2f} USD a 0,89")
    print(f"  {'TOTAL con W1-L':<66} {t + extra:7.3f} h  -> {(t + extra) * 0.89:6.2f} USD a 0,89 | {(t + extra) * 0.34:6.2f} USD a 0,34")
print(f"\nalternativa local (5070 Ti): q 5 semillas {5 * fl / 3600:.2f} h; curva 10/30 {0.4 * 5 * fl / 3600:.2f} h; "
      f"directo {5 * direct_s / 3600 * 8.42:.1f}-{5 * direct_s / 3600 * 13.54:.1f} h (x8,42-x13,54); W1-L {w1_h * 12.19:.1f} h (x12,19)")
# evaluacion del directo con q: forwards por ancla y tiempo
anch_val = 333 * 256
for nm, fw in (("una pasada: 2 persp x (1 q + 8 directo)", 18), ("lazo cerrado 13 pasos: 2 x 8 x 13 x (q+directo)", 416)):
    tot_f = anch_val * fw
    print(f"  evaluacion por checkpoint, {nm}: {tot_f / 1e6:.2f} M forwards -> local {tot_f / 15000 / 60:.1f}-{tot_f / 6000 / 60:.1f} min,"
          f" 4090 ~{tot_f / remote_rate / 60:.1f} min")
# partidas
L = 3238388 / 333
print(f"\nlongitud de partida proxy (corpus val humano): {L:,.0f} frames; tope de reglas 8 min = {8 * 60 * 60:,} frames")
n_crib_b, n_crib_o = 3 * 5 * 3 * 48, 2 * 5 * 3 * 48 + 3 * 48
print(f"cribado fase 3: brazos b (3) x D (5) x rivales (3) x 48 = {n_crib_b}; a, a' x 5 x 3 x 48 + d 3 x 48 = {n_crib_o}; "
      f"total {n_crib_b + n_crib_o} partidas = {(n_crib_b + n_crib_o) * L / 1e6:.1f} M frames")
eq = n_crib_o + 8 * n_crib_b
for fps in (650, 3700):
    print(f"  a {fps} frames/s (farm del autor, E29): sin multiplicador K {(n_crib_b + n_crib_o) * L / fps / 3600:.1f} h; "
          f"con K=8 evaluaciones de politica en los brazos b {eq * L / fps / 3600:.1f} h")
bex = 3 * 48 * L * 8 * (2 + 4 + 6 + 12 + 18) / 17500
print(f"  rollouts del simulador exacto en b-exacto (K=8, sum D=42, 17.500 frames/s de un nucleo): {bex / 3600:.1f} h-nucleo")
print(f"  HIP de DECISION (30-60 h-nucleo por 2.000 partidas): {(n_crib_b + n_crib_o) * 30 / 2000:.0f}-{(n_crib_b + n_crib_o) * 60 / 2000:.0f} h-nucleo")
for sec_start in (5, 20):
    g1 = (L / 60 + sec_start) / 3600
    g2 = (8 * 60 + sec_start) / 3600
    print(f"  Dolphin tiempo real, arranque {sec_start}s: {g1 * 60:.2f} min/partida (proxy) y {g2 * 60:.2f} (tope); "
          f"fase 5 600 partidas {600 * g1:.1f} h serie, {600 * g1 / 4:.1f} h con 4 en paralelo; tope {600 * g2:.1f} h serie")
print(f"  confirmacion por celda (400 b + 400 a'): {800 * g1:.1f} h Dolphin en serie con arranque 20 s; farm {400 * 9 * L / 650 / 3600:.1f}-"
      f"{400 * 9 * L / 3700 / 3600:.1f} h")
print(f"  fase 4 (E32 del autor: 25,5 h por 1.000 pasos PPO) a 0,89 USD/h si una 4090 igualase ese ritmo: "
      f"1 run {25.5 * 0.89:.1f} USD; 3 runs {3 * 25.5 * 0.89:.1f} USD")
print(f"almacenamiento: volumen de red >=50 GB a 0,07 USD/GB-mes = {50 * 0.07:.2f} USD/mes (tarifa web 2026-11-22)")

# ----------------------------------------------------------------------------------------------- 6. Segunda pasada
hdr("6. Segunda pasada: A0, A1, E3 con los tamanos de 05, fase 5 con RC-5 y conciliacion con 06")
L_BOT, L_HUM, L_MAX = 3418227 / 512, 3238388 / 333, 28800      # E31 L48 (bots, 8 workers); val humano; tope
FPS_PH, FPS_FF, SIM1 = (650, 3700), 6337, 39300                 # E29 L64; E28 L55; E31 L48 (un nucleo, build optimizado)
print(f"longitud de partida entre bots (E31: 3.418.227 frames / 512 partidas) = {L_BOT:,.0f}; humana val = {L_HUM:,.0f}")


def wall(games_ph, games_ff, L):
    lo = games_ph * L / FPS_PH[1] + games_ff * L / FPS_FF
    hi = games_ph * L / FPS_PH[0] + games_ff * L / FPS_FF
    return lo / 3600, hi / 3600


# A0 (R10 §4): Faynt Fox tal cual y own=1, D en {0,1,2,4,6,12,18}, rivales fox_d18_ditto_v4, plat (Phillip) y Faynt-Expert
a0_ph, a0_ff = 7 * 2 * 2 * 48, 7 * 2 * 1 * 48
print(f"A0: {a0_ph + a0_ff} partidas ({a0_ph} contra Phillip, {a0_ff} contra Faynt-Expert)")
print(f"  formula R10: 2.016 x 10.000 / 1.000 = {2016 * 10000 / 1000 / 3600:.2f} h")
for nm, L_ in (("bots", L_BOT), ("humana", L_HUM), ("tope", L_MAX)):
    lo, hi = wall(a0_ph, a0_ff, L_)
    print(f"  L {nm:<6} {L_:>8,.0f}: {lo:.2f}-{hi:.2f} h de pared")
# A1: D en {4,6,12}; persist (3 rivales), Phillip-cola (2 rivales Phillip), imitacion K=4 (3 rivales)
pers_ph, pers_ff = 3 * 2 * 48, 3 * 1 * 48
cola_ph = 3 * 2 * 48
imit_ph, imit_ff = 3 * 2 * 48, 3 * 1 * 48
a1_ph, a1_ff = pers_ph + cola_ph + imit_ph, pers_ff + imit_ff
print(f"A1: {a1_ph + a1_ff} partidas ({a1_ph} contra Phillip, {a1_ff} contra Faynt-Expert)")
seat_step_imit = 4.9e-3 / 64                                      # E29 L21: 64 asientos en 4,9 ms con 4 hilos
for nm, L_ in (("bots", L_BOT), ("humana", L_HUM), ("tope", L_MAX)):
    lo, hi = wall(a1_ph, a1_ff, L_)
    per_game_D = {D: 0 for D in (4, 6, 12)}
    sim_persist = sum((pers_ph + pers_ff) / 3 * L_ * D / SIM1 for D in (4, 6, 12))
    imit = sum((imit_ph + imit_ff) / 3 * L_ * 4 * D * (seat_step_imit + 1 / SIM1) for D in (4, 6, 12))
    print(f"  L {nm:<6}: juego {lo:.2f}-{hi:.2f} h; rollouts persist {sim_persist / 3600:.2f} h-nucleo; "
          f"imitacion K=4 (politica+simulador) {imit / 3600:.2f} h; total {lo + sim_persist / 3600 + imit / 3600:.2f}-"
          f"{hi + sim_persist / 3600 + imit / 3600:.2f} h")
# E3 con los tamanos de 05 (RES-7)
crib_raw = 6 * 5 * 2 * 48 + 96 + 192 + 96
mult = {"a": 1, "a'": 1, "b-dir K4": 4, "b-dir K1": 1, "b-exacto (K=4)": 4, "b-or-aprendido": 1}
crib_eq = sum(mult.values()) * 5 * 2 * 48 + 96 + 192 + 96
conf_raw = 2 * (5 * 1200 + 240)
conf_eq = 2 * (1200 * (1 + 1 + 4 + 1 + 4) + 240)
print(f"E3 cribado (05 §4): {crib_raw} partidas; equivalentes con K=4 de Faynt en b-dir K4 y b-exacto: {crib_eq}")
print(f"E3 confirmacion (05 §7.1): {conf_raw} partidas en dos D; equivalentes: {conf_eq}")
for nm, L_ in (("bots", L_BOT), ("humana", L_HUM), ("tope", L_MAX)):
    print(f"  L {nm:<6}: cribado {crib_raw * L_ / 3700 / 3600:.1f}-{crib_eq * L_ / 650 / 3600:.1f} h; "
          f"confirmacion {conf_raw * L_ / 3700 / 3600:.1f}-{conf_eq * L_ / 650 / 3600:.1f} h  (raw a 3.700 fps - eq a 650 fps)")
bex = 2 * 48 * L_BOT * 4 * (2 + 4 + 6 + 12 + 18) / SIM1
print(f"  rollouts b-exacto en el cribado (K=4, sum D=42, 39.300 fps): {bex / 3600:.2f} h-nucleo (L bots)")
# Dolphin RT-slow (05 §7.4): a' y b-directo, 200 por brazo, 2 D, contra plat
for nm, L_ in (("bots", L_BOT), ("humana", L_HUM)):
    a_p = 2 * 200 * (L_ / 60 + 20)
    b_lo = 2 * 200 * (max(L_ / 60, L_ * 4 * 8.1e-3) + 20)
    b_hi = 2 * 200 * (max(L_ / 60, L_ * 4 * 11.5e-3) + 20)
    print(f"  Dolphin RT-slow L {nm}: a' {a_p / 3600:.1f} h, b-directo K=4 con Faynt CPU 8,1-11,5 ms {b_lo / 3600:.1f}-{b_hi / 3600:.1f} h (serie)")
# Fase 5 con RC-5/RES-9: gm a D=21 (nativa) y fox_d18_ditto_v4 a D=18, 200 partidas cada una
for nm, L_ in (("bots", L_BOT), ("humana", L_HUM), ("tope", L_MAX)):
    g = 400 * (L_ / 60 + 20) / 3600
    print(f"  fase 5 (400 partidas Dolphin tiempo real) L {nm}: {g:.1f} h serie, {g / 4:.1f} h con 4 en paralelo")
# Conciliacion con 06 §4.7
q1 = q4["total_seconds"] / 2000 * STEPS50 / 3600
r6 = dict(F1Q=5 * q1, F1QC=6 * q1, F1P=5 * 255.939 / 2000 * STEPS50 / 3600, perfiles=0.15, eval=2.50)
r6_sub = sum(r6.values())
print(f"\n06 §4.7 recalculado: {', '.join(f'{k} {v:.3f}' for k, v in r6.items())}; subtotal {r6_sub:.2f}; "
      f"x1,251 = {r6_sub * HEAD:.2f}; +3 = {r6_sub * HEAD + 3:.2f} h")
prof_q = (q4["total_seconds"]) / 3600
p_pt = dict(F1Q=5 * q1, F1QC=6 * q1, perfil_P=items_point["perfil 2.000 pasos del predictor directo"], perfil_q_route=prof_q,
            F1P=5 * direct_s / 3600, eval=0.1, sesion=sess_h)
p_pr = dict(F1Q=5 * q1 * HEAD, F1QC=6 * q1 * HEAD, perfil_P=p_pt["perfil_P"], perfil_q_route=prof_q,
            F1P=2 * 5 * direct_s / 3600 * HEAD, reintento=2 * direct_s / 3600 * HEAD, eval=5 * 215 / 3600 * HEAD,
            sesiones=3 * sess_h)
for nm, d_ in (("R7 puntual (inventario de 06)", p_pt), ("R7 prudente (inventario de 06)", p_pr)):
    t = sum(d_.values())
    print(f"{nm}: {', '.join(f'{k} {v:.3f}' for k, v in d_.items())} -> {t:.2f} h, {t * 0.89:.2f} USD")
t_pr = sum(p_pr.values())
for x in (0.15, 0.5, 1.0):
    extra_r6 = x * (r6["F1Q"] + r6["F1QC"]) * HEAD
    extra_r7 = x * (p_pr["F1Q"] + p_pr["F1QC"])
    print(f"  sobrecoste de cabezas q_route x={x:.2f}: 06 -> {r6_sub * HEAD + 3 + extra_r6:.2f} h; R7 prudente -> {t_pr + extra_r7:.2f} h")
x_break = (22 - (r6_sub * HEAD + 3)) / ((r6["F1Q"] + r6["F1QC"]) * HEAD)
print(f"  x que lleva 06 a su stop S1 de 22 h: {x_break:.3f}")

print("\nFin. Duracion observada en el portatil del proyecto: unos 40 s de CPU.")
