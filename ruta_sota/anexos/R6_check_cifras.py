"""R6: comprobación aritmética (CPU, segundos) de las cifras usadas en 06_ENMIENDAS_Y_CONTRATO_FASE1_BORRADOR.md.

Solo lee ficheros pequeños de evidence/ (ningún dato de partidas, ninguna reserva). Uso, desde la raíz:
    py -3 -I ruta_sota/anexos/R6_check_cifras.py > ruta_sota/anexos/R6_check_cifras.out.txt
"""
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[2]
E1 = ROOT / "evidence" / "E1"


def load(p):
    return json.loads((E1 / p).read_text(encoding="utf-8"))


vcp = load("reduced_predictability/VALIDATION_COST_PROJECTION.json")
cv = load("calibration/cost_viability.json")
g = vcp["gate"]
tr = vcp["training"]
va = vcp["validation"]
head = cv["alternative_rate_slowdown_headroom_fraction"]

print("== 1. Regla de parada del contrato reducido (VALIDATION_COST_PROJECTION.json)")
point = g["observed_hours_for_gate"] + tr["point_hours"] + va["point_hours"] + g["failure_thermal_reserve_hours"]
prud = g["observed_hours_for_gate"] + tr["prudent_hours"] + va["prudent_hours"] + g["failure_thermal_reserve_hours"]
print(f"observado={g['observed_hours_for_gate']:.4f} h = ledger {g['historical_local_hours_not_runpod_spend']} "
      f"+ perfiles pod {g['pod_profile_hours']:.4f} + sonda {g['pod_probe_hours']:.4f}")
print(f"puntual  = {point:.3f} h (json {g['point_total_hours']:.3f})")
print(f"prudente = {prud:.3f} h (json {g['prudent_total_hours']:.3f}); stop {g['projection_stop_hours']} h; "
      f"tope {g['absolute_cap_hours']} h; admitted={g['admitted']}")
print(f"factor 'prudente' usado: entrenamiento {tr['prudent_hours']/tr['point_hours']:.6f}, "
      f"validación {va['prudent_hours']/va['point_hours']:.6f}; "
      f"cost_viability.alternative_rate_slowdown_headroom_fraction = {head:.7f}")
print(f"proyección de cost_viability.json previa a la recalibración: {cv['projected_total_hours']:.4f} h; "
      f"admisión: {cv['admission']['allowed']} {cv['admission']['reasons']}")
print(f"validación W0 principal = {va['main_hours']['w0s_ar']:.3f} h de {va['point_hours']:.3f} h "
      f"({100*va['main_hours']['w0s_ar']/va['point_hours']:.1f} %)")
# Prudente sin la validación W0-AR (qué pasa si se quita solo ese brazo de la validación):
print(f"prudente sin validación W0 principal: {prud - va['main_hours']['w0s_ar']*(1+head):.3f} h (INFERIDO, aritmética)")

print("\n== 2. Ledger de cómputo (compute_log.jsonl)")
rows = [json.loads(l) for l in (E1 / "compute_log.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
s = sum(float(r.get("process_seconds") or 0) for r in rows)
print(f"filas={len(rows)}; suma process_seconds = {s:.1f} s = {s/3600:.4f} h")
cmds = " ".join(str(r.get("command", "")) + str(r.get("run_dir", "")) for r in rows)
print(f"¿aparece la evaluación local exploratoria (cal_checkpoint_eval) en el ledger? {'cal_checkpoint' in cmds}")
print(f"¿aparecen procesos del pod 4090 en el ledger? {'profile_4090' in cmds}")
expl_s = 246.850
obs_now = g["observed_hours_for_gate"] + expl_s / 3600
print(f"observado actualizado EST = {g['observed_hours_for_gate']:.4f} + {expl_s}/3600 = {obs_now:.4f} h")

print("\n== 3. Cifras de RUTA_SOTA_TRABAJO.md")
# q a 50 M en la 4090 con total_seconds de perfil (45,064 s / 2.000 pasos, VALIDATION_COST_PROJECTION.md)
q2k = 45.064
steps50m = 48828
per_q = q2k / 2000 * steps50m
print(f"q 50 M (48.828 pasos) en 4090: {per_q:.1f} s = {per_q/60:.2f} min; 5 semillas = {5*per_q/3600:.3f} h; "
      f"con factor {1+head:.4f}: {5*per_q*(1+head)/3600:.3f} h")
print(f"muestras por run = 48828*1024 = {48828*1024}")
# Curva de datos: --data-frac mantiene las muestras vistas (prereg 'fracciones_10_30')
print(f"curva q 10 % y 30 % x 3 semillas (mismas muestras vistas): {6*per_q/3600:.3f} h; x5 semillas: {10*per_q/3600:.3f} h")
# W0-S-AR como cota superior heurística del predictor directo
w0_2k = 255.939
per_w0 = w0_2k / 2000 * steps50m
print(f"cota heurística predictor directo con tasa W0-S-AR 4090: {per_w0:.1f} s/run = {per_w0/3600:.3f} h; "
      f"5 semillas = {5*per_w0/3600:.3f} h")
# Evaluación focal: medición exploratoria local
tot, pq = 246.850, 214.307
print(f"evaluación exploratoria 6 ckpt x 24 partidas: {tot} s -> x333/24 = {tot*333/24:.1f} s = {tot*333/24/60:.1f} min; "
      f"5 semillas = {5*tot*333/24/3600:.2f} h")
print(f"present_q W0-AR por checkpoint en 333 partidas (2 ckpt en {pq} s): {pq/2*333/24:.1f} s = {pq/2*333/24/3600:.3f} h")
print(f"resto (q, W0 oracle, W1) por semilla en 333 partidas: {(tot-pq)*333/24:.1f} s")

print("\n== 4. Proyección local de la recalibración (CALIBRATION_RESULTS_LOCAL.json)")
crl = load("reduced_predictability/CALIBRATION_RESULTS_LOCAL.json")
def find(d, key):
    if isinstance(d, dict):
        for k, v in d.items():
            if k == key:
                yield v
            yield from find(v, key)
    elif isinstance(d, list):
        for v in d:
            yield from find(v, key)
for key in ("projected_total_hours", "margin_to_projection_stop_hours", "phase_ledger_hours"):
    print(key, list(find(crl, key))[:3])
