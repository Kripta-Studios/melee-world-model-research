"""R10: comprobaciones aritméticas de segundos en CPU (solo biblioteca estándar).

Uso, desde la raíz del repositorio:
    py -3 -I ruta_sota/anexos/R10_comprobaciones.py > ruta_sota/anexos/R10_comprobaciones.out.txt
Lee únicamente evidence/E1/reduced_predictability/cal_checkpoint_exploratory/result.json (validación, sin test).
"""
import json
from math import comb
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def fisher_two_sided(a, n1, c, n2):
    k, n = a + c, n1 + n2
    p = lambda x: comb(n1, x) * comb(n2, k - x) / comb(n, k)  # noqa: E731
    po = p(a)
    return sum(p(x) for x in range(max(0, k - n2), min(k, n1) + 1) if p(x) <= po * (1 + 1e-9))


def tail(k, n, p):
    return sum(comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k, n + 1))


print("== 1. Fisher exacto bilateral x/48 frente a 0/48")
for a in range(5, 11):
    print(f"  {a}/48 vs 0/48: p = {fisher_two_sided(a, 48, 0, 48):.5f}")
print("== 1b. Potencia de 'ver >= 8/48' si la tasa real es p")
for p in (0.10, 0.15, 0.20, 0.30):
    print(f"  p={p:.2f}: {tail(8, 48, p):.3f}")
m = 60
print(f"== 1c. Bonferroni con {m} contrastes de cribado: alfa = {0.05 / m:.5f}")
for a in range(8, 13):
    print(f"  {a}/48: p = {fisher_two_sided(a, 48, 0, 48):.6f}")

print("== 2. Desglose de los 246,85 s de la evaluación exploratoria")
r = json.loads((ROOT / "evidence/E1/reduced_predictability/cal_checkpoint_exploratory/result.json").read_text())
tot = r["total_seconds"]
fam = {}
for t in r["timing"]:
    key = t["family"] + ("/" + t["variant"] if "variant" in t else "")
    fam[key] = fam.get(key, 0.0) + t["seconds"]
for k, v in sorted(fam.items()):
    print(f"  {k:24s} {v:8.2f} s  ({100 * v / tot:5.1f} %)")
sin_w0 = tot - fam.get("w0s_ar", 0) - fam.get("w0s_ar/present_q_mix", 0)
print(f"  total {tot:.2f} s -> x333/24 = {tot * 333 / 24 / 60:.1f} min; x5 semillas = {tot * 333 / 24 * 5 / 3600:.2f} h")
print(f"  sin W0-S-AR (brazo abandonado): {sin_w0:.2f} s -> x333/24 = {sin_w0 * 333 / 24 / 60:.1f} min")
print(f"  anclas: 256 x 333 = {256 * 333} frente a 805.808 de la validación completa ({256 * 333 / 805808:.3f})")

print("== 3. Extrapolación de q a 50 M de muestras (4090, encoder base)")
steps = 50_000_000 / 1024
total_s, train_s = 45.063884598, 37.588404873  # RUNPOD_4090_CAL_SUMMARY.json L63
print(f"  pasos = {steps:.0f}")
print(f"  con total_seconds: {steps * total_s / 2000 / 60:.1f} min/run, 5 semillas {5 * steps * total_s / 2000 / 3600:.2f} h")
print(f"  con train_seconds + arranque único: {(steps * train_s / 2000 + (total_s - train_s)) / 60:.1f} min/run")
print(f"  sobre el contrato reducido (4.883 pasos): x{steps / 4883:.1f}")

print("== 4. Diferencia de Elo Faynt - Phillip gm (cota inferior)")
print(f"  3326 - 2549 = {3326 - 2549} (Faynt solo tiene cota inferior)")
