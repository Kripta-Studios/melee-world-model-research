"""R3: comprobaciones de segundos en CPU, solo biblioteca estándar. Uso: py -3 -I ruta_sota/anexos/R3_checks.py

1. p de Fisher exacto bilateral para k/48 frente a 0/48 (cribado) y para 42/48 frente a x/48.
2. Equivalencia de reglas: muestrear de la media de K políticas con hipótesis i.i.d. da la misma
   distribución marginal de acción que una sola hipótesis (Monte Carlo sobre un ejemplo sintético),
   y la regla media+argmax no.
"""
import random
from math import comb


def fisher_two(a, n1, c, n2):
    K, N = a + c, n1 + n2

    def p(x):
        return comb(n1, x) * comb(n2, K - x) / comb(N, K)

    p0, tot = p(a), 0.0
    for x in range(max(0, K - n2), min(K, n1) + 1):
        px = p(x)
        if px <= p0 * (1 + 1e-9):
            tot += px
    return tot


print("== 1. Fisher exacto bilateral, n = 48 por celda")
for k in range(2, 10):
    print(f"  {k}/48 frente a 0/48: p = {fisher_two(k, 48, 0, 48):.5f}")
for x in (30, 32, 33, 34, 36):
    print(f"  42/48 frente a {x}/48: p = {fisher_two(42, 48, x, 48):.4f}")

print("== 2. Reglas de consumo de K hipótesis (ejemplo sintético, 3 acciones)")
# Creencia sobre el presente: dos estados posibles del rival con prob 0.6 / 0.4.
# Política (congelada) en cada estado: distribución sobre 3 acciones.
belief = [0.6, 0.4]
pi = [[0.70, 0.25, 0.05], [0.05, 0.25, 0.70]]
exact = [sum(belief[s] * pi[s][a] for s in range(2)) for a in range(3)]
rng = random.Random(0)


def draw(p):
    u, acc = rng.random(), 0.0
    for i, x in enumerate(p):
        acc += x
        if u < acc:
            return i
    return len(p) - 1


def sim(rule, K, n=200_000):
    cnt = [0, 0, 0]
    for _ in range(n):
        hyps = [draw(belief) for _ in range(K)]
        mix = [sum(pi[h][a] for h in hyps) / K for a in range(3)]
        if rule == "muestreo_de_la_media":
            a = draw(mix)
        elif rule == "media_argmax":
            a = max(range(3), key=lambda i: mix[i])
        elif rule == "log_media_argmax":  # producto de expertos
            import math
            a = max(range(3), key=lambda i: sum(math.log(pi[h][i]) for h in hyps))
        cnt[a] += 1
    return [c / n for c in cnt]


print(f"  distribución exacta E_s[pi(a|s)] = {[round(x, 3) for x in exact]}")
for K in (1, 4, 8):
    print(f"  K={K} muestreo_de_la_media -> {[round(x, 3) for x in sim('muestreo_de_la_media', K)]}")
for K in (1, 4, 8):
    print(f"  K={K} media_argmax          -> {[round(x, 3) for x in sim('media_argmax', K)]}")
for K in (4, 8):
    print(f"  K={K} log_media_argmax      -> {[round(x, 3) for x in sim('log_media_argmax', K)]}")
