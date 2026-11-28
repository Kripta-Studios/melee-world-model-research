# Candidato Fox: selector táctico W0 + valor robusto

Estado: **STOP offline; no integrar en la granja ni jugar**.

La idea defendible no es dejar que W0 invente un mando. Faynt genera dos candidatos aprendidos desde el mismo
estado oculto: (A) su muestra normal y (B) su decodificación greedy. W0 predice un frame para ambos bajo varias
hipótesis causales del mando rival. Un `V̂` aprendido y calibrado debe puntuar los historiales resultantes. Solo se
cambia A por B cuando la ventaja de B conserva signo y margen bajo todas las hipótesis y supera los errores de
calibración de W0 y `V̂`. Sin esas condiciones, el selector devuelve A bit a bit.

## Contrato de enganche coordinado

El punto de enganche está en `FayntBrain.decide`: después de `actions = self.step(self.last_read, reset)` y antes de
`queue/press`. Cada acción es `float32[13]` en orden main x/y, C x/y, shoulder, A, B, X, Y, Z, L, R, D_UP. El modo
debe activarse solo con una opción explícita `tactical=...`; sin ella, passthrough exacto. La alternativa greedy debe
obtenerse del mismo `hidden` de Faynt, no mediante un segundo avance de caché.

Regla propuesta, todavía no autorizada:

```text
switch A -> B iff
  min_hypothesis (Vhat(B, h) - Vhat(A, h)) > 2 * calibration_error
  and every hypothesis agrees on the sign
  and B remains inside a calibrated Faynt log-probability support set
  and W0 reliability gate passes for the current state stratum
  and incremental latency p99 <= 4 ms
otherwise A
```

Hipótesis rivales mínimas: persistencia `u_opp(F)` y neutral. Una tercera hipótesis solo es admisible si procede de
un q-model realmente cargado y calibrado; nunca se usa `u_opp(F+1)` realizado durante inferencia.

## Evidencia medida antes de integración

`offline_probe.py` abrió exclusivamente una partida `val`, 64 anclas, CPU con dos hilos; no abrió test, no ejecutó
simulador y no jugó. Como aún no está cableada la alternativa greedy, usó el mando propio observado en F+1 como
stand-in causal de la propuesta y neutral como alternativa de estrés. El proxy
`1000*stocks - percent - 2*hitstun_left - 0.5*offstage` es transparente pero **no es valor aprendido** y no puede
autorizar el selector.

- Desacuerdo de signo del proxy entre rival persistente y neutral: 6,25 %.
- Margen no nulo con el mismo signo: 68,75 %.
- Cambio predicho medio de la posición propia entre mandos: 0,109; p95 0,288.
- Latencia W0 batch-1 CPU, última medición de `result.json`: p50 188,66 ms, p95 319,00 ms, p99 353,89 ms
  (100 repeticiones). Una ejecución anterior dio 91,27/161,45/183,89 ms; ambas incumplen ampliamente 4 ms y la
  variación refuerza que este humo CPU no es apto para el selector en tiempo real.
- Checkpoints `V̂` locales compatibles encontrados: 0.

La puerta falla por cinco razones independientes: alternativa final sin cablear, ausencia de `V̂`, ausencia de
calibración de valor, fiabilidad no definida y latencia p99 muy por encima de 4 ms. El resultado completo está en
`result.json`.

## Camino mínimo para reabrir

1. Entrenar `V̂` solo en train y calibrar error en una mitad fijada de val; comprobar ranking en la otra mitad.
2. Exponer muestra y greedy desde el mismo hidden de Faynt sin avanzar dos veces la caché; probar passthrough exacto
   cuando `tactical` está ausente.
3. Calibrar W0 por estrato (acción, hitstun, borde/centro) y convertir su error en un umbral de abstención.
4. Repetir desacuerdo, cobertura, ventaja observacional permitida y latencia p99 offline. El W0 de humo de 300 pasos
   no debe pasar a juego si sigue fuera del presupuesto, aunque el proxy tenga buen signo.
5. Solo entonces solicitar hardware de granja; la prioridad actual sigue siendo Fox-Fox top-1.

## Reproducción

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
/home/alvaro/projects/ai/melee-llm/vendor/Faynt-Tournament/.venv/bin/python \
  research/fox_w0_tactical/offline_probe.py \
  --checkpoint /mnt/d/melee-data/e1_runs_smoke/direct_s0_20261121-150944/ckpt.pt \
  --cache /mnt/d/melee-data/cache/e1_smoke \
  --samples 64 --latency-reps 100 \
  --out research/fox_w0_tactical/result.json
```

El proceso devuelve código 2 de forma deliberada cuando la puerta queda en `STOP`.
