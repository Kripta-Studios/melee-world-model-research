# Runner de la campaña E1 reducida

`reduced_campaign_runner.py` valida una campaña sellada y, con `--launch`, inicia
un solo run admitido. Sin ese flag escribe el resumen y no crea procesos.

## Guardas

- Exige un sello `E1-reduced-predictability-seal-v1` con estado `SEALED`, commit
  y SHA-256 de cada archivo.
- Comprueba que plan, calibraciones y contrato figuren en el sello. En un checkout
  Git exige que `HEAD` coincida con el commit sellado; un export sin `.git` debe
  aportar la identidad de snapshot sellada.
- Acepta únicamente comandos argv de `pilot/e1/train.py`, caché declarada con
  splits `train` y `val`, `--anchor-stride 4` y cuatro hilos en los perfiles
  locales y RunPod autorizados.
- Rechaza el lanzamiento si el contrato no autoriza, deja trabajo sin
  cuantificar, proyecta más de 75 h, ya contabiliza 75 h, o el límite superior
  del siguiente run puede llevar el total observado por encima de 80 h.
- Mientras corre el proceso, suma su tiempo al consumo observado y lo termina
  al alcanzar 80 h.

El contrato de coste aporta el consumo E1 previo y los `run_dir` que ya incluye.
El runner suma únicamente recibos con un `run_dir` nuevo. Esta deduplicación evita
contar dos veces una calibración que también figure en `compute_log.jsonl`.

## Entradas

El plan JSON contiene `campaign`, `cache_splits: ["train", "val"]` y una lista
ordenada `runs`. Cada run declara `id`, `arm`, `architecture`, `seed`, `phase`,
`steps`, `batch`, `command` y un límite `upper_seconds`. Puede usar
`projected_seconds` o `calibration`; en el segundo caso el archivo de
calibraciones aporta `seconds_per_step_upper` bajo la clave del run. Las reservas
de evaluación y reintentos se declaran como segundos.
Cada tasa calibrada incluye los mismos `input_hashes` que el run que la consume;
el runner bloquea tasas medidas con otra caché, configuración o versión de código.

El ledger externo conserva un recibo por intento. Para un run completo registra
tiempos, pasos, batch, muestras, tamaño del último batch, entorno, picos de
memoria y hash de `timing.json`. `train.py` consume un batch completo por paso;
por eso el runner calcula `samples = steps * batch` y `last_batch_size = batch`.

## Reanudación

Cada invocación omite los ids con un recibo `completed` y selecciona el siguiente
id del plan. `train.py` no expone una opción de resume desde `ckpt_last.pt`. Un
proceso interrumpido conserva su recibo y el siguiente intento empieza como run
nuevo con `retry_of`. El runner no atribuye muestras a intentos parciales.

## Uso

```text
python pilot/e1/reduced_campaign_runner.py \
  --plan $PLAN \
  --calibration $CALIBRATION \
  --contract $CONTRACT \
  --seal $SEAL --seal-root $REPO \
  --ledger $RUNS/campaign_ledger.jsonl \
  --summary $REPO/evidence/E1/reduced_predictability/runner_summary.json
```

Añadir `--launch` inicia exactamente el siguiente run admitido. El operador debe
repetir el comando tras cada recibo para que el runner recalcule las guardas.
En RunPod, el plan usa `execution_profile: runpod-linux-e1-v1` y el sello debe
incluir ese valor en `authorized_execution_profiles`. El recibo fresco del
preflight remoto se registra con el intento; no forma parte del sello previo.

El contrato vigente `evidence/E1/calibration/cost_viability.json` proyecta
70,014 h pero marca `admission.allowed=false`: faltan el sello y la recalibración
alternativa. No autoriza lanzar la campaña principal.

## Planes generados

`generate_reduced_plans.py` genera dos entradas ejecutables y tres vistas de
auditoría. `calibration_plan.json` contiene las tres recalibraciones alternativas
de 2.000 pasos; `execution_plan.json` contiene 30 runs principales, 60 cabezas
congeladas y 35 controles. Las rutas de datos y runs usan `${E1_CACHE}`,
`${E1_PROJECTILES}` y `${E1_RUNS_ROOT}`. El runner expande esos tokens sin shell.
La recalibración local usa cuatro hilos para compararse con las CAL base. El
perfil RunPod también usa cuatro hilos y mide base y alternativa en la misma
RTX 4090; sus tasas solo alimentan planes del mismo perfil y hashes de entrada.

La fase `calibration_only` usa `calibration_budget.json`, un presupuesto sellado
de 1,90 h que fija el baseline, sus `run_dir` y el hash del compute log. Ese sello
solo autoriza recalibrar. Al terminar, el operador regenera `calibration.json`, la
proyección y el sello principal antes de iniciar `execution_plan.json`.

`runpod_profiling_plan.json` compara base y alternativa para q, W0 y W1 en la
misma RTX 4090. El archivo generado queda `pending_cost_authorization` hasta que
el operador fija `phase_stop_seconds` y `usd_per_hour`; el generador deriva
`max_cost_usd`. El runner comprueba esos límites, el modelo de GPU del preflight
y el cap global. Este perfil no autoriza la campaña principal.
