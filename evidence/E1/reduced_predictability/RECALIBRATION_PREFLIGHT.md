# Preflight de recalibración alternativa

Estado: **PREPARADO, BLOQUEADO POR SELLO**. No ejecutar ni generar el plan operativo mientras
`evidence/E1/reduced_predictability/seal.json` no exista y pase la validación fail-closed del runner.

La fuente autoritativa será `pilot/e1/generate_reduced_plans.py`, que genera tras el sello:

- `evidence/E1/reduced_predictability/calibration_plan.json`;
- `evidence/E1/reduced_predictability/calibration_budget.json`.

Esos artefactos deben contener exclusivamente la fase `calibration_only`: q, W0-S-AR y W1-L alternativos,
semilla 0, 2.000 pasos, batch 1.024, FP32, TF32 apagado, SDPA MATH, datos en CPU y `--no-eval`. No cuentan como
runs principales. El orden es q → W0 → W1 y nunca hay dos procesos E1 concurrentes.

## Comandos equivalentes que debe materializar el plan

Con `PY`, `CACHE`, `ITEMS` y `RUNS` resueltos por el entorno sellado:

```text
%PY% -X utf8 pilot/e1/train.py --config pilot/e1/configs/q_prereg16.json --cache %CACHE% --projectiles %ITEMS% --runs-root %RUNS% --name reduced_cal_alt_q_s0 --seed 0 --max-steps 2000 --batch 1024 --precision fp32 --attn math --data-device cpu --threads 4 --log-every 100 --val-every-frac 0.1 --no-eval

%PY% -X utf8 pilot/e1/train.py --config pilot/e1/configs/w0s_ar_prereg16.json --cache %CACHE% --projectiles %ITEMS% --runs-root %RUNS% --name reduced_cal_alt_w0s_ar_s0 --seed 0 --max-steps 2000 --batch 1024 --precision fp32 --attn math --data-device cpu --threads 4 --log-every 100 --val-every-frac 0.1 --no-eval

%PY% -X utf8 pilot/e1/train.py --config pilot/e1/configs/w1l_prereg16.json --cache %CACHE% --projectiles %ITEMS% --runs-root %RUNS% --name reduced_cal_alt_w1l_s0 --seed 0 --max-steps 2000 --batch 1024 --precision fp32 --attn math --data-device cpu --threads 4 --log-every 100 --val-every-frac 0.1 --no-eval
```

Local: `CACHE=D:/melee-data/cache/e1_v1_trval` e
`ITEMS=D:/melee-data/cache/e1_v1_trval_items/projectiles.npy`. RunPod:
`CACHE=/workspace/data/e1_full_trval` e
`ITEMS=/workspace/data/e1_full_trval_projectiles/projectiles.npy`.

## Guardas antes de cada proceso

1. Validar sello, commit y SHA-256 de contrato, configs, código, caché y sidecar; rechazar cualquier diferencia.
2. Confirmar que la caché contiene solo 2.199 train + 333 val, cero test, y que el índice adyacente del sidecar
   coincide por `(sha1, split, start, n)`.
3. Confirmar que no existe otro `pilot/e1/train.py`, que hay VRAM suficiente y que el sistema no marca thermal
   slowdown. Los procesos permanecen CPU-resident y usan cuatro threads para ser comparables con CAL-01 base. El
   plan generado no puede sellarse si materializa `--threads 1` para el perfil local.
4. Comprobar contra el ledger que el límite superior del siguiente proceso no puede cruzar 80 h. Registrar inicio,
   fin, temperatura, slowdown, GPU/driver, VRAM, tiempos, hashes y estado incluso si falla.
5. Tras cada proceso, regenerar `compute_log.jsonl`. Tras los tres, reemplazar el proxy alternativo por sus
   `total_seconds/step` y recalcular `COST_VIABILITY.md/json`.
6. Si la proyección final supera 75 h, no generar ni lanzar el primer run principal. BF16 no se usa ni se acredita.

## Presupuesto conservador previo

Con el ledger actual, el plan asigna 1,8811 h como límite superior de las tres CAL (1,25× las tasas base). Aplicar
ese mismo 1,25× a los cinco runs principales alternativos produce 22,9438 h, frente a 18,3551 h de los cinco runs
base. Sumando 3,6007 h ya observadas y 28,2 h de cabezas, controles y reservas, el total superior proxy es
**74,9806 h**: solo 0,0194 h (70 s) por debajo del stop.

Por ello no hay margen operativo asumible: el tiempo real completo de cada CAL se incorpora al ledger y la
proyección se recalcula después de cada proceso. Cualquier exceso agregado sobre esa cota, o cualquier componente
estimado revisado al alza, bloquea los runs principales. No se redondea 74,9806 a una admisión holgada.

La residencia CUDA no forma parte de esta recalibración. El benchmark sintético mostró paridad y gather más rápido,
pero la alternativa completa ocupa 11,25 GiB y exige al menos 19,25 GiB libres con la reserva actual; no midió un
paso de entrenamiento. Cualquier cambio de residencia para la campaña debe quedar fijado por el sello y compararse
sin alterar el protocolo.
