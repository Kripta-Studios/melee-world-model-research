# E1: protocolo de calibración local representativa de cabezas frozen

Estado antes de ejecución: **FIJADO PARA DIAGNÓSTICO DE COSTE TRAIN/VAL**. No es una campaña, no abre test,
no produce una comparación científica y no autoriza la campaña reducida. Su único objetivo es sustituir el proxy
no medido de las 60 cabezas frozen de `VALIDATION_COST_PROJECTION.md` por una medida local reproducible.

## Alcance fijado

- Datos: exclusivamente `D:/melee-data/cache/e1_v1_trval` y el sidecar train/val canónico para `prereg16`.
- Checkpoints fuente ya pagados: W0-S-AR seed 0, base y alternativa, bajo
  `D:/melee-data/runpod_cal_checkpoint/`. Se carga solo `enc.*`, estrictamente, y se congela.
- Perfiles: `bc`, `q` y `vhat` para `prereg` y `prereg16+items`: seis procesos.
- Cada proceso: 500 pasos, batch 1.024, FP32, TF32 apagado, SDPA MATH, `anchor_stride=4`, 4 hilos.
  Después evalúa la cabeza resultante sobre las 333 partidas de val con el flujo real de `train.py` y
  `eval_batch=256`. Es calibración; no cuenta como uno de los 60 runs de 4.883 pasos y sus métricas predictivas
  no se interpretan.
- La arquitectura del encoder determina el coste; no se duplican W0/W1 como fuentes porque ambos cargan la misma
  clase de encoder y los pesos congelados no cambian las operaciones ejecutadas.
- Orden previo a resultados: base BC/q/Vhat, después alternativa BC/q/Vhat.
- Salida pesada fuera del repositorio: `D:/melee-data/e1_head_calibration_20261128`.

## Límites y paradas

- GPU local RTX 5070 Ti. `torch.cuda.set_per_process_memory_fraction(0.55)` limita el asignador del proceso a
  aproximadamente 6,7 GiB de sus 12.227 MiB. Los tensores de datos permanecen en CPU.
- Antes de cada proceso se comprueba que no exista otro `pilot/e1/train.py`, que
  `clocks_throttle_reasons.active` sea falso y que haya al menos 7.000 MiB libres según `nvidia-smi`.
- Un OOM, NaN, incompatibilidad estricta o segundo fallo detiene la calibración. No se cambia batch, precisión,
  pasos, checkpoint ni configuración tras ver un resultado.
- Los resultados válidos para proyección son `timing.json` y `eval_info.json`: tiempo de proceso, tiempo de train,
  p50/p90 por paso, muestras/s, FLOPs, pico de VRAM, tiempo real de evaluación y forwards. Las pérdidas, métricas
  predictivas y checkpoints generados no se interpretan.

## Proyección permitida

Para cada perfil se estima un run de 4.883 pasos como:

`setup observado + train_seconds / 500 * 4.883 + eval_seconds observado`.

El total de 60 cabezas es cinco semillas por dos fuentes (W0/W1) por la suma de las seis celdas
tarea×arquitectura. Se presenta también una sensibilidad prudente con el headroom de 25,1054804 % ya fijado en
el contrato. Al tratarse de una GPU distinta de la RTX 4090, la evidencia admite una proyección **local** y una
comprobación de orden de magnitud; por sí sola no convierte el coste remoto en medido ni abre el gate de 75 h.

