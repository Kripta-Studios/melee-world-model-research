# E1: comparación local acotada BC frente a representaciones W0-S/W1-L

Estado al escribirse: **FIJADO ANTES DE EJECUTAR O LEER MÉTRICAS**. Es evidencia
exploratoria train/val, no una campaña confirmatoria, no abre el test independiente
y no modifica el preregistro sellado.

## Pregunta y modelos exactos

Se compara la misma implementación `pilot.e1.models.BCModel` en tres condiciones:

1. `bc_e2e`: encoder y cabeza BC entrenados conjuntamente desde inicialización seed 0.
2. `bc_on_w0s`: cabeza BC nueva sobre el encoder congelado de
   `pilot.e1.models.W0S`, checkpoint propio `profile_4090_w0s_ar_prereg_base_s0`.
3. `bc_on_w1l`: cabeza BC nueva sobre el encoder congelado de
   `pilot.e1.models.W1L`, checkpoint propio `profile_4090_w1l_prereg_base_s0`.

Los checkpoints fuente se entrenaron autosupervisadamente durante 2.000 pasos sobre
el split canónico train; la validación de esta comparación usa sólo val. La comparación
primaria es `bc_on_w0s` y `bc_on_w1l` contra `bc_e2e`, usando exactamente la misma
tarea BC, arquitectura de cabeza y presupuesto de 500 pasos de optimización de cabeza.
No se afirmará igualdad de cómputo total porque W0-S/W1-L incluyen preentrenamiento.

## Datos y ejecución fijados

- Caché autorizada: `D:/melee-data/cache/e1_v1_trval`; nunca se lee test.
- Alícuota transparente: las primeras 128 partidas train y las primeras 24 val en el
  orden canónico de `index.json`, fijadas por `--max-train-games 128 --max-val-games 24`.
- Seed 0; 500 pasos; batch 512; FP32; SDPA MATH; TF32 apagado; `anchor_stride=4`.
- Validación de checkpoint cada 20 % del entrenamiento, 16 batches fijos.
- Evaluación final real de las 24 partidas val completas bajo `I_full` e `I_human`,
  batch 512. No hay selección posterior de partidas ni hiperparámetros.
- GPU RTX 5070 Ti local; datos en CPU; 2 hilos CPU; límite de asignador CUDA 45 %.
- Salidas pesadas: `D:/melee-data/e1_bc_representation_20261129/`.

## Métricas, intervalos y decisión descriptiva

Se reportan las métricas nativas de `eval_ctrl`: NLL y exactitud del mando, separadas
por `I_full`/`I_human`, más tiempo, muestras/s, pico VRAM y RSS. La comparación usa
deltas emparejados por partida contra `bc_e2e`; se calculará media y bootstrap IC95 %
por partida con 10.000 réplicas y semilla 20261129. Menor NLL y mayor exactitud son
mejores. Una representación se describirá como favorable sólo si el IC95 % del delta
en NLL no cruza cero; no es una prueba confirmatoria ni abre ningún gate de E1.

## Expectativa registrada y límites

Antes de resultados se espera que W0-S sea igual o mejor que BC end-to-end en NLL y
que W1-L sea incierto a este presupuesto; es una expectativa, no un umbral. Con una
seed y una alícuota, cualquier conclusión queda limitada a esta ejecución. Un OOM,
NaN, carga no estricta, otro proceso de entrenamiento o menos de 7 GiB libres detiene
la secuencia. No se ajustarán pasos, partidas, batch ni métricas tras observar resultados.

Coste esperado: 0 USD y aproximadamente 15--30 minutos de pared para las tres celdas,
basado en la calibración local previa; se sustituirá por coste medido. Dolphin, RunPod,
replays y el holdout sellado quedan fuera de alcance.
