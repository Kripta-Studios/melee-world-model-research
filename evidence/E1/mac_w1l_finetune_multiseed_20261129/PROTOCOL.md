# E1 Mac multiseed: BC scratch frente a W1-L full finetune

Estado: **FIJADO ANTES DE EJECUTAR O LEER MÉTRICAS**. Réplica exploratoria
train/val del contraste Mac de 500 pasos; no abre test, no modifica el
preregistro sellado y no autoriza búsqueda de configuración.

## Pregunta y diseño fijado

¿Persiste con cuatro veces más pasos y nuevas semillas la desventaja observada
a 500 pasos al inicializar `pilot.e1.models.BCModel` desde nuestro encoder
`pilot.e1.models.W1L` y descongelarlo por completo?

- Semillas nuevas: 1, 2 y 3; no se rerrollean ni sustituyen.
- Por seed: `bc_scratch` end-to-end desde cero y `bc_w1l_full_ft` end-to-end
  inicializado estrictamente desde `profile_4090_w1l_prereg_base_s0`.
- 2.000 pasos por brazo, batch 512, AdamW, LR 0,001, WD 0,01, warmup 0,02,
  clip 1,0 y el mismo cosine schedule. `encoder_lr_mult=1.0`.
- Mismas primeras 128 partidas train y primeras 24 val en orden canónico; no
  se amplía a 512 porque el contraste solicitado es réplica comparable del de
  500 pasos y la caché ya está reconstruida exactamente en el Mac.
- FP32, SDPA MATH, TF32 apagado, MPS, datos en CPU, evaluación final completa
  bajo `I_full` e `I_human`, `anchor_stride=4`, `eval_batch=512`.
- Máximo cuatro hilos, un proceso, `nice 10`; ejecución secuencial scratch/FT
  por seed. Coste facturable 0 USD; sin RTX, RunPod ni Dolphin.

No se cambian arquitectura, LR, regularización, batch, pasos, seeds, partidas,
checkpoint ni métrica tras observar resultados. OOM, NaN, carga no estricta o
presencia de otro entrenamiento/Dolphin detienen la secuencia.

## Métricas e inferencia descriptiva

Se reportan NLL y accuracy de `buttons`, `stick` y `cstick`, por régimen y seed.
Delta = W1-L full FT menos scratch; NLL negativo y accuracy positiva favorecen
W1-L.

Para no asumir independencia de 72 filas seed×replay:

1. se calcula el delta emparejado por cada uno de los 24 replays dentro de seed;
2. se reportan las tres medias de seed, su desviación estándar muestral y rango;
3. para el estimando agregado se promedian primero las tres semillas dentro de
   cada replay y se bootstrappean sólo los 24 replays (10.000 réplicas, seed
   20261129). La unidad del IC es replay, no seed×replay.

Se dirá que la desventaja persiste sólo si el IC95 % agregado del delta NLL queda
por encima de cero. Una réplica de tres seeds/24 val sigue siendo exploratoria y
no decide G1-jepa.

## Enmienda MPS ya fijada

Se reutiliza `AMENDMENT_MPS_PROBE.md` de la comparación anterior: únicamente la
covarianza diagnóstica desacoplada se mueve a CPU para `eigvalsh` float64. La
igualdad exacta con la fórmula previa en CPU está probada; forward, backward,
pérdida y optimizador permanecen en MPS.
