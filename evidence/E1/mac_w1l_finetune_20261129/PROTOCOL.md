# E1 Mac: ¿descongelar el encoder W1-L ayuda a BC?

Estado al escribirse: **FIJADO ANTES DE EJECUTAR O LEER MÉTRICAS**. Extensión
exploratoria independiente en Mac mini; usa sólo train/val, no abre el holdout,
no modifica el preregistro sellado y no autoriza una campaña.

## Pregunta y brazos exactos

Se usa `pilot.e1.models.BCModel` en los tres brazos, seed 0:

1. `mac_bc_scratch`: encoder y cabeza inicializados aleatoriamente y entrenados
   end-to-end.
2. `mac_bc_w1l_full_ft`: inicialización estricta del encoder desde nuestro
   `pilot.e1.models.W1L` (`profile_4090_w1l_prereg_base_s0`) y entrenamiento
   end-to-end; `encoder_lr_mult=1.0`.
3. `mac_bc_w1l_frozen`: mismo checkpoint W1-L, encoder congelado, sólo como
   control secundario de coste bajo.

La comparación primaria es `mac_bc_w1l_full_ft - mac_bc_scratch`. La secundaria
es full finetune frente a frozen. Todos usan la misma implementación BC, entorno,
datos, seed, 500 pasos, batch, optimizador AdamW y validación. El preentrenamiento
W1-L ya consumido no se considera cómputo igualado; ésta es una prueba de utilidad
de inicialización, no de eficiencia total.

## Datos y ejecución fijados

- Fuente autorizada: copia byte a byte de `D:/melee-data/cache/e1_v1_trval`.
- Alícuota: primeras 128 partidas train y primeras 24 val en orden canónico de
  `index.json`, mediante `--max-train-games 128 --max-val-games 24`.
- 500 pasos, batch 512, seed 0, FP32, SDPA MATH, TF32 apagado,
  `anchor_stride=4`, validación de checkpoint cada 20 %, 16 batches.
- Evaluación final completa de esas 24 partidas bajo `I_full` e `I_human`,
  `eval_batch=512`.
- Mac mini Apple M6, PyTorch 2.15.0, dispositivo MPS si la prueba de 2 pasos
  completa forward/backward/checkpoint; si no, CPU. Datos en CPU.
- Máximo 4 hilos y un único proceso/worker. Prioridad reducida (`nice 10`).
- Salida pesada remota: `~/melee-research/e1-mac-w1l-ft-20261129/runs`.
- Coste facturable: 0 USD. No se usa RTX, RunPod ni Dolphin.

## Compatibilidad, métricas y decisión descriptiva

Antes de los runs se permite una prueba técnica de 2 pasos sobre 4 train/2 val con
`--no-eval`; no se interpretan sus pérdidas. Un error MPS permite cambiar toda la
comparación a CPU antes de métricas, registrándolo. No se mezclan dispositivos.

Se reportan NLL y accuracy nativas de `eval_ctrl` para `buttons`, `stick` y
`cstick`, por régimen. Delta = candidato menos scratch: NLL negativo y accuracy
positiva favorecen la inicialización W1-L. IC95 % bootstrap emparejado por partida,
10.000 réplicas, seed 20261129. Se describe como favorable sólo un NLL cuyo IC no
cruce cero; una única seed/alícuota no decide G1-jepa.

## Expectativa y paradas

Expectativa previa: descongelar W1-L reducirá parte de la desventaja observada con
W1-L frozen, pero no se presupone que supere scratch a 500 pasos. OOM, NaN, carga
no estricta del encoder, presión de memoria sostenida o presencia de Dolphin/u otro
entrenamiento detienen la secuencia. No se ajustan pasos, batch, partidas, LR ni
métricas después de observar resultados.
