# Resultado exploratorio W0-S-direct: encoder por bloques frente a `prereg16 + items`

Los primeros runs se consideran **preliminares** por variación del hash global durante trabajo concurrente. Se
repitieron los seis desde el snapshot inmutable `aaad20c…`, y se comprobó igualdad exacta tensor a tensor de los
seis checkpoints e igualdad byte a byte de los seis `metrics_per_game.csv`. Por tanto, las cifras siguientes son
las de la réplica validada.

Se completaron seis runs pareados (tres semillas por brazo), 300 pasos, batch 128, FP32/MATH, las mismas 20/6
partidas y evaluación oracle con stride 4. Estos procesos cargaron exclusivamente la caché experimental train/val,
que declara 20 train, 6 val, 0 test y `contains_test=false`. El resultado **no apoya el criterio conjunto fijado**:
la mejora es positiva en ambos horizontes, pero el IC97,5 % de h=4 incluye cero.

| Horizonte | prereg | prereg16 + items | Delta | IC95 pareado por partida | IC97,5 % familiar |
|---|---:|---:|---:|---:|---:|
| h=4 | 0,4406 | 0,4480 | +0,0074 | [+0,0005; +0,0161] | [-0,0001; +0,0168] |
| h=8 | 0,3940 | 0,4017 | +0,0078 | [+0,0021; +0,0154] | [+0,0020; +0,0170] |

Los deltas por semilla fueron +0,0177/+0,0020/+0,0024 a h=4 y +0,0157/+0,0055/+0,0022 a h=8. La
sensibilidad jerárquica que remuestrea semillas y partidas incluye cero en ambos horizontes. La lectura honesta es
una señal pequeña y consistente en la media, dominada en parte por la semilla 0, no evidencia robusta para cambiar
la receta formal.

## Coste

- `prereg`: 2.841.648 parámetros, 49,9–56,7 s de entrenamiento, 211 MiB de VRAM.
- `prereg16 + items`: 2.890.224 parámetros (+1,7 %), 54,7–60,1 s, 298 MiB (+41 %).

## Salvaguardas y limitaciones

- Los proyectiles entran solo en la historia `x[f-15:f]`; no se realimentan ni se leen del futuro.
- La cabeza h=4 es invariante al sufijo de mandos h=5..8; un test adicional demuestra que un proyectil activo en
  la historia sí puede cambiar logits de W0-S-direct.
- La acción usa argmax categórico directo. UNKNOWN/OTHER se conserva y cuenta como error frente a una clase
  conocida; no se beneficia del fallback de reconstrucción de `next_raw`.
- Es una intervención conjunta: no separa atención sobre 16 frames del efecto de items.
- W0-S-direct conoce mandos oracle futuros y no evalúa rollout cerrado ni utilidad en juego.
- La réplica usa un único snapshot de 218 inputs en solo lectura: agregado
  `aaad20c30723230b7ff73cfff5e19d9b3266f72c897b96a95a09040f1be7a2e8`; los seis runs W0-direct y los seis
  runs q registran `code_sha256_16=6f3ec61d96e3d8bb`.
- Se conserva un run técnico abortado al paso 100, previo a corregir la semántica UNKNOWN. No entra en resultados;
  su tiempo cuantificable en el log es 17,65 s y el total de proceso no está disponible.

Datos estructurados y hashes de los seis inputs de la réplica: `replica_aaad20c/w0_direct/`. El comando
reproducible usa `pilot/e1/w0_direct_comparison.py`; el cómputo preliminar está inventariado en
`evidence/E1/compute_log.jsonl` y la réplica se registra por separado.
